#!/usr/bin/env python3
"""
Build retained normalized seeds, merged request indexes, and sharded Groq batch JSONL files.

This builder is idempotent:
- it fingerprints the source analysis plus build config
- it skips regeneration when the retained manifest matches
- it writes merged `normalized-seeds.jsonl` and `requests.jsonl` alongside shard files so the
  materializer can consume a full run, not only the sample path
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from math import ceil
from pathlib import Path
import sqlite3
from typing import Any, Iterator, TextIO

import pandas as pd
import pyarrow.parquet as pq

import analyze_and_prepare_synthesis as plan
import pipeline_paths as paths

WORKSPACE_ROOT = paths.WORKSPACE_ROOT
ANALYSIS_PATH = paths.INTERMEDIATE_NORMALIZED_ROOT / "analysis.json"
OUTPUT_ROOT = paths.INTERMEDIATE_SYNTHESIS_BATCH_ROOT
BUILDER_VERSION = "2026-03-30-batch-builder-v5"
DEFAULT_MAX_REQUESTS_PER_FILE = 1000
DEFAULT_MAX_BYTES_PER_FILE = 190_000_000
DEDUP_FLUSH_INTERVAL = 10_000


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def iter_json_array(path: Path) -> Iterator[dict[str, Any]]:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError:
        parsed = json.loads(path.read_text(encoding="latin-1"))
    if isinstance(parsed, list):
        for item in parsed:
            yield item if isinstance(item, dict) else {"value": item}
        return
    if isinstance(parsed, dict):
        yielded = False
        for value in parsed.values():
            if isinstance(value, list):
                for item in value:
                    yield item if isinstance(item, dict) else {"value": item}
                yielded = True
                break
        if not yielded:
            yield parsed
        return
    yield {"value": parsed}


def iter_json_lines(path: Path) -> Iterator[dict[str, Any]]:
    for _, parsed in plan.iter_json_line_objects(path):
        yield parsed if isinstance(parsed, dict) else {"value": parsed}


def iter_rows(path: Path) -> Iterator[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        parquet_file = pq.ParquetFile(path)
        for batch in parquet_file.iter_batches(batch_size=256):
            table = batch.to_pydict()
            keys = list(table.keys())
            row_count = len(table[keys[0]]) if keys else 0
            for row_index in range(row_count):
                yield {str(key): table[key][row_index] for key in keys}
        return
    if suffix in {".csv", ".tsv"}:
        separator = "\t" if suffix == ".tsv" else ","
        try:
            iterator = pd.read_csv(path, sep=separator, chunksize=256, encoding="utf-8")
        except UnicodeDecodeError:
            iterator = pd.read_csv(path, sep=separator, chunksize=256, encoding="latin-1")
        for chunk in iterator:
            chunk = chunk.where(pd.notnull(chunk), None)
            for row in chunk.to_dict(orient="records"):
                yield row
        return
    if suffix == ".jsonl":
        yield from iter_json_lines(path)
        return
    if suffix == ".json":
        try:
            yield from iter_json_array(path)
        except json.JSONDecodeError:
            yield from iter_json_lines(path)
        return
    if suffix == ".txt":
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    yield {"text": stripped}
        return
    if suffix in {".md", ".mkd"}:
        for row in plan.markdown_sections(path.read_text(encoding="utf-8", errors="replace"), 1_000_000):
            yield row
        return
    if suffix in {".yaml", ".yml"}:
        for row in plan.load_yaml_rows(path, 1_000_000):
            yield row
        return
    raise ValueError(f"Unsupported file type: {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build retained full-run Groq synthesis inputs.")
    parser.add_argument("--limit-per-dataset", type=int, default=None)
    parser.add_argument("--max-requests-per-file", type=int, default=DEFAULT_MAX_REQUESTS_PER_FILE)
    parser.add_argument("--max-bytes-per-file", type=int, default=DEFAULT_MAX_BYTES_PER_FILE)
    parser.add_argument("--model", default=plan.DEFAULT_MODEL)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-shards", action="store_true")
    parser.add_argument("--dedup-db-path", default=None, help="Optional SQLite registry for cross-run semantic deduplication.")
    parser.add_argument("--seed-output-path", default=None)
    parser.add_argument("--request-output-path", default=None)
    parser.add_argument("--dataset", action="append", default=None, help="Optional dataset name filter.")
    return parser.parse_args()


def relevant_analyses(data: dict[str, Any], dataset_filters: set[str] | None) -> list[dict[str, Any]]:
    analyses: list[dict[str, Any]] = []
    for item in data["datasets"]:
        if item["analysisStatus"] != "ok":
            continue
        if item["kind"] == "local_retained_source" and not (
            plan.is_in_scope_local_retained_source(str(item["name"])) or item.get("inspirationOnly")
        ):
            continue
        if dataset_filters and item["name"] not in dataset_filters:
            continue
        analyses.append(item)
    return analyses


def batch_request_for_seed(seed: dict[str, Any], analysis: dict[str, Any], model: str, request_index: int) -> dict[str, Any]:
    return {
        "custom_id": f"full::{seed['sourceDataset'].replace('/', '--')}::{request_index}",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": plan.groq_request_body(seed, analysis, model),
    }


def jsonl_line(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)


def jsonl_line_size(payload: dict[str, Any]) -> int:
    return len(jsonl_line(payload).encode("utf-8")) + 1


def resolve_output_path(configured_path: str | None, default_path: Path) -> Path:
    return Path(configured_path).resolve() if configured_path else default_path


def prepare_output_dir(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for shard_path in output_dir.glob("batch-*.jsonl"):
        shard_path.unlink()
    for artifact_name in ("normalized-seeds.jsonl", "requests.jsonl", "manifest.json"):
        artifact_path = output_dir / artifact_name
        if artifact_path.exists():
            artifact_path.unlink()


class DedupRegistry:
    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.connection: sqlite3.Connection | None = None
        self._in_memory_seen: set[str] = set()
        self._pending_writes = 0

    def __enter__(self) -> "DedupRegistry":
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.connection = sqlite3.connect(self.path)
            self.connection.execute("PRAGMA journal_mode=WAL")
            self.connection.execute("PRAGMA synchronous=NORMAL")
            self.connection.execute(
                """
                CREATE TABLE IF NOT EXISTS seen_fingerprints (
                    fingerprint TEXT PRIMARY KEY,
                    source_dataset TEXT NOT NULL,
                    seed_id TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self.connection.execute("BEGIN")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.connection is not None:
            self.connection.commit()
            self.connection.close()

    def claim(self, fingerprint: str, *, source_dataset: str, seed_id: str) -> bool:
        if self.connection is None:
            if fingerprint in self._in_memory_seen:
                return False
            self._in_memory_seen.add(fingerprint)
            return True
        cursor = self.connection.execute(
            "INSERT OR IGNORE INTO seen_fingerprints (fingerprint, source_dataset, seed_id, created_at) VALUES (?, ?, ?, ?)",
            (fingerprint, source_dataset, seed_id, now_iso()),
        )
        inserted = cursor.rowcount == 1
        if inserted:
            self._pending_writes += 1
            if self._pending_writes >= DEDUP_FLUSH_INTERVAL:
                self.connection.commit()
                self.connection.execute("BEGIN")
                self._pending_writes = 0
        return inserted


def open_next_shard(output_dir: Path, shard_index: int) -> tuple[TextIO, Path]:
    shard_path = output_dir / f"batch-{shard_index:05d}.jsonl"
    return shard_path.open("w", encoding="utf-8"), shard_path


def inspiration_rows(
    analysis: dict[str, Any],
    *,
    dataset_limit: int | None,
) -> Iterator[tuple[Path, int, dict[str, Any]]]:
    local_path = Path(analysis["localPath"])
    row_cap = int(analysis.get("inspirationRowCap") or 0)
    if dataset_limit is not None:
        row_cap = min(row_cap, dataset_limit)
    if row_cap <= 0:
        return
    data_files = plan.choose_inspiration_files(
        local_path,
        processing_bucket=str(analysis["processingBucket"]),
        kind=str(analysis["kind"]),
    )
    if not data_files:
        return
    rows_per_file = max(1, ceil(row_cap / len(data_files)))
    yielded = 0
    for data_file in data_files:
        for row_index, row in enumerate(plan.load_sample_rows(data_file, rows_per_file)):
            yield data_file, row_index, {str(key): plan.parse_json_maybe(value) for key, value in row.items()}
            yielded += 1
            if yielded >= row_cap:
                return


def main() -> int:
    args = parse_args()
    analysis_data = json.loads(ANALYSIS_PATH.read_text(encoding="utf-8"))
    dataset_filters = set(args.dataset or []) or None
    analyses = relevant_analyses(analysis_data, dataset_filters)
    analysis_manifest = analysis_data["manifest"]

    builder_fingerprint = plan.stable_hash(
        {
            "builder_version": BUILDER_VERSION,
            "analysis_output_fingerprint": analysis_manifest["output_fingerprint"],
            "limit_per_dataset": args.limit_per_dataset,
            "max_requests_per_file": args.max_requests_per_file,
            "max_bytes_per_file": args.max_bytes_per_file,
            "model": args.model,
            "skip_shards": bool(args.skip_shards),
            "dataset_filters": sorted(dataset_filters) if dataset_filters else None,
        }
    )
    output_dir = OUTPUT_ROOT / builder_fingerprint
    manifest_path = output_dir / "manifest.json"
    seed_output_path = resolve_output_path(args.seed_output_path, output_dir / "normalized-seeds.jsonl")
    request_output_path = resolve_output_path(args.request_output_path, output_dir / "requests.jsonl")

    if manifest_path.exists() and not args.force and args.dedup_db_path is None:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("builder_fingerprint") == builder_fingerprint:
            print(f"batch artifacts already exist at {output_dir}")
            return 0

    prepare_output_dir(output_dir)
    seed_output_path.parent.mkdir(parents=True, exist_ok=True)
    request_output_path.parent.mkdir(parents=True, exist_ok=True)

    request_count = 0
    skipped_duplicate_count = 0
    total_source_row_count = 0
    total_request_bytes = 0
    total_seed_bytes = 0
    shard_index = 1
    shard_request_count = 0
    shard_byte_count = 0
    dataset_counts: Counter[str] = Counter()
    dataset_source_row_counts: Counter[str] = Counter()
    shard_paths: list[str] = []
    current_shard_handle: TextIO | None = None
    dedup_db_path = Path(args.dedup_db_path).resolve() if args.dedup_db_path else None
    with (
        DedupRegistry(dedup_db_path) as dedup_registry,
        seed_output_path.open("w", encoding="utf-8") as seed_handle,
        request_output_path.open("w", encoding="utf-8") as request_handle,
    ):
        try:
            for analysis in analyses:
                dataset_name = analysis["name"]
                local_path = Path(analysis["localPath"])
                transform_recipe = plan.analysis_transform_recipe(analysis) if "transformFamily" in analysis else None
                if analysis.get("inspirationOnly"):
                    row_iterator = inspiration_rows(analysis, dataset_limit=args.limit_per_dataset)
                else:
                    data_files = plan.choose_data_files(local_path, kind=analysis["kind"])
                    if not data_files:
                        continue

                    def full_source_rows() -> Iterator[tuple[Path, int, dict[str, Any]]]:
                        for data_file in data_files:
                            for row_index, row in enumerate(iter_rows(data_file)):
                                yield data_file, row_index, {str(key): plan.parse_json_maybe(value) for key, value in row.items()}

                    row_iterator = full_source_rows()

                for data_file, row_index, parsed_row in row_iterator:
                    if analysis["kind"] == "local_retained_source" and not plan.local_retained_row_is_in_scope(dataset_name, parsed_row):
                        continue
                    total_source_row_count += 1
                    dataset_source_row_counts[dataset_name] += 1
                    if args.limit_per_dataset is not None and dataset_counts[dataset_name] >= args.limit_per_dataset:
                        break

                    inferred_shape = plan.infer_shape(dataset_name, parsed_row)
                    if transform_recipe is None:
                        transform_recipe = plan.transform_family_for(dataset_name, analysis["group"], inferred_shape)
                    seed = plan.build_seed_payload(
                        repo_id=dataset_name,
                        group=analysis["group"],
                        inferred_shape=inferred_shape,
                        sample_file=data_file,
                        row_index=row_index,
                        row=parsed_row,
                        transform_recipe=transform_recipe,
                    )

                    if not dedup_registry.claim(
                        str(seed["semanticFingerprint"]),
                        source_dataset=str(seed["sourceDataset"]),
                        seed_id=str(seed["seedId"]),
                    ):
                        skipped_duplicate_count += 1
                        continue

                    request = batch_request_for_seed(seed, analysis, args.model, request_count)
                    seed_line = jsonl_line(seed)
                    request_line = jsonl_line(request)
                    request_line_bytes = len(request_line.encode("utf-8")) + 1
                    if request_line_bytes > args.max_bytes_per_file and not args.skip_shards:
                        raise RuntimeError(
                            f"Single request exceeds shard byte limit for {request['custom_id']}: "
                            f"{request_line_bytes} > {args.max_bytes_per_file}"
                        )

                    seed_handle.write(seed_line + "\n")
                    request_handle.write(request_line + "\n")

                    total_seed_bytes += len(seed_line.encode("utf-8")) + 1
                    total_request_bytes += request_line_bytes
                    request_count += 1
                    dataset_counts[dataset_name] += 1

                    if args.skip_shards:
                        continue

                    if current_shard_handle is None:
                        current_shard_handle, shard_path = open_next_shard(output_dir, shard_index)
                        shard_paths.append(str(shard_path))
                        shard_index += 1
                        shard_request_count = 0
                        shard_byte_count = 0

                    if shard_request_count and (
                        shard_request_count >= args.max_requests_per_file
                        or shard_byte_count + request_line_bytes > args.max_bytes_per_file
                    ):
                        current_shard_handle.close()
                        current_shard_handle, shard_path = open_next_shard(output_dir, shard_index)
                        shard_paths.append(str(shard_path))
                        shard_index += 1
                        shard_request_count = 0
                        shard_byte_count = 0

                    current_shard_handle.write(request_line + "\n")
                    shard_request_count += 1
                    shard_byte_count += request_line_bytes
        finally:
            if current_shard_handle is not None and not current_shard_handle.closed:
                current_shard_handle.close()

    output_fingerprint = plan.stable_hash(
        {
            "builder_fingerprint": builder_fingerprint,
            "request_count": request_count,
            "total_request_bytes": total_request_bytes,
            "dataset_request_counts": dict(sorted(dataset_counts.items())),
        }
    )
    manifest = {
        "generated_at": now_iso(),
        "builder_version": BUILDER_VERSION,
        "builder_fingerprint": builder_fingerprint,
        "output_fingerprint": output_fingerprint,
        "analysis_output_fingerprint": analysis_manifest["output_fingerprint"],
        "model": args.model,
        "limit_per_dataset": args.limit_per_dataset,
        "max_requests_per_file": args.max_requests_per_file,
        "max_bytes_per_file": args.max_bytes_per_file,
        "dataset_filters": sorted(dataset_filters) if dataset_filters else None,
        "dataset_count": len(analyses),
        "source_row_count": total_source_row_count,
        "request_count": request_count,
        "skipped_duplicate_count": skipped_duplicate_count,
        "dataset_source_row_counts": dict(sorted(dataset_source_row_counts.items())),
        "dataset_request_counts": dict(sorted(dataset_counts.items())),
        "seed_path": str(seed_output_path),
        "request_path": str(request_output_path),
        "seed_bytes": total_seed_bytes,
        "request_bytes": total_request_bytes,
        "request_gib": round(total_request_bytes / (1024**3), 3),
        "minimum_line_limited_batch_count": ceil(request_count / args.max_requests_per_file) if request_count else 0,
        "minimum_size_limited_batch_count": ceil(total_request_bytes / args.max_bytes_per_file) if total_request_bytes else 0,
        "shard_count": len(shard_paths),
        "skip_shards": bool(args.skip_shards),
        "dedup_db_path": str(dedup_db_path) if dedup_db_path else None,
        "shards": shard_paths,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"built {request_count} requests across {len(shard_paths)} shard(s) in {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
