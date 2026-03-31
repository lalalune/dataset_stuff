#!/usr/bin/env python3
from __future__ import annotations

import argparse
from math import ceil
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import analyze_and_prepare_synthesis as plan
import materialize_corpus_layers as materialize


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a retry batch from unresolved synthesis requests.")
    parser.add_argument("--manifest-path", required=True)
    parser.add_argument("--batch-dir", action="append", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def jsonl_line_bytes(row: dict[str, Any]) -> int:
    return len(json.dumps(row, ensure_ascii=False).encode("utf-8")) + 1


def write_shards(
    rows: list[dict[str, Any]],
    *,
    output_dir: Path,
    max_requests_per_file: int,
    max_bytes_per_file: int,
) -> list[str]:
    shard_paths: list[str] = []
    current_rows: list[dict[str, Any]] = []
    current_bytes = 0
    shard_index = 1

    def flush() -> None:
        nonlocal current_rows, current_bytes, shard_index
        if not current_rows:
            return
        shard_path = output_dir / f"batch-{shard_index:05d}.jsonl"
        write_jsonl(shard_path, current_rows)
        shard_paths.append(str(shard_path))
        shard_index += 1
        current_rows = []
        current_bytes = 0

    for row in rows:
        row_bytes = jsonl_line_bytes(row)
        if row_bytes > max_bytes_per_file:
            raise RuntimeError(
                f"Retry request {row.get('custom_id')} exceeds shard byte limit: {row_bytes} > {max_bytes_per_file}"
            )
        if current_rows and (
            len(current_rows) >= max_requests_per_file or current_bytes + row_bytes > max_bytes_per_file
        ):
            flush()
        current_rows.append(row)
        current_bytes += row_bytes
    flush()
    return shard_paths


def successful_custom_ids(
    request_index: dict[str, dict[str, Any]],
    seeds_by_semantic: dict[str, dict[str, Any]],
    batch_dirs: list[Path],
) -> set[str]:
    successes: set[str] = set()
    for batch_dir in batch_dirs:
        output_path = batch_dir / "output.jsonl"
        if not output_path.exists():
            continue
        for row in read_jsonl(output_path):
            custom_id = str(row.get("custom_id") or "")
            request_payload = request_index.get(custom_id)
            if request_payload is None:
                continue
            seed = seeds_by_semantic.get(request_payload["semanticFingerprint"])
            if seed is None:
                continue
            parsed_output, failure = materialize.parse_and_upgrade_groq_output(row, request_payload, seed)
            if failure is None and parsed_output is not None:
                successes.add(custom_id)
    return successes


def main() -> int:
    args = parse_args()
    manifest_path = Path(args.manifest_path).resolve()
    batch_dirs = [Path(path).resolve() for path in args.batch_dir]
    output_root = Path(args.output_root).resolve()
    manifest = read_json(manifest_path)
    request_rows = read_jsonl(Path(manifest["request_path"]))
    seed_rows = read_jsonl(Path(manifest["seed_path"]))
    request_index = materialize.load_request_index(request_rows)
    seeds_by_semantic = {row["semanticFingerprint"]: row for row in seed_rows}
    success_ids = successful_custom_ids(request_index, seeds_by_semantic, batch_dirs)
    unresolved_rows = [row for row in request_rows if str(row["custom_id"]) not in success_ids]

    fingerprint = plan.stable_hash(
        {
            "parent_manifest": str(manifest_path),
            "batch_dirs": [str(path) for path in batch_dirs],
            "unresolved_custom_ids": [str(row["custom_id"]) for row in unresolved_rows],
        }
    )
    output_dir = output_root / fingerprint
    manifest_out = output_dir / "manifest.json"
    if output_dir.exists() and args.force:
        for path in output_dir.glob("*"):
            if path.is_file():
                path.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)

    filtered_request_path = output_dir / "requests.jsonl"
    write_jsonl(filtered_request_path, unresolved_rows)
    max_requests_per_file = int(manifest.get("max_requests_per_file") or 1000)
    max_bytes_per_file = int(manifest.get("max_bytes_per_file") or 190_000_000)
    shard_paths = write_shards(
        unresolved_rows,
        output_dir=output_dir,
        max_requests_per_file=max_requests_per_file,
        max_bytes_per_file=max_bytes_per_file,
    )
    write_json(
        manifest_out,
        {
            "generatedAt": now_iso(),
            "parentManifestPath": str(manifest_path),
            "seed_path": str(Path(manifest["seed_path"]).resolve()),
            "request_path": str(filtered_request_path),
            "request_count": len(unresolved_rows),
            "resolved_count": len(success_ids),
            "unresolved_custom_ids": [str(row["custom_id"]) for row in unresolved_rows],
            "dataset_filters": manifest.get("dataset_filters"),
            "max_requests_per_file": max_requests_per_file,
            "max_bytes_per_file": max_bytes_per_file,
            "minimum_line_limited_batch_count": ceil(len(unresolved_rows) / max_requests_per_file) if unresolved_rows else 0,
            "minimum_size_limited_batch_count": ceil(sum(jsonl_line_bytes(row) for row in unresolved_rows) / max_bytes_per_file) if unresolved_rows else 0,
            "shard_count": len(shard_paths),
            "shards": shard_paths,
            "output_fingerprint": fingerprint,
        },
    )
    print(str(manifest_out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
