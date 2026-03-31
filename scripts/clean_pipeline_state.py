#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any

import materialize_corpus_layers as materialize
import pipeline_paths as paths

WORKSPACE_ROOT = paths.WORKSPACE_ROOT
DATASETS_ROOT = paths.DATASETS_ROOT
PROCESS_ROOT = paths.INTERMEDIATE_ROOT
NORMALIZATION_ROOT = paths.INTERMEDIATE_NORMALIZED_ROOT
SYNTHESIS_BATCH_ROOT = paths.INTERMEDIATE_SYNTHESIS_BATCH_ROOT
SEED_PATH = NORMALIZATION_ROOT / "sample-normalized-seeds.jsonl"
REQUEST_PATH = NORMALIZATION_ROOT / "groq-sample-batch.jsonl"
ARCHIVE_ROOT = paths.ARCHIVE_ROOT / "pipeline-state"
LATEST_REPORT_PATH = paths.INTERMEDIATE_MAINTENANCE_ROOT / "pipeline-cleanup-report.json"


def now_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Archive stale Groq sample batches and incomplete synthesis batch runs.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--write-report", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def active_sample_batch_dirs() -> tuple[set[Path], dict[str, Any]]:
    seeds = materialize.read_jsonl(SEED_PATH)
    request_rows = materialize.read_jsonl(REQUEST_PATH)
    request_index = materialize.load_request_index(request_rows)
    seeds_by_dataset: dict[str, list[dict[str, Any]]] = {}
    for seed in sorted(seeds, key=lambda item: (item["sourceDataset"], int(item.get("seedSelectionRank", 0)))):
        seeds_by_dataset.setdefault(str(seed["sourceDataset"]), []).append(seed)
    expected_seed_by_custom_id: dict[str, dict[str, Any]] = {}
    for row in request_rows:
        custom_id = str(row["custom_id"])
        parts = custom_id.split("::")
        if len(parts) != 3:
            continue
        dataset_name = parts[1].replace("--", "/")
        seed_index = int(parts[2])
        dataset_seeds = seeds_by_dataset.get(dataset_name) or []
        if seed_index < len(dataset_seeds):
            expected_seed_by_custom_id[custom_id] = dataset_seeds[seed_index]
    batch_dirs = materialize.find_all_completed_batch_dirs(NORMALIZATION_ROOT)
    diagnostics = {
        "completedBatchDirCount": len(batch_dirs),
        "validOutputCount": 0,
        "unexpectedCustomIdCount": 0,
        "invalidGroqResponseCount": 0,
        "rawSchemaRejectedCount": 0,
        "canonicalSchemaRejectedCount": 0,
        "datasetMismatchCount": 0,
        "transformMismatchCount": 0,
        "triggerMismatchCount": 0,
    }
    selected_by_custom_id: dict[str, dict[str, Any]] = {}

    for batch_dir in batch_dirs:
        status = read_json(batch_dir / "batch-status.json")
        completed_at = int(status.get("completed_at") or 0)
        for row in materialize.read_jsonl(batch_dir / "output.jsonl"):
            custom_id = str(row.get("custom_id") or "")
            expected_seed = expected_seed_by_custom_id.get(custom_id)
            if expected_seed is None:
                diagnostics["unexpectedCustomIdCount"] += 1
                continue
            request_payload = request_index.get(custom_id)
            if request_payload is None:
                diagnostics["unexpectedCustomIdCount"] += 1
                continue
            parsed_output, failure = materialize.parse_and_upgrade_groq_output(row, request_payload, expected_seed)
            if failure is not None:
                if failure["kind"] == "parse":
                    diagnostics["invalidGroqResponseCount"] += 1
                elif failure["kind"] == "raw_schema":
                    diagnostics["rawSchemaRejectedCount"] += 1
                else:
                    diagnostics["canonicalSchemaRejectedCount"] += 1
                continue
            assert parsed_output is not None
            parsed = parsed_output["script"]
            if parsed["sourceDataset"] != expected_seed["sourceDataset"]:
                diagnostics["datasetMismatchCount"] += 1
                continue
            if parsed["transformFamily"] != expected_seed["transformFamily"]:
                diagnostics["transformMismatchCount"] += 1
                continue
            if parsed["shouldTriggerScamDefense"] != expected_seed["shouldTriggerScamDefense"]:
                diagnostics["triggerMismatchCount"] += 1
                continue
            diagnostics["validOutputCount"] += 1
            current = selected_by_custom_id.get(custom_id)
            if current is None or completed_at > int(current["completedAt"]):
                selected_by_custom_id[custom_id] = {
                    "batchDir": str(batch_dir.resolve()),
                    "completedAt": completed_at,
                    "semanticFingerprint": request_payload["semanticFingerprint"],
                }

    missing_custom_ids = sorted(set(expected_seed_by_custom_id) - set(selected_by_custom_id))
    if missing_custom_ids:
        examples = ", ".join(missing_custom_ids[:10])
        raise RuntimeError(
            f"Missing usable retained Groq outputs for {len(missing_custom_ids)} request(s). Examples: {examples}"
        )

    selected_lineage_by_semantic: dict[str, dict[str, Any]] = {}
    for row in selected_by_custom_id.values():
        semantic_fingerprint = str(row["semanticFingerprint"])
        current = selected_lineage_by_semantic.get(semantic_fingerprint)
        candidate_key = int(row["completedAt"])
        if current is None or candidate_key > int(current["completedAt"]):
            selected_lineage_by_semantic[semantic_fingerprint] = row

    active_dirs = {Path(row["batchDir"]).resolve() for row in selected_lineage_by_semantic.values()}
    diagnostics_payload = {
        "selectedScriptCount": len(selected_by_custom_id),
        "activeBatchDirCount": len(active_dirs),
        "expectedRequestCount": len(expected_seed_by_custom_id),
        "generationDiagnostics": diagnostics,
    }
    return active_dirs, diagnostics_payload


def stale_normalization_batches(active_batch_dirs: set[Path]) -> list[dict[str, str]]:
    stale: list[dict[str, str]] = []
    for batch_dir in sorted(NORMALIZATION_ROOT.glob("groq-batch-batch_*")):
        resolved = batch_dir.resolve()
        if resolved in active_batch_dirs:
            continue
        status_path = batch_dir / "batch-status.json"
        output_path = batch_dir / "output.jsonl"
        if output_path.exists():
            reason = "superseded_groq_sample_batch"
        elif status_path.exists():
            reason = "empty_or_failed_groq_sample_batch"
        else:
            reason = "orphan_groq_sample_batch"
        stale.append({"path": str(resolved), "name": batch_dir.name, "reason": reason})
    return stale


def incomplete_synthesis_batches() -> list[dict[str, str]]:
    incomplete: list[dict[str, str]] = []
    for batch_dir in sorted(SYNTHESIS_BATCH_ROOT.iterdir()):
        if not batch_dir.is_dir():
            continue
        if (batch_dir / "manifest.json").exists():
            continue
        shard_count = len(list(batch_dir.glob("batch-*.jsonl")))
        incomplete.append(
            {
                "path": str(batch_dir.resolve()),
                "name": batch_dir.name,
                "reason": "incomplete_synthesis_batch",
                "shardCount": str(shard_count),
            }
        )
    return incomplete


def archive_entries(entries: list[dict[str, str]], destination_root: Path, *, dry_run: bool) -> list[dict[str, str]]:
    archived: list[dict[str, str]] = []
    for entry in entries:
        source = Path(entry["path"])
        destination = destination_root / source.name
        archived.append({**entry, "archivePath": str(destination)})
        if dry_run:
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
    return archived


def cleanup_report(*, dry_run: bool) -> dict[str, Any]:
    active_dirs, diagnostics = active_sample_batch_dirs()
    stale_batches = stale_normalization_batches(active_dirs)
    incomplete_batches = incomplete_synthesis_batches()
    archive_run_root = ARCHIVE_ROOT / now_stamp()
    archived_normalization = archive_entries(
        stale_batches,
        archive_run_root / "normalization-plan",
        dry_run=dry_run,
    )
    archived_synthesis = archive_entries(
        incomplete_batches,
        archive_run_root / "synthesis-batches",
        dry_run=dry_run,
    )
    return {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "dryRun": dry_run,
        "activeNormalizationBatchDirs": sorted(str(path) for path in active_dirs),
        "selectionDiagnostics": diagnostics,
        "archivedNormalizationBatches": archived_normalization,
        "archivedSynthesisBatches": archived_synthesis,
        "archiveRoot": str(archive_run_root),
    }


def main() -> int:
    args = parse_args()
    report = cleanup_report(dry_run=args.dry_run)
    if args.write_report:
        write_json(LATEST_REPORT_PATH, report)
        if not args.dry_run:
            write_json(Path(report["archiveRoot"]) / "cleanup-report.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
