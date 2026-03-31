#!/usr/bin/env python3
"""
Run retained synthesis batch preparation one dataset at a time with resumable state.

This runner prepares per-dataset batch artifacts and reuses a persistent semantic dedup registry.
It does not submit Groq jobs itself; it makes the build stage resumable and observable.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import build_synthesis_batches as batches
import pipeline_paths as paths

WORKSPACE_ROOT = paths.WORKSPACE_ROOT
ANALYSIS_PATH = paths.INTERMEDIATE_NORMALIZED_ROOT / "analysis.json"
STATE_PATH = paths.INTERMEDIATE_RUN_ROOT / "sequential-build" / "state.json"
DEDUP_DB_PATH = paths.INTERMEDIATE_RUN_ROOT / "sequential-build" / "semantic-fingerprints.sqlite"
RUNNER_VERSION = "2026-03-29-sequential-build-v1"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare synthesis batches one dataset at a time with resumable state.")
    parser.add_argument("--state-path", default=str(STATE_PATH))
    parser.add_argument("--dedup-db-path", default=str(DEDUP_DB_PATH))
    parser.add_argument("--limit-per-dataset", type=int, default=None)
    parser.add_argument("--dataset", action="append", default=None, help="Optional dataset name filter.")
    parser.add_argument("--force", action="store_true", help="Rebuild datasets even if the state file marks them complete.")
    return parser.parse_args()


def read_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"version": RUNNER_VERSION, "datasets": []}
    return json.loads(path.read_text(encoding="utf-8"))


def write_state(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def latest_manifest_for_dataset(dataset_name: str) -> Path:
    candidates: list[tuple[float, Path]] = []
    for manifest_path in batches.OUTPUT_ROOT.glob("*/manifest.json"):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("dataset_filters") == [dataset_name]:
            candidates.append((manifest_path.stat().st_mtime, manifest_path))
    if not candidates:
        raise FileNotFoundError(f"No synthesis manifest found for dataset {dataset_name}")
    candidates.sort()
    return candidates[-1][1]


def main() -> int:
    args = parse_args()
    analysis = json.loads(ANALYSIS_PATH.read_text(encoding="utf-8"))
    dataset_filters = set(args.dataset or []) or None
    relevant = batches.relevant_analyses(analysis, dataset_filters)
    state_path = Path(args.state_path).resolve()
    dedup_db_path = Path(args.dedup_db_path).resolve()
    state = read_state(state_path)
    dataset_state = {item["dataset"]: item for item in state.get("datasets", [])}
    run_records: list[dict[str, Any]] = []

    for analysis_item in relevant:
        dataset_name = analysis_item["name"]
        previous = dataset_state.get(dataset_name)
        if previous and previous.get("status") == "completed" and not args.force:
            run_records.append(previous)
            continue

        command = [
            sys.executable,
            str(Path(__file__).resolve().parent / "build_synthesis_batches.py"),
            "--dataset",
            dataset_name,
            "--dedup-db-path",
            str(dedup_db_path),
            "--force",
        ]
        if args.limit_per_dataset is not None:
            command.extend(["--limit-per-dataset", str(args.limit_per_dataset)])

        started_at = now_iso()
        result = subprocess.run(command, capture_output=True, text=True)
        record: dict[str, Any] = {
            "dataset": dataset_name,
            "startedAt": started_at,
            "finishedAt": now_iso(),
            "command": command,
            "returncode": result.returncode,
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
        }
        if result.returncode == 0:
            manifest_path = latest_manifest_for_dataset(dataset_name)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            record.update(
                {
                    "status": "completed",
                    "manifestPath": str(manifest_path),
                    "requestCount": manifest["request_count"],
                    "sourceRowCount": manifest["source_row_count"],
                    "skippedDuplicateCount": manifest["skipped_duplicate_count"],
                }
            )
        else:
            record["status"] = "failed"
            run_records.append(record)
            state["datasets"] = run_records
            state["updatedAt"] = now_iso()
            write_state(state_path, state)
            raise SystemExit(f"Dataset build failed for {dataset_name}: {result.stderr or result.stdout}")

        run_records.append(record)
        state["datasets"] = run_records
        state["updatedAt"] = now_iso()
        write_state(state_path, state)

    state["version"] = RUNNER_VERSION
    state["updatedAt"] = now_iso()
    state["datasetCount"] = len(run_records)
    state["completedCount"] = sum(1 for item in run_records if item.get("status") == "completed")
    state["failedCount"] = sum(1 for item in run_records if item.get("status") == "failed")
    write_state(state_path, state)
    print(f"updated sequential build state at {state_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
