#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import analyze_and_prepare_synthesis as plan
import pipeline_paths as paths

WORKSPACE_ROOT = paths.WORKSPACE_ROOT
DATASETS_ROOT = paths.DATASETS_ROOT
ANALYSIS_PATH = paths.INTERMEDIATE_NORMALIZED_ROOT / "analysis.json"
RUN_ROOT = paths.LIVE_SWEEP_ROOT
STATE_PATH = RUN_ROOT / "sweep-state.json"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full live dataset synthesis sweep with bounded dataset concurrency.")
    parser.add_argument("--state-path", default=str(STATE_PATH))
    parser.add_argument("--run-root", default=str(RUN_ROOT))
    parser.add_argument("--dataset", action="append", default=None)
    parser.add_argument("--max-attempts", type=int, default=4)
    parser.add_argument("--transport", choices=("batch", "direct"), default="batch")
    parser.add_argument("--provider", choices=("groq", "cerebras"), default="groq")
    parser.add_argument("--provider-plan", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--groq-model", default=None)
    parser.add_argument("--cerebras-model", default=None)
    parser.add_argument("--fallback-provider", choices=("groq", "cerebras"), default=None)
    parser.add_argument("--fallback-model", default=None)
    parser.add_argument("--max-concurrent-datasets", type=int, default=4)
    parser.add_argument("--max-concurrent-shards", type=int, default=4)
    parser.add_argument("--max-concurrent-requests", type=int, default=8)
    parser.add_argument("--completion-window", default="24h")
    parser.add_argument("--timeout-seconds", type=int, default=86400)
    parser.add_argument("--poll-interval-seconds", type=int, default=20)
    parser.add_argument("--stale-running-seconds", type=int, default=120)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def in_scope_datasets(dataset_filters: set[str] | None) -> list[str]:
    analysis = read_json(ANALYSIS_PATH)
    names: list[str] = []
    for item in analysis["datasets"]:
        if item.get("analysisStatus") != "ok":
            continue
        if item.get("kind") == "local_retained_source" and not (
            plan.is_in_scope_local_retained_source(str(item["name"])) or item.get("inspirationOnly")
        ):
            continue
        if dataset_filters and item["name"] not in dataset_filters:
            continue
        names.append(item["name"])
    return names


def dataset_slug(dataset_name: str) -> str:
    return dataset_name.replace("/", "--")


def summarize_dataset_state(dataset_name: str, state_file: Path) -> dict[str, Any]:
    dataset_run_state = read_json(state_file)
    record: dict[str, Any] = {
        "dataset": dataset_name,
        "status": dataset_run_state.get("status") or "unknown",
        "startedAt": dataset_run_state.get("startedAt"),
        "finishedAt": dataset_run_state.get("completedAt") or dataset_run_state.get("failedAt"),
        "datasetStatePath": str(state_file),
        "attemptCount": len(dataset_run_state.get("attempts") or []),
        "finalAuditPath": dataset_run_state.get("finalAuditPath"),
    }
    if dataset_run_state.get("status") == "running":
        record["source"] = "existing-run"
    elif dataset_run_state.get("status") == "completed":
        record["source"] = "existing-completed"
    return record


def latest_run_activity_timestamp(state_file: Path) -> float:
    latest = state_file.stat().st_mtime
    run_dir = state_file.parent
    patterns = (
        "attempt-*/direct-*/batch-status.json",
        "attempt-*/submission-state-*.json",
        "attempt-*/groq-batch-*/sync-summary.json",
    )
    for pattern in patterns:
        for path in run_dir.glob(pattern):
            latest = max(latest, path.stat().st_mtime)
    return latest


def is_stale_running_state(state_file: Path, stale_running_seconds: int) -> bool:
    return (time.time() - latest_run_activity_timestamp(state_file)) > stale_running_seconds


def execute_dataset(dataset_name: str, args: argparse.Namespace) -> dict[str, Any]:
    command = [
        sys.executable,
        str(Path(__file__).resolve().parent / "run_dataset_live_cycle.py"),
        "--dataset",
        dataset_name,
        "--run-root",
        str(Path(args.run_root).resolve()),
        "--max-attempts",
        str(args.max_attempts),
        "--transport",
        args.transport,
        "--provider",
        args.provider,
        "--max-concurrent-shards",
        str(args.max_concurrent_shards),
        "--max-concurrent-requests",
        str(args.max_concurrent_requests),
        "--completion-window",
        args.completion_window,
        "--timeout-seconds",
        str(args.timeout_seconds),
        "--poll-interval-seconds",
        str(args.poll_interval_seconds),
    ]
    if args.provider_plan:
        command.extend(["--provider-plan", args.provider_plan])
    if args.model:
        command.extend(["--model", args.model])
    if args.groq_model:
        command.extend(["--groq-model", args.groq_model])
    if args.cerebras_model:
        command.extend(["--cerebras-model", args.cerebras_model])
    if args.fallback_provider:
        command.extend(["--fallback-provider", args.fallback_provider])
    if args.fallback_model:
        command.extend(["--fallback-model", args.fallback_model])
    if args.force:
        command.append("--force")
    started_at = now_iso()
    result = subprocess.run(command, cwd=DATASETS_ROOT, capture_output=True, text=True)
    record: dict[str, Any] = {
        "dataset": dataset_name,
        "startedAt": started_at,
        "finishedAt": now_iso(),
        "returncode": result.returncode,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
        "status": "completed" if result.returncode == 0 else "failed",
    }
    if result.returncode == 0 and result.stdout.strip():
        state_file = Path(result.stdout.strip().splitlines()[-1]).resolve()
        if state_file.exists():
            record.update(summarize_dataset_state(dataset_name, state_file))
    return record


def build_state_payload(
    *,
    dataset_names: list[str],
    rows_by_dataset: dict[str, dict[str, Any]],
    pending_count: int = 0,
    args: argparse.Namespace | None = None,
) -> dict[str, Any]:
    ordered_rows = [rows_by_dataset[name] for name in dataset_names if name in rows_by_dataset]
    payload = {
        "updatedAt": now_iso(),
        "datasetCount": len(dataset_names),
        "completedCount": sum(1 for item in ordered_rows if item.get("status") == "completed"),
        "failedCount": sum(1 for item in ordered_rows if item.get("status") == "failed"),
        "runningCount": sum(1 for item in ordered_rows if item.get("status") == "running"),
        "pendingCount": pending_count,
        "datasets": ordered_rows,
    }
    if args is not None:
        payload["transport"] = args.transport
        payload["provider"] = args.provider
        payload["providerPlan"] = args.provider_plan
        payload["maxConcurrentDatasets"] = args.max_concurrent_datasets
        payload["shardsPerDataset"] = args.max_concurrent_shards
        payload["requestConcurrency"] = args.max_concurrent_requests
        payload["completionWindow"] = args.completion_window
        payload["timeoutSeconds"] = args.timeout_seconds
        payload["pollIntervalSeconds"] = args.poll_interval_seconds
    return payload


def refresh_external_running_rows(
    *,
    rows_by_dataset: dict[str, dict[str, Any]],
    external_state_paths: dict[str, Path],
) -> None:
    for dataset_name, state_path in external_state_paths.items():
        if not state_path.exists():
            continue
        record = rows_by_dataset.get(dataset_name)
        if record is None or record.get("status") != "running":
            continue
        refreshed = summarize_dataset_state(dataset_name, state_path)
        if refreshed.get("status") != "running":
            rows_by_dataset[dataset_name] = refreshed


def main() -> int:
    args = parse_args()
    dataset_filters = set(args.dataset or []) or None
    dataset_names = in_scope_datasets(dataset_filters)
    state_path = Path(args.state_path).resolve()
    prior_state = read_json(state_path) if state_path.exists() and not args.force else {"datasets": []}
    prior_rows = {item["dataset"]: item for item in prior_state.get("datasets", [])}
    rows_by_dataset: dict[str, dict[str, Any]] = {}
    pending_datasets: list[str] = []
    run_root = Path(args.run_root).resolve()
    external_state_paths: dict[str, Path] = {}

    for dataset_name in dataset_names:
        per_dataset_state_path = run_root / dataset_slug(dataset_name) / "state.json"
        if per_dataset_state_path.exists() and not args.force:
            summarized = summarize_dataset_state(dataset_name, per_dataset_state_path)
            if summarized["status"] == "running" and is_stale_running_state(per_dataset_state_path, args.stale_running_seconds):
                pending_datasets.append(dataset_name)
                continue
            if summarized["status"] in {"completed", "running"}:
                rows_by_dataset[dataset_name] = summarized
                if summarized["status"] == "running":
                    external_state_paths[dataset_name] = per_dataset_state_path
                continue
        existing = prior_rows.get(dataset_name)
        if existing and existing.get("status") == "completed" and not args.force:
            rows_by_dataset[dataset_name] = existing
            continue
        pending_datasets.append(dataset_name)

    refresh_external_running_rows(rows_by_dataset=rows_by_dataset, external_state_paths=external_state_paths)
    write_json(
        state_path,
        build_state_payload(
            dataset_names=dataset_names,
            rows_by_dataset=rows_by_dataset,
            pending_count=len(pending_datasets),
            args=args,
        ),
    )

    max_workers = max(args.max_concurrent_datasets, 1)
    running: dict[Future[dict[str, Any]], str] = {}
    failed_records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        while pending_datasets or running:
            while pending_datasets and len(running) < max_workers:
                dataset_name = pending_datasets.pop(0)
                rows_by_dataset[dataset_name] = {
                    "dataset": dataset_name,
                    "startedAt": now_iso(),
                    "status": "running",
                    "source": "current-sweep",
                }
                running[executor.submit(execute_dataset, dataset_name, args)] = dataset_name
            refresh_external_running_rows(rows_by_dataset=rows_by_dataset, external_state_paths=external_state_paths)
            write_json(
                state_path,
                build_state_payload(
                    dataset_names=dataset_names,
                    rows_by_dataset=rows_by_dataset,
                    pending_count=len(pending_datasets),
                    args=args,
                ),
            )
            if not running:
                break
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                dataset_name = running.pop(future)
                record = future.result()
                rows_by_dataset[dataset_name] = record
                if record.get("status") == "failed":
                    failed_records.append(record)
                refresh_external_running_rows(rows_by_dataset=rows_by_dataset, external_state_paths=external_state_paths)
                write_json(
                    state_path,
                    build_state_payload(
                        dataset_names=dataset_names,
                        rows_by_dataset=rows_by_dataset,
                        pending_count=len(pending_datasets),
                        args=args,
                    ),
                )

    refresh_external_running_rows(rows_by_dataset=rows_by_dataset, external_state_paths=external_state_paths)
    state = build_state_payload(
        dataset_names=dataset_names,
        rows_by_dataset=rows_by_dataset,
        pending_count=len(pending_datasets),
        args=args,
    )
    if failed_records:
        state["overallStatus"] = "failed"
    elif any(item.get("status") == "running" for item in state["datasets"]):
        state["overallStatus"] = "in_progress"
    else:
        state["overallStatus"] = "completed"
    write_json(state_path, state)
    if failed_records:
        failed_dataset_names = ", ".join(record["dataset"] for record in failed_records)
        raise SystemExit(f"Dataset sweep failed for: {failed_dataset_names}")
    print(str(state_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
