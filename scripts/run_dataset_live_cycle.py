#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pipeline_paths as paths

WORKSPACE_ROOT = paths.WORKSPACE_ROOT
DATASETS_ROOT = paths.DATASETS_ROOT
PROCESS_ROOT = paths.INTERMEDIATE_ROOT
RUN_ROOT = paths.LIVE_SWEEP_ROOT


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def dataset_slug(dataset_name: str) -> str:
    return dataset_name.replace("/", "--")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one dataset through live provider-backed synthesis with retries until complete.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--run-root", default=str(RUN_ROOT))
    parser.add_argument("--max-attempts", type=int, default=4)
    parser.add_argument("--transport", choices=("batch", "direct"), default="batch")
    parser.add_argument("--provider", choices=("groq", "cerebras"), default="groq")
    parser.add_argument("--provider-plan", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--groq-model", default=None)
    parser.add_argument("--cerebras-model", default=None)
    parser.add_argument("--fallback-provider", choices=("groq", "cerebras"), default=None)
    parser.add_argument("--fallback-model", default=None)
    parser.add_argument("--max-concurrent-shards", type=int, default=4)
    parser.add_argument("--max-concurrent-requests", type=int, default=8)
    parser.add_argument("--completion-window", default="24h")
    parser.add_argument("--timeout-seconds", type=int, default=86400)
    parser.add_argument("--poll-interval-seconds", type=int, default=20)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_command(command: list[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=cwd, capture_output=True, text=True)


def unique_paths(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        normalized = str(value or "").strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        ordered.append(normalized)
    return ordered


def existing_attempt_batch_dirs(run_state: dict[str, Any]) -> list[str]:
    batch_dirs: list[str] = []
    for attempt in run_state.get("attempts") or []:
        batch_dirs.extend(str(path) for path in attempt.get("batchDirs") or [])
    batch_dirs.extend(str(path) for path in run_state.get("batchDirs") or [])
    return unique_paths(batch_dirs)


def upsert_attempt_record(run_state: dict[str, Any], attempt_record: dict[str, Any]) -> None:
    attempts = list(run_state.get("attempts") or [])
    attempt_number = int(attempt_record["attempt"])
    for index, existing in enumerate(attempts):
        if int(existing.get("attempt") or 0) == attempt_number:
            attempts[index] = attempt_record
            run_state["attempts"] = attempts
            return
    attempts.append(attempt_record)
    attempts.sort(key=lambda item: int(item.get("attempt") or 0))
    run_state["attempts"] = attempts


def next_attempt_index(existing_state: dict[str, Any], *, force: bool) -> int:
    if force:
        return 1
    attempts = [int(item.get("attempt") or 0) for item in existing_state.get("attempts") or []]
    if existing_state.get("status") == "failed" and attempts:
        return max(attempts) + 1
    return 1


def latest_manifest_for_dataset(dataset_name: str) -> Path:
    candidates: list[tuple[float, Path]] = []
    for manifest_path in paths.INTERMEDIATE_SYNTHESIS_BATCH_ROOT.glob("*/manifest.json"):
        manifest = read_json(manifest_path)
        if manifest.get("dataset_filters") == [dataset_name]:
            candidates.append((manifest_path.stat().st_mtime, manifest_path))
    if not candidates:
        raise FileNotFoundError(f"No manifest found for dataset {dataset_name}")
    candidates.sort()
    return candidates[-1][1]


def command_or_die(command: list[str], *, cwd: Path, label: str) -> subprocess.CompletedProcess[str]:
    result = run_command(command, cwd=cwd)
    if result.returncode != 0:
        raise SystemExit(f"{label} failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}")
    return result


def manifest_shard_paths(manifest_path: Path) -> list[Path]:
    manifest = read_json(manifest_path)
    shard_paths = [Path(path).resolve() for path in manifest.get("shards") or []]
    if shard_paths:
        return shard_paths
    batch_path = manifest.get("batch_path")
    if batch_path:
        return [Path(batch_path).resolve()]
    candidate = manifest_path.parent / "batch-00001.jsonl"
    if candidate.exists():
        return [candidate.resolve()]
    return []


def parse_provider_plan(args: argparse.Namespace) -> list[str]:
    if args.provider_plan:
        providers = unique_paths(args.provider_plan.split(","))
    else:
        providers = [args.provider]
        if args.fallback_provider:
            providers = unique_paths([args.provider, args.fallback_provider])
    if not providers:
        raise SystemExit("No providers configured.")
    invalid = [provider for provider in providers if provider not in {"groq", "cerebras"}]
    if invalid:
        raise SystemExit(f"Invalid providers in provider plan: {', '.join(invalid)}")
    if args.transport == "batch" and providers != ["groq"]:
        raise SystemExit("Batch transport only supports groq.")
    return providers


def model_override_for_provider(provider: str, args: argparse.Namespace) -> str | None:
    if provider == "groq":
        return args.groq_model or (args.model if args.provider == "groq" else None)
    if provider == "cerebras":
        return args.cerebras_model or (args.model if args.provider == "cerebras" else None)
    raise SystemExit(f"Unsupported provider {provider}")


def shard_provider_pair(dataset_name: str, shard_index: int, provider_plan: list[str]) -> tuple[str, str | None]:
    if len(provider_plan) == 1:
        return provider_plan[0], None
    plan_offset = int(hashlib.sha256(dataset_name.encode("utf-8")).hexdigest(), 16) % len(provider_plan)
    primary_index = (plan_offset + shard_index - 1) % len(provider_plan)
    fallback_index = (primary_index + 1) % len(provider_plan)
    return provider_plan[primary_index], provider_plan[fallback_index]


def process_shard(
    *,
    attempt_dir: Path,
    current_manifest_path: Path,
    dataset_name: str,
    shard_index: int,
    batch_path: Path,
    transport: str,
    provider_plan: list[str],
    model_overrides: dict[str, str | None],
    max_concurrent_requests: int,
    completion_window: str,
    poll_interval_seconds: int,
    timeout_seconds: int,
) -> str:
    provider, fallback_provider = shard_provider_pair(dataset_name, shard_index, provider_plan)
    model = model_overrides.get(provider)
    fallback_model = model_overrides.get(fallback_provider) if fallback_provider else None
    if transport == "direct":
        direct_output_dir = attempt_dir / f"direct-{provider}-{shard_index:05d}"
        direct_command = [
            sys.executable,
            str(Path(__file__).resolve().parent / "run_groq_direct_requests.py"),
            "--manifest-path",
            str(current_manifest_path),
            "--batch-path",
            str(batch_path),
            "--output-dir",
            str(direct_output_dir),
            "--provider",
            provider,
            "--max-concurrency",
            str(max_concurrent_requests),
            "--request-timeout-seconds",
            str(timeout_seconds),
        ]
        if model:
            direct_command.extend(["--model", model])
        if fallback_provider:
            direct_command.extend(["--fallback-provider", fallback_provider])
        if fallback_model:
            direct_command.extend(["--fallback-model", fallback_model])
        command_or_die(direct_command, cwd=DATASETS_ROOT, label=f"direct shard {shard_index}")
        return str(direct_output_dir.resolve())

    submit_state_path = attempt_dir / f"submission-state-{shard_index:05d}.json"
    if not submit_state_path.exists():
        submit_command = [
            sys.executable,
            str(Path(__file__).resolve().parent / "submit_groq_batch.py"),
            "--manifest-path",
            str(current_manifest_path),
            "--batch-path",
            str(batch_path),
            "--state-path",
            str(submit_state_path),
            "--completion-window",
            completion_window,
        ]
        command_or_die(submit_command, cwd=DATASETS_ROOT, label=f"submit shard {shard_index}")

    sync_command = [
        sys.executable,
        str(Path(__file__).resolve().parent / "sync_groq_batch.py"),
        "--state-path",
        str(submit_state_path),
        "--output-root",
        str(attempt_dir),
        "--wait",
        "--poll-interval-seconds",
        str(poll_interval_seconds),
        "--timeout-seconds",
        str(timeout_seconds),
    ]
    command_or_die(sync_command, cwd=DATASETS_ROOT, label=f"sync shard {shard_index}")
    submit_state = read_json(submit_state_path)
    sync_summary_path = attempt_dir / f"groq-batch-{submit_state['batch_id']}" / "sync-summary.json"
    sync_summary = read_json(sync_summary_path)
    return str(Path(sync_summary["batchDir"]).resolve())


def main() -> int:
    args = parse_args()
    dataset_name = args.dataset
    run_dir = Path(args.run_root).resolve() / dataset_slug(dataset_name)
    state_path = run_dir / "state.json"
    existing_state = read_json(state_path) if state_path.exists() and not args.force else {}
    if state_path.exists() and not args.force:
        if existing_state.get("status") == "completed":
            print(str(state_path))
            return 0

    build_command = [
        sys.executable,
        str(Path(__file__).resolve().parent / "build_synthesis_batches.py"),
        "--dataset",
        dataset_name,
    ]
    if args.force:
        build_command.append("--force")
    command_or_die(build_command, cwd=DATASETS_ROOT, label="build_synthesis_batches")
    parent_manifest_path = latest_manifest_for_dataset(dataset_name)

    run_state: dict[str, Any] = {
        "dataset": dataset_name,
        "startedAt": existing_state.get("startedAt") or now_iso(),
        "status": "running",
        "parentManifestPath": str(parent_manifest_path),
        "attempts": list(existing_state.get("attempts") or []),
        "batchDirs": list(existing_state.get("batchDirs") or []),
        "finalAuditPath": existing_state.get("finalAuditPath"),
    }
    write_json(state_path, run_state)

    current_manifest_path = parent_manifest_path
    attempt_batch_dirs = existing_attempt_batch_dirs(run_state)
    provider_plan = parse_provider_plan(args)
    model_overrides = {
        "groq": model_override_for_provider("groq", args),
        "cerebras": model_override_for_provider("cerebras", args),
    }
    attempt_start = next_attempt_index(existing_state, force=args.force)

    for attempt_index in range(attempt_start, attempt_start + args.max_attempts):
        attempt_dir = run_dir / f"attempt-{attempt_index:02d}"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        shard_paths = manifest_shard_paths(current_manifest_path)
        if not shard_paths:
            raise SystemExit(f"No shard files found for manifest {current_manifest_path}")
        attempt_shard_batch_dirs: list[str] = []
        max_workers = min(max(args.max_concurrent_shards, 1), len(shard_paths))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    process_shard,
                    attempt_dir=attempt_dir,
                    current_manifest_path=current_manifest_path,
                    dataset_name=dataset_name,
                    shard_index=shard_index,
                    batch_path=batch_path,
                    transport=args.transport,
                    provider_plan=provider_plan,
                    model_overrides=model_overrides,
                    max_concurrent_requests=args.max_concurrent_requests,
                    completion_window=args.completion_window,
                    poll_interval_seconds=args.poll_interval_seconds,
                    timeout_seconds=args.timeout_seconds,
                ): shard_index
                for shard_index, batch_path in enumerate(shard_paths, start=1)
            }
            for future in as_completed(futures):
                attempt_shard_batch_dirs.append(future.result())
        attempt_shard_batch_dirs.sort()
        attempt_batch_dirs.extend(attempt_shard_batch_dirs)

        audit_command = [
            sys.executable,
            str(Path(__file__).resolve().parent / "audit_synthesis_attempt_set.py"),
            "--manifest-path",
            str(parent_manifest_path),
        ]
        for batch_dir_path in attempt_batch_dirs:
            audit_command.extend(["--batch-dir", batch_dir_path])
        audit_output_path = attempt_dir / "attempt-set-audit.json"
        audit_command.extend(["--output-path", str(audit_output_path)])
        command_or_die(audit_command, cwd=DATASETS_ROOT, label=f"audit attempt {attempt_index}")
        audit_report = read_json(audit_output_path)

        attempt_record = {
            "attempt": attempt_index,
            "manifestPath": str(current_manifest_path),
            "batchDirs": attempt_shard_batch_dirs,
            "auditPath": str(audit_output_path),
            "matchedOutputCount": audit_report["matchedOutputCount"],
            "missingCustomIdCount": audit_report["missingCustomIdCount"],
            "overallStatus": audit_report["overallStatus"],
        }
        upsert_attempt_record(run_state, attempt_record)
        write_json(state_path, run_state)
        if audit_report["overallStatus"] == "pass":
            run_state["status"] = "completed"
            run_state["completedAt"] = now_iso()
            run_state["batchDirs"] = unique_paths(attempt_batch_dirs)
            run_state["finalAuditPath"] = str(audit_output_path)
            write_json(state_path, run_state)
            print(str(state_path))
            return 0

        retry_root = run_dir / "retries" / f"attempt-{attempt_index:02d}"
        retry_command = [
            sys.executable,
            str(Path(__file__).resolve().parent / "retry_failed_synthesis_requests.py"),
            "--manifest-path",
            str(parent_manifest_path),
            "--output-root",
            str(retry_root),
        ]
        for batch_dir_path in attempt_batch_dirs:
            retry_command.extend(["--batch-dir", batch_dir_path])
        retry_result = command_or_die(retry_command, cwd=DATASETS_ROOT, label=f"prepare retry {attempt_index}")
        retry_manifest_candidate = Path(retry_result.stdout.strip().splitlines()[-1]).resolve()
        if not retry_manifest_candidate.exists():
            raise SystemExit(f"retry_failed_synthesis_requests produced no manifest for {dataset_name}")
        current_manifest_path = retry_manifest_candidate
        if read_json(current_manifest_path)["request_count"] == 0:
            run_state["status"] = "completed"
            run_state["completedAt"] = now_iso()
            run_state["batchDirs"] = unique_paths(attempt_batch_dirs)
            run_state["finalAuditPath"] = str(audit_output_path)
            write_json(state_path, run_state)
            print(str(state_path))
            return 0

    run_state["status"] = "failed"
    run_state["failedAt"] = now_iso()
    write_json(state_path, run_state)
    raise SystemExit(f"Dataset {dataset_name} did not complete within {args.max_attempts} attempts.")


if __name__ == "__main__":
    raise SystemExit(main())
