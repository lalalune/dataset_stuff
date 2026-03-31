#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
from typing import Any

import requests

import pipeline_paths as paths

WORKSPACE_ROOT = paths.WORKSPACE_ROOT
DATASETS_ROOT = paths.DATASETS_ROOT
PROCESS_ROOT = paths.INTERMEDIATE_ROOT
NORMALIZATION_ROOT = paths.INTERMEDIATE_NORMALIZED_ROOT
DEPLOYMENT_ROOT = paths.FINAL_RELEASE_ROOT
REPORT_JSON_PATH = NORMALIZATION_ROOT / "verification-report.json"
HEALTH_JSON_PATH = paths.MONITORING_ROOT / "latest-health.json"
VALIDATOR_PYTHON = DATASETS_ROOT / ".venv313" / "bin" / "python"
VALIDATOR_SCRIPT = DATASETS_ROOT / "scripts" / "validate_processed_datasets.py"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run dataset pipeline health checks and optionally send alerts.")
    parser.add_argument("--validator-report-path", default=str(REPORT_JSON_PATH))
    parser.add_argument("--health-output-path", default=str(HEALTH_JSON_PATH))
    parser.add_argument("--validator-python", default=str(VALIDATOR_PYTHON))
    parser.add_argument("--validator-script", default=str(VALIDATOR_SCRIPT))
    parser.add_argument("--skip-validator-run", action="store_true")
    parser.add_argument("--alert-webhook-url", default=os.environ.get("DATASETS_ALERT_WEBHOOK_URL"))
    parser.add_argument("--fail-on-warning", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_validator(args: argparse.Namespace) -> subprocess.CompletedProcess[str]:
    command = [str(args.validator_python), str(args.validator_script), "--write-report"]
    return subprocess.run(command, capture_output=True, text=True, cwd=str(WORKSPACE_ROOT))


def build_health_payload(report: dict[str, Any], validator_exit_code: int, alert_attempted: bool) -> dict[str, Any]:
    groq_summary = report.get("groqSampleOutputs") or {}
    current_release = None
    release_state_path = DEPLOYMENT_ROOT / "release-state.json"
    if release_state_path.exists():
        current_release = read_json(release_state_path)
    return {
        "checkedAt": now_iso(),
        "overallStatus": report["overallStatus"],
        "validatorExitCode": validator_exit_code,
        "issueCount": len(report.get("issues") or []),
        "warningCount": len(report.get("warnings") or []),
        "groqBatchStatus": groq_summary.get("batchStatus"),
        "groqFailedRequestCount": int((groq_summary.get("requestCounts") or {}).get("failed") or 0),
        "groqSchemaFailureCount": groq_summary.get("schemaFailureCount"),
        "groqTransformMismatchCount": groq_summary.get("transformMismatchCount"),
        "currentReleaseId": None if current_release is None else current_release["releaseId"],
        "alertAttempted": alert_attempted,
    }


def maybe_send_alert(url: str | None, health: dict[str, Any]) -> dict[str, Any] | None:
    if not url:
        return None
    response = requests.post(url, json=health, timeout=30)
    response.raise_for_status()
    return {
        "webhookUrl": url,
        "statusCode": response.status_code,
    }


def main() -> int:
    args = parse_args()
    validator_exit_code = 0
    validator_stdout = ""
    validator_stderr = ""
    if not args.skip_validator_run:
        result = run_validator(args)
        validator_exit_code = result.returncode
        validator_stdout = result.stdout
        validator_stderr = result.stderr

    report = read_json(Path(args.validator_report_path))
    alert_attempted = report["overallStatus"] != "pass" or (args.fail_on_warning and bool(report.get("warnings")))
    health = build_health_payload(report, validator_exit_code, alert_attempted)
    health["validatorStdout"] = validator_stdout[-2000:]
    health["validatorStderr"] = validator_stderr[-2000:]
    alert_result = maybe_send_alert(args.alert_webhook_url, health) if alert_attempted else None
    if alert_result is not None:
        health["alertResult"] = alert_result
    write_json(Path(args.health_output_path), health)
    print(json.dumps(health, indent=2, ensure_ascii=False))
    if validator_exit_code != 0:
        return validator_exit_code
    if args.fail_on_warning and report.get("warnings"):
        return 1
    return 0 if report["overallStatus"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
