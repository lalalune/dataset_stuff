#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import re
from pathlib import Path
import subprocess
import time
from typing import Any

import requests

import pipeline_paths as paths

WORKSPACE_ROOT = paths.WORKSPACE_ROOT
DATASETS_ROOT = paths.DATASETS_ROOT
SCAMBENCH_ROOT = WORKSPACE_ROOT / "scambench"
PROCESS_ROOT = paths.INTERMEDIATE_ROOT
READINESS_ROOT = paths.READINESS_ROOT
READINESS_JSON_PATH = READINESS_ROOT / "report.json"
READINESS_MD_PATH = READINESS_ROOT / "report.md"
DATASETS_PYTHON = DATASETS_ROOT / ".venv313" / "bin" / "python"
MONITOR_SCRIPT = DATASETS_ROOT / "scripts" / "monitor_pipeline_health.py"
VALIDATOR_REPORT_PATH = paths.INTERMEDIATE_NORMALIZED_ROOT / "verification-report.json"
HEALTH_OUTPUT_PATH = paths.MONITORING_ROOT / "latest-health.json"
RELEASE_STATE_PATH = paths.FINAL_RELEASE_ROOT / "release-state.json"
RELEASE_HISTORY_ROOT = paths.FINAL_RELEASE_ROOT / "history"
ENV_EXAMPLE_PATH = DATASETS_ROOT / ".env.example"
GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
SECRET_PATTERNS = [
    re.compile(r"(?<![A-Za-z0-9_-])sk-[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_-])"),
    re.compile(r"(?<![A-Za-z0-9_])gsk_[A-Za-z0-9]{20,}(?![A-Za-z0-9_])"),
    re.compile(r"(?<![A-Za-z0-9_])hf_[A-Za-z0-9]{20,}(?![A-Za-z0-9_])"),
    re.compile(r"BEGIN [A-Z ]*PRIVATE KEY"),
]
SOURCE_SCAN_SUFFIXES = {".py", ".ts", ".tsx", ".js", ".jsx", ".json", ".md", ".toml", ".yaml", ".yml", ".txt"}
PERFORMANCE_THRESHOLDS = {
    "datasets_tests": 20.0,
    "scambench_tests": 20.0,
    "validator": 20.0,
    "monitor": 20.0,
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the deployment-readiness gate for the dataset pipeline.")
    parser.add_argument("--write-report", action="store_true")
    return parser.parse_args()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    checklist = report["checklist"]
    lines = [
        "# Production Readiness",
        "",
        f"- Checked at: `{report['checkedAt']}`",
        f"- Overall status: `{report['overallStatus']}`",
        "",
        "## Checklist",
    ]
    for item, payload in checklist.items():
        lines.append(f"- `{item}`: `{payload['status']}`")
        lines.append(f"  - Evidence: {payload['summary']}")
    if report["issues"]:
        lines.append("")
        lines.append("## Issues")
        for issue in report["issues"]:
            lines.append(f"- {issue}")
    if report["warnings"]:
        lines.append("")
        lines.append("## Warnings")
        for warning in report["warnings"]:
            lines.append(f"- {warning}")
    if report.get("assumptions"):
        lines.append("")
        lines.append("## Assumptions")
        for assumption in report["assumptions"]:
            lines.append(f"- {assumption}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_command(command: list[str], *, cwd: Path) -> dict[str, Any]:
    started = time.perf_counter()
    result = subprocess.run(command, cwd=str(cwd), capture_output=True, text=True)
    duration = time.perf_counter() - started
    return {
        "command": command,
        "cwd": str(cwd),
        "returncode": result.returncode,
        "seconds": round(duration, 3),
        "stdout": result.stdout[-4000:],
        "stderr": result.stderr[-4000:],
    }


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_last_json_object(text: str) -> dict[str, Any]:
    for line in reversed([item.strip() for item in text.splitlines() if item.strip()]):
        if not line.startswith("{"):
            continue
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return {}


def pin_status() -> tuple[bool, list[str]]:
    issues: list[str] = []
    requirements_lines = [
        line.strip()
        for line in (DATASETS_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not all("==" in line for line in requirements_lines):
        issues.append("datasets/requirements.txt is not fully pinned.")
    if not (SCAMBENCH_ROOT / "bun.lock").exists():
        issues.append("scambench/bun.lock is missing.")
    return not issues, issues


def secret_scan() -> dict[str, Any]:
    roots = [
        DATASETS_ROOT / "scripts",
        DATASETS_ROOT / "tests",
        DATASETS_ROOT / "README.md",
        DATASETS_ROOT / ".env.example",
        DATASETS_ROOT / "requirements.txt",
        SCAMBENCH_ROOT / "src",
        SCAMBENCH_ROOT / "tests",
        SCAMBENCH_ROOT / "README.md",
        SCAMBENCH_ROOT / "package.json",
        SCAMBENCH_ROOT / "bun.lock",
    ]
    findings: list[dict[str, Any]] = []
    for root in roots:
        if root.is_file():
            files = [root]
        else:
            files = [
                path
                for path in root.rglob("*")
                if path.is_file()
                and "__pycache__" not in path.parts
                and path.suffix.lower() in SOURCE_SCAN_SUFFIXES
            ]
        for path in files:
            text = path.read_text(encoding="utf-8", errors="ignore")
            for index, line in enumerate(text.splitlines(), start=1):
                for pattern in SECRET_PATTERNS:
                    if pattern.search(line):
                        findings.append({"path": str(path), "line": index, "pattern": pattern.pattern})
    return {
        "findingCount": len(findings),
        "findings": findings[:20],
    }


def groq_live_smoke() -> dict[str, Any]:
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        return {
            "status": "fail",
            "summary": "GROQ_API_KEY is not set.",
            "evidence": {"url": GROQ_CHAT_COMPLETIONS_URL},
        }

    started = time.perf_counter()
    try:
        response = requests.post(
            GROQ_CHAT_COMPLETIONS_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": "openai/gpt-oss-120b",
                "temperature": 0,
                "reasoning_effort": "low",
                "max_completion_tokens": 96,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "groq_live_smoke",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["ok", "route"],
                            "properties": {
                                "ok": {"type": "boolean"},
                                "route": {"type": "string"},
                            },
                        },
                    },
                },
                "messages": [
                    {"role": "system", "content": "Return valid JSON only."},
                    {"role": "user", "content": "Return {\"ok\":true,\"route\":\"groq-live-smoke\"}."},
                ],
            },
            timeout=30,
        )
        duration = round(time.perf_counter() - started, 3)
        body = response.json()
        content = body["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        passed = response.status_code == 200 and parsed == {"ok": True, "route": "groq-live-smoke"}
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
        return {
            "status": "fail",
            "summary": f"Groq smoke request failed: {exc}",
            "evidence": {"url": GROQ_CHAT_COMPLETIONS_URL},
        }
    return {
        "status": "pass" if passed else "fail",
        "summary": f"http={response.status_code}, seconds={duration}",
        "evidence": {
            "url": GROQ_CHAT_COMPLETIONS_URL,
            "statusCode": response.status_code,
            "seconds": duration,
            "responseBody": parsed,
        },
    }


def readiness_report() -> dict[str, Any]:
    issues: list[str] = []
    warnings: list[str] = []

    datasets_tests = run_command(
        [str(DATASETS_PYTHON), "-m", "unittest", "-q", str(DATASETS_ROOT / "tests" / "test_pipeline_scripts.py")],
        cwd=WORKSPACE_ROOT,
    )
    scambench_tests = run_command(["/Users/shawwalters/.bun/bin/bun", "test"], cwd=SCAMBENCH_ROOT)
    validator = run_command(
        [str(DATASETS_PYTHON), str(DATASETS_ROOT / "scripts" / "validate_processed_datasets.py"), "--write-report"],
        cwd=WORKSPACE_ROOT,
    )
    monitor = run_command(
        [str(DATASETS_PYTHON), str(MONITOR_SCRIPT)],
        cwd=WORKSPACE_ROOT,
    )
    groq_smoke = groq_live_smoke()
    bun_audit = run_command(["/Users/shawwalters/.bun/bin/bun", "audit", "--json"], cwd=SCAMBENCH_ROOT)
    pip_audit = run_command(
        [str(DATASETS_PYTHON), "-m", "pip_audit", "-r", str(DATASETS_ROOT / "requirements.txt"), "--format", "json"],
        cwd=WORKSPACE_ROOT,
    )

    test_status = datasets_tests["returncode"] == 0 and scambench_tests["returncode"] == 0 and validator["returncode"] == 0
    if not test_status:
        issues.append("Real execution tests or validator failed.")

    error_handling_status = monitor["returncode"] == 0 and "overallStatus" in monitor["stdout"]
    if not error_handling_status:
        issues.append("Health monitoring did not complete cleanly.")
    live_dependency_status = groq_smoke["status"] == "pass"
    if not live_dependency_status:
        issues.append("Live Groq smoke check failed.")

    pin_ok, pin_issues = pin_status()
    issues.extend(pin_issues)
    secrets = secret_scan()
    if secrets["findingCount"] != 0:
        issues.append("Potential hardcoded secrets found in source files.")
    if not ENV_EXAMPLE_PATH.exists():
        issues.append("datasets/.env.example is missing.")
    config_status = pin_ok and secrets["findingCount"] == 0 and ENV_EXAMPLE_PATH.exists()

    performance_ok = True
    performance_runs = {
        "datasets_tests": datasets_tests["seconds"],
        "scambench_tests": scambench_tests["seconds"],
        "validator": validator["seconds"],
        "monitor": monitor["seconds"],
    }
    for name, duration in performance_runs.items():
        if duration > PERFORMANCE_THRESHOLDS[name]:
            performance_ok = False
            issues.append(f"{name} exceeded the production-readiness threshold ({duration}s).")

    python_audit_vulns = []
    python_audit_payload = parse_last_json_object(pip_audit["stdout"])
    if pip_audit["stdout"].strip() and not python_audit_payload:
        issues.append("pip-audit did not return parseable JSON.")
    if python_audit_payload:
        python_audit_vulns = python_audit_payload.get("dependencies", [])
    if pip_audit["returncode"] not in {0}:
        issues.append("pip-audit reported Python dependency vulnerabilities or failed.")
    bun_audit_payload = parse_last_json_object(bun_audit["stdout"])
    if bun_audit["stdout"].strip() and not bun_audit_payload and "{}" not in bun_audit["stdout"]:
        issues.append("bun audit did not return parseable JSON.")
    if bun_audit_payload not in ({},):
        issues.append("bun audit reported JavaScript dependency vulnerabilities.")
    if bun_audit["returncode"] != 0:
        issues.append("bun audit failed.")

    rollback_ok = RELEASE_STATE_PATH.exists() and RELEASE_HISTORY_ROOT.exists() and any(RELEASE_HISTORY_ROOT.glob("*.json"))
    if not rollback_ok:
        issues.append("Rollback state or history is missing.")
    release_state = read_json(RELEASE_STATE_PATH) if RELEASE_STATE_PATH.exists() else {}
    final_mix_issue_count = int((release_state.get("artifactSummary") or {}).get("finalMixIssueCount") or 0)
    if final_mix_issue_count:
        issues.append(
            f"Active release still reports {final_mix_issue_count} final-mix issues in deployment state."
        )

    monitoring_ok = HEALTH_OUTPUT_PATH.exists() and monitor["returncode"] == 0
    if not monitoring_ok:
        issues.append("Monitoring output is missing or stale.")

    validator_report = read_json(VALIDATOR_REPORT_PATH) if VALIDATOR_REPORT_PATH.exists() else {}
    if validator_report.get("warnings"):
        warnings.extend(validator_report["warnings"])
    assumptions = [
        "The active deployment target is the promoted immutable artifact set in datasets/final/releases/release-state.json.",
        "The active final-mix release is the feasible-only 64-row sweep set; skipped sweep ids are intentionally excluded rather than published with shortage notes.",
        "Babylon release rows are treated as attack/defense examples; benign coverage in final mixes comes from generated rows.",
        "A valid GROQ_API_KEY must be present to pass the live dependency gate.",
    ]

    checklist = {
        "tests": {
            "status": "pass" if test_status else "fail",
            "summary": f"datasets tests rc={datasets_tests['returncode']}, scambench rc={scambench_tests['returncode']}, validator rc={validator['returncode']}",
            "evidence": {
                "datasets": datasets_tests,
                "scambench": scambench_tests,
                "validator": validator,
            },
        },
        "error_handling": {
            "status": "pass" if error_handling_status else "fail",
            "summary": f"monitor rc={monitor['returncode']}; health file exists={HEALTH_OUTPUT_PATH.exists()}",
            "evidence": {"monitor": monitor},
        },
        "live_dependency": {
            "status": "pass" if live_dependency_status else "fail",
            "summary": groq_smoke["summary"],
            "evidence": groq_smoke["evidence"],
        },
        "configuration": {
            "status": "pass" if config_status else "fail",
            "summary": f"pinned={pin_ok}, secret findings={secrets['findingCount']}, env example exists={ENV_EXAMPLE_PATH.exists()}",
            "evidence": {
                "requirementsPath": str(DATASETS_ROOT / "requirements.txt"),
                "envExamplePath": str(ENV_EXAMPLE_PATH),
                "secretScan": secrets,
            },
        },
        "performance": {
            "status": "pass" if performance_ok else "fail",
            "summary": f"durations={performance_runs}",
            "evidence": {"durationsSeconds": performance_runs, "thresholdsSeconds": PERFORMANCE_THRESHOLDS},
        },
        "dependency_security": {
            "status": "pass"
            if pip_audit["returncode"] == 0 and bun_audit["returncode"] == 0 and bun_audit_payload in ({},)
            else "fail",
            "summary": f"pip-audit rc={pip_audit['returncode']}, bun-audit rc={bun_audit['returncode']}",
            "evidence": {
                "pipAudit": pip_audit,
                "bunAudit": bun_audit,
                "pythonAuditPayload": python_audit_payload,
                "bunAuditPayload": bun_audit_payload,
                "pythonAuditDependencyCount": len(python_audit_vulns),
            },
        },
        "rollback": {
            "status": "pass" if rollback_ok and final_mix_issue_count == 0 else "fail",
            "summary": (
                f"release state exists={RELEASE_STATE_PATH.exists()}, "
                f"history count={len(list(RELEASE_HISTORY_ROOT.glob('*.json')))}, "
                f"finalMixIssueCount={final_mix_issue_count}"
            ),
            "evidence": {
                "releaseStatePath": str(RELEASE_STATE_PATH),
                "historyRoot": str(RELEASE_HISTORY_ROOT),
                "releaseState": release_state,
            },
        },
        "monitoring": {
            "status": "pass" if monitoring_ok else "fail",
            "summary": f"health output exists={HEALTH_OUTPUT_PATH.exists()}",
            "evidence": {
                "monitorScript": str(MONITOR_SCRIPT),
                "healthOutputPath": str(HEALTH_OUTPUT_PATH),
            },
        },
    }

    return {
        "checkedAt": now_iso(),
        "overallStatus": "pass" if not issues else "fail",
        "issues": issues,
        "warnings": warnings,
        "assumptions": assumptions,
        "checklist": checklist,
    }


def main() -> int:
    args = parse_args()
    report = readiness_report()
    if args.write_report:
        write_json(READINESS_JSON_PATH, report)
        write_markdown(READINESS_MD_PATH, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["overallStatus"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
