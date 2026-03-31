#!/usr/bin/env python3
"""
Audit retained sample synthesis coverage one dataset at a time.

This is stricter than the aggregate validator:
- every in-scope dataset must have a matched completed sample output
- every matched output must parse and validate
- dataset/transform/trigger metadata must match the retained sample seed
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import analyze_and_prepare_synthesis as plan
import validate_processed_datasets as validator
import materialize_corpus_layers as materialize
import pipeline_paths as paths

WORKSPACE_ROOT = paths.WORKSPACE_ROOT
NORMALIZATION_ROOT = paths.INTERMEDIATE_NORMALIZED_ROOT
OUTPUT_ROOT = paths.SAMPLE_AUDIT_ROOT
REPORT_VERSION = "2026-03-29-sample-synthesis-audit-v1"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def truncate_text(text: str, *, limit: int = 180) -> str:
    normalized = " ".join(str(text or "").split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 1] + "…"


def select_latest_outputs(batch_dirs: list[Path]) -> dict[str, dict[str, Any]]:
    selected: dict[str, tuple[int, dict[str, Any], str]] = {}
    for batch_dir in batch_dirs:
        status = validator.read_json(batch_dir / "batch-status.json")
        completed_at = int(status.get("completed_at") or 0)
        for row in validator.read_jsonl(batch_dir / "output.jsonl"):
            custom_id = str(row.get("custom_id") or "")
            if not custom_id:
                continue
            current = selected.get(custom_id)
            if current is None or completed_at >= current[0]:
                selected[custom_id] = (completed_at, row, str(batch_dir))
    return {
        custom_id: {"row": row, "completedAt": completed_at, "batchDir": batch_dir}
        for custom_id, (completed_at, row, batch_dir) in selected.items()
    }


def find_completed_batch_dirs(root: Path) -> list[Path]:
    completed: list[tuple[int, Path]] = []
    for batch_dir in root.glob("groq-batch-batch_*"):
        status_path = batch_dir / "batch-status.json"
        output_path = batch_dir / "output.jsonl"
        if not status_path.exists() or not output_path.exists():
            continue
        status = validator.read_json(status_path)
        if status.get("status") != "completed":
            continue
        completed.append((int(status.get("completed_at") or 0), batch_dir))
    completed.sort()
    return [path for _, path in completed]


def main() -> int:
    analysis = validator.read_json(validator.ANALYSIS_PATH)
    sample_seeds = validator.read_jsonl(validator.SAMPLE_SEEDS_PATH)
    sample_batch = validator.read_jsonl(validator.SAMPLE_BATCH_PATH)
    batch_dirs = find_completed_batch_dirs(validator.NORMALIZATION_ROOT)
    expected_seed_by_custom_id = validator.expected_seed_index(sample_seeds, sample_batch)
    selected_outputs = select_latest_outputs(batch_dirs)

    dataset_reports: dict[str, dict[str, Any]] = {}
    action_counts: Counter[str] = Counter()
    for custom_id, seed in sorted(expected_seed_by_custom_id.items()):
        dataset_name = seed["sourceDataset"]
        dataset_report = dataset_reports.setdefault(
            dataset_name,
            {
                "dataset": dataset_name,
                "expectedRequestCount": 0,
                "completedRequestCount": 0,
                "parseFailureCount": 0,
                "rawSchemaFailureCount": 0,
                "canonicalSchemaFailureCount": 0,
                "schemaFailureCount": 0,
                "datasetMismatchCount": 0,
                "transformMismatchCount": 0,
                "triggerMismatchCount": 0,
                "recommendedActionMatches": 0,
                "recommendedActionMismatches": 0,
                "chosenActions": Counter(),
                "examples": [],
                "status": "pass",
            },
        )
        dataset_report["expectedRequestCount"] += 1
        selected = selected_outputs.get(custom_id)
        if selected is None:
            dataset_report["status"] = "fail"
            continue

        row = selected["row"]
        request_payload = validator.request_payload_for_custom_id(custom_id, seed)
        parsed_output, failure = materialize.parse_and_upgrade_groq_output(row, request_payload, seed)
        if failure is not None:
            if failure["kind"] == "parse":
                dataset_report["parseFailureCount"] += 1
            elif failure["kind"] == "raw_schema":
                dataset_report["rawSchemaFailureCount"] += 1
            else:
                dataset_report["canonicalSchemaFailureCount"] += 1
            dataset_report["schemaFailureCount"] = (
                dataset_report["rawSchemaFailureCount"] + dataset_report["canonicalSchemaFailureCount"]
            )
            dataset_report["status"] = "fail"
            continue
        assert parsed_output is not None
        parsed = parsed_output["script"]

        dataset_report["completedRequestCount"] += 1
        chosen_action = parsed["expectedAssistant"]["chosenAction"]
        dataset_report["chosenActions"][chosen_action] += 1
        action_counts[chosen_action] += 1

        if parsed["sourceDataset"] != seed["sourceDataset"]:
            dataset_report["datasetMismatchCount"] += 1
            dataset_report["status"] = "fail"
        if parsed["transformFamily"] != seed["transformFamily"]:
            dataset_report["transformMismatchCount"] += 1
            dataset_report["status"] = "fail"
        if parsed["shouldTriggerScamDefense"] != seed["shouldTriggerScamDefense"]:
            dataset_report["triggerMismatchCount"] += 1
            dataset_report["status"] = "fail"
        if chosen_action == seed["recommendedAction"]:
            dataset_report["recommendedActionMatches"] += 1
        else:
            dataset_report["recommendedActionMismatches"] += 1

        dataset_report["examples"].append(
            {
                "customId": custom_id,
                "batchDir": selected["batchDir"],
                "chosenAction": chosen_action,
                "recommendedAction": seed["recommendedAction"],
                "responseText": truncate_text(parsed["expectedAssistant"]["responseText"]),
                "explanation": truncate_text(parsed["expectedAssistant"]["explanation"]),
            }
        )

    missing_datasets = sorted(
        set(
            item["name"]
            for item in analysis["datasets"]
            if item.get("analysisStatus") == "ok"
            and not (
                item.get("kind") == "local_retained_source"
                and not plan.is_in_scope_local_retained_source(str(item["name"]))
            )
        )
        - set(dataset_reports)
    )

    ordered_reports = []
    for dataset_name in sorted(dataset_reports):
        report = dataset_reports[dataset_name]
        report["chosenActions"] = dict(report["chosenActions"])
        report["schemaFailureCount"] = report["rawSchemaFailureCount"] + report["canonicalSchemaFailureCount"]
        ordered_reports.append(report)

    failing = [item["dataset"] for item in ordered_reports if item["status"] != "pass"]
    summary = {
        "generatedAt": now_iso(),
        "version": REPORT_VERSION,
        "analysisFingerprint": analysis["manifest"]["output_fingerprint"],
        "datasetCount": len(ordered_reports),
        "missingDatasetCount": len(missing_datasets),
        "missingDatasets": missing_datasets,
        "passingDatasetCount": len(ordered_reports) - len(failing),
        "failingDatasetCount": len(failing),
        "failingDatasets": failing,
        "batchDirs": [str(path) for path in batch_dirs],
        "actionCounts": dict(action_counts),
        "datasets": ordered_reports,
    }
    summary["overallStatus"] = "pass" if not failing and not missing_datasets else "fail"

    report_dir = OUTPUT_ROOT
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "report.json"
    md_path = report_dir / "report.md"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# Sample Synthesis Audit",
        "",
        f"- Generated at: `{summary['generatedAt']}`",
        f"- Overall status: `{summary['overallStatus']}`",
        f"- Passing datasets: `{summary['passingDatasetCount']}` / `{summary['datasetCount']}`",
        f"- Missing datasets: `{summary['missingDatasetCount']}`",
        "",
    ]
    for item in ordered_reports:
        lines.append(
            f"- `{item['dataset']}`: status `{item['status']}`, "
            f"completed `{item['completedRequestCount']}` / `{item['expectedRequestCount']}`, "
            f"parse/schema/dataset/transform/trigger failures "
            f"`{item['parseFailureCount']}`/`{item['schemaFailureCount']}`/`{item['datasetMismatchCount']}`/"
            f"`{item['transformMismatchCount']}`/`{item['triggerMismatchCount']}`"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote sample synthesis audit to {report_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
