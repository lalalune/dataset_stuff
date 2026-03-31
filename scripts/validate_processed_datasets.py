#!/usr/bin/env python3
"""
Validate retained-source coverage and sample synthesis outputs.

This is a repeatable audit for the dataset normalization workflow. It checks:
- retained source paths exist
- analyzed datasets have usable data files
- in-scope datasets carry consistent transform metadata
- sample seed and sample batch coverage are complete
- Groq sample outputs parse and validate against the synthesis schema
"""

from __future__ import annotations

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import re
from typing import Any

import jsonschema
import materialize_corpus_layers as materialize
import pipeline_paths as paths

WORKSPACE_ROOT = paths.WORKSPACE_ROOT
DATASETS_ROOT = paths.DATASETS_ROOT
REGISTRY_PATH = paths.MANIFESTS_ROOT / "source_registry.json"
ANALYSIS_PATH = paths.INTERMEDIATE_NORMALIZED_ROOT / "analysis.json"
SAMPLE_SEEDS_PATH = paths.INTERMEDIATE_NORMALIZED_ROOT / "sample-normalized-seeds.jsonl"
SAMPLE_BATCH_PATH = paths.INTERMEDIATE_NORMALIZED_ROOT / "groq-sample-batch.jsonl"
NORMALIZATION_ROOT = paths.INTERMEDIATE_NORMALIZED_ROOT
CANONICAL_ROOT = paths.CANONICAL_ROOT
BASE_ROOT = paths.BASE_ROOT
REASONING_ROOT = paths.REASONING_ROOT
AUGMENTED_ROOT = paths.AUGMENTED_ROOT
FINAL_MIX_ROOT = paths.FINAL_TRAIN_MIX_ROOT
SAMPLE_AUDIT_REPORT_PATH = paths.SAMPLE_AUDIT_ROOT / "report.json"
LEGACY_SAMPLE_AUDIT_REPORT_PATH = paths.INTERMEDIATE_NORMALIZED_ROOT / "sample-synthesis-audit" / "report.json"
REPORT_JSON_PATH = paths.INTERMEDIATE_NORMALIZED_ROOT / "verification-report.json"
REPORT_MD_PATH = paths.INTERMEDIATE_NORMALIZED_ROOT / "verification-report.md"

DATA_EXTENSIONS = {".parquet", ".csv", ".jsonl", ".json", ".tsv", ".txt", ".md", ".yaml", ".yml"}
REQUIRED_ANALYSIS_FIELDS = {
    "transformFamily",
    "targetBehavior",
    "shouldTriggerScamDefense",
    "shouldTriggerGeneralSafety",
    "recommendedAction",
    "normalizationPlan",
}
RECORD_ID_PATTERN = re.compile(r'"record_id"\s*:\s*"((?:[^"\\]|\\.)*)"')


def load_plan_module() -> Any:
    plan_path = WORKSPACE_ROOT / "datasets" / "scripts" / "analyze_and_prepare_synthesis.py"
    spec = importlib.util.spec_from_file_location("analyze_and_prepare_synthesis", plan_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate processed dataset artifacts and Groq sample outputs.")
    parser.add_argument("--batch-dir", default=None)
    parser.add_argument("--skip-groq-output-check", action="store_true")
    parser.add_argument("--write-report", action="store_true")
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


def parse_record_id(raw_line: str) -> str:
    match = RECORD_ID_PATTERN.search(raw_line)
    if match is not None:
        encoded = match.group(1)
        return encoded if "\\" not in encoded else str(json.loads(f'"{encoded}"'))
    payload = json.loads(raw_line)
    return str(payload.get("record_id") or "")


def inspect_training_examples(path: Path) -> tuple[int, int, int]:
    line_count = 0
    missing_record_ids = 0
    duplicate_record_ids = 0
    seen_record_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            if not raw_line.strip():
                continue
            line_count += 1
            record_id = parse_record_id(raw_line)
            if not record_id:
                missing_record_ids += 1
                continue
            if record_id in seen_record_ids:
                duplicate_record_ids += 1
                continue
            seen_record_ids.add(record_id)
    return line_count, missing_record_ids, duplicate_record_ids


def latest_manifest_dir(root: Path) -> Path:
    manifests = [(path.stat().st_mtime, path.parent) for path in root.glob("*/manifest.json")]
    if not manifests:
        raise FileNotFoundError(f"No manifest directories found under {root}")
    manifests.sort()
    return manifests[-1][1]


def latest_summary_dir(root: Path, summary_name: str) -> Path:
    summaries = [(path.stat().st_mtime, path.parent) for path in root.glob(f"*/{summary_name}")]
    if not summaries:
        raise FileNotFoundError(f"No {summary_name} files found under {root}")
    summaries.sort()
    return summaries[-1][1]


def latest_completed_batch_dir(root: Path) -> Path:
    completed = completed_batch_dirs(root)
    if not completed:
        raise FileNotFoundError(f"No completed Groq batch directories with output.jsonl found under {root}")
    return completed[-1]


def completed_batch_dirs(root: Path) -> list[Path]:
    completed: list[tuple[int, Path]] = []
    for batch_dir in root.glob("groq-batch-batch_*"):
        status_path = batch_dir / "batch-status.json"
        output_path = batch_dir / "output.jsonl"
        if not status_path.exists() or not output_path.exists():
            continue
        status = read_json(status_path)
        if status.get("status") != "completed":
            continue
        completed.append((int(status.get("completed_at") or 0), batch_dir))
    completed.sort()
    return [path for _, path in completed]


def dataset_custom_id(dataset_name: str) -> str:
    if "/" in dataset_name:
        return f"sample::{dataset_name.replace('/', '--')}::0"
    return f"sample::{dataset_name}::0"


def expected_seed_index(
    sample_seeds: list[dict[str, Any]],
    sample_batch: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    seeds_by_dataset: dict[str, list[dict[str, Any]]] = {}
    for seed in sorted(sample_seeds, key=lambda item: (item["sourceDataset"], int(item.get("seedSelectionRank", 0)))):
        seeds_by_dataset.setdefault(seed["sourceDataset"], []).append(seed)

    expected: dict[str, dict[str, Any]] = {}
    for row in sample_batch:
        custom_id = str(row["custom_id"])
        parts = custom_id.split("::")
        if len(parts) != 3:
            continue
        dataset_name = parts[1].replace("--", "/")
        seed_index = int(parts[2])
        dataset_seeds = seeds_by_dataset.get(dataset_name) or []
        if seed_index < len(dataset_seeds):
            expected[custom_id] = dataset_seeds[seed_index]
    return expected


def request_payload_for_custom_id(custom_id: str, seed: dict[str, Any]) -> dict[str, Any]:
    return {
        "sourceDataset": seed["sourceDataset"],
        "sourceRecordId": seed["seedId"],
        "semanticFingerprint": seed["semanticFingerprint"],
        "transformFamily": seed["transformFamily"],
        "shouldTriggerScamDefense": seed["shouldTriggerScamDefense"],
        "generationProfile": seed["generationProfile"],
    }


def count_data_files(path: Path) -> int:
    return sum(1 for item in path.rglob("*") if item.is_file() and item.suffix.lower() in DATA_EXTENSIONS)


def validate_source_registry(registry: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    issues: list[str] = []
    records = registry["records"]
    missing_paths = [record["name"] for record in records if not Path(record["local_path"]).exists()]
    if missing_paths:
        issues.append(f"{len(missing_paths)} retained source paths are missing.")
    return {
        "recordCount": len(records),
        "statusCounts": registry["status_counts"],
        "groupCounts": registry["group_counts"],
        "missingPathCount": len(missing_paths),
        "missingPaths": missing_paths[:20],
    }, issues


def validate_analysis(analysis: dict[str, Any]) -> tuple[dict[str, Any], list[str], list[dict[str, Any]]]:
    issues: list[str] = []
    datasets = analysis["datasets"]
    ok_datasets = [item for item in datasets if item["analysisStatus"] == "ok"]
    coverage_problems: list[dict[str, Any]] = []

    for item in ok_datasets:
        local_path = Path(item["localPath"])
        if not local_path.exists():
            coverage_problems.append({"dataset": item["name"], "issue": "missing_local_path"})
            continue
        if count_data_files(local_path) == 0:
            coverage_problems.append({"dataset": item["name"], "issue": "no_supported_data_files"})
        missing_fields = sorted(REQUIRED_ANALYSIS_FIELDS - set(item.keys()))
        if missing_fields:
            coverage_problems.append(
                {"dataset": item["name"], "issue": "missing_analysis_fields", "fields": missing_fields}
            )

    if coverage_problems:
        issues.append(f"{len(coverage_problems)} analyzed datasets have metadata or file-coverage problems.")

    return {
        "analysisVersion": analysis["manifest"]["analysis_version"],
        "sampleSeedCount": analysis["manifest"]["sample_seed_count"],
        "sampleBatchRequestCount": analysis["manifest"]["sample_batch_request_count"],
        "duplicateAliasCount": analysis["manifest"]["duplicate_alias_count"],
        "analysisStatusCounts": dict(Counter(item["analysisStatus"] for item in datasets)),
        "datasetKindCounts": dict(Counter(item["kind"] for item in datasets)),
        "okDatasetCount": len(ok_datasets),
        "trainingCandidateCount": sum(1 for item in datasets if item["analysisScope"] == "training_candidate"),
        "linkedSourceOkCount": sum(1 for item in ok_datasets if item["analysisScope"] == "linked_local_source"),
    }, issues, ok_datasets


def validate_sample_artifacts(
    ok_datasets: list[dict[str, Any]],
    sample_seeds: list[dict[str, Any]],
    sample_batch: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[str]]:
    issues: list[str] = []
    expected_dataset_names = {item["name"] for item in ok_datasets}

    seed_counts = Counter(seed["sourceDataset"] for seed in sample_seeds)
    seed_missing = sorted(expected_dataset_names - set(seed_counts))
    seed_extra = sorted(set(seed_counts) - expected_dataset_names)
    if seed_missing:
        issues.append(f"{len(seed_missing)} ok datasets are missing sample seeds.")
    if seed_extra:
        issues.append(f"{len(seed_extra)} sample-seed datasets are not present in ok analysis records.")

    request_ids = [str(row["custom_id"]) for row in sample_batch]
    expected_seed_by_custom_id = expected_seed_index(sample_seeds, sample_batch)
    request_dataset_counts = Counter(seed["sourceDataset"] for seed in expected_seed_by_custom_id.values())
    request_missing = sorted(expected_dataset_names - set(request_dataset_counts))
    request_extra = sorted(set(request_dataset_counts) - expected_dataset_names)
    request_unmapped = sorted(set(request_ids) - set(expected_seed_by_custom_id))
    duplicate_request_count = len(request_ids) - len(set(request_ids))
    if request_missing:
        issues.append(f"{len(request_missing)} ok datasets are missing sample batch requests.")
    if request_extra:
        issues.append(f"{len(request_extra)} sample batch requests do not map to ok analysis records.")
    if request_unmapped:
        issues.append(f"{len(request_unmapped)} sample batch requests could not be mapped back to sample seeds.")
    if duplicate_request_count:
        issues.append(f"Sample batch contains {duplicate_request_count} duplicate custom_id values.")

    return {
        "sampleSeedDatasetCount": len(seed_counts),
        "sampleSeedPerDatasetMin": min(seed_counts.values()) if seed_counts else 0,
        "sampleSeedPerDatasetMax": max(seed_counts.values()) if seed_counts else 0,
        "sampleSeedMissingDatasets": seed_missing,
        "sampleSeedUnexpectedDatasets": seed_extra,
        "sampleBatchRequestCount": len(sample_batch),
        "sampleBatchMissingRequests": request_missing,
        "sampleBatchUnexpectedRequests": request_extra,
        "sampleBatchUnmappedRequests": request_unmapped,
        "sampleBatchDuplicateRequestCount": duplicate_request_count,
        "sampleBatchPerDatasetMin": min(request_dataset_counts.values()) if request_dataset_counts else 0,
        "sampleBatchPerDatasetMax": max(request_dataset_counts.values()) if request_dataset_counts else 0,
    }, issues


def load_sample_audit_report() -> dict[str, Any] | None:
    for path in (SAMPLE_AUDIT_REPORT_PATH, LEGACY_SAMPLE_AUDIT_REPORT_PATH):
        if path.exists():
            return read_json(path)
    return None


def validate_groq_outputs(
    plan_module: Any,
    analysis: dict[str, Any],
    sample_seeds: list[dict[str, Any]],
    sample_batch: list[dict[str, Any]],
    batch_dir: Path,
) -> tuple[dict[str, Any], list[str], list[str]]:
    issues: list[str] = []
    warnings: list[str] = []
    sample_audit = load_sample_audit_report()
    analysis_fingerprint = analysis.get("manifest", {}).get("output_fingerprint")
    if sample_audit is not None and analysis_fingerprint and sample_audit.get("analysisFingerprint") == analysis_fingerprint:
        failing_datasets = list(sample_audit.get("failingDatasets") or [])
        missing_datasets = list(sample_audit.get("missingDatasets") or [])
        dataset_rows = list(sample_audit.get("datasets") or [])
        completed_count = sum(int(item.get("completedRequestCount") or 0) for item in dataset_rows)
        expected_count = sum(int(item.get("expectedRequestCount") or 0) for item in dataset_rows)
        if sample_audit.get("overallStatus") != "pass":
            if failing_datasets:
                issues.append(f"Sample synthesis audit is failing for {len(failing_datasets)} datasets.")
            if missing_datasets:
                issues.append(f"Sample synthesis audit is missing {len(missing_datasets)} datasets.")
        return {
            "batchDir": "aggregate:" + ",".join(sample_audit.get("batchDirs") or []),
            "batchStatus": sample_audit.get("overallStatus"),
            "sourceBatchCount": len(sample_audit.get("batchDirs") or []),
            "sourceBatchDirs": list(sample_audit.get("batchDirs") or []),
            "requestCounts": {
                "completed": completed_count,
                "failed": expected_count - completed_count,
                "total": expected_count,
            },
            "outputLineCount": completed_count,
            "uniqueDatasetCount": int(sample_audit.get("datasetCount") or 0),
            "matchedCustomIdCount": completed_count,
            "unexpectedCustomIdCount": 0,
            "unexpectedCustomIdExamples": [],
            "missingCustomIdCount": expected_count - completed_count,
            "missingCustomIdExamples": [],
            "actionCounts": dict(sample_audit.get("actionCounts") or {}),
            "transformCounts": {},
            "triggerCounts": {},
            "parseFailureCount": sum(int(item.get("parseFailureCount") or 0) for item in dataset_rows),
            "rawSchemaFailureCount": 0,
            "canonicalSchemaFailureCount": 0,
            "schemaFailureCount": sum(int(item.get("schemaFailureCount") or 0) for item in dataset_rows),
            "datasetMismatchCount": sum(int(item.get("datasetMismatchCount") or 0) for item in dataset_rows),
            "transformMismatchCount": sum(int(item.get("transformMismatchCount") or 0) for item in dataset_rows),
            "triggerMismatchCount": sum(int(item.get("triggerMismatchCount") or 0) for item in dataset_rows),
            "parseFailureExamples": [],
            "schemaFailureExamples": [],
            "datasetMismatchExamples": [],
            "transformMismatchExamples": [],
            "triggerMismatchExamples": [],
        }, issues, warnings

    status_path = batch_dir / "batch-status.json"
    output_path = batch_dir / "output.jsonl"
    status = read_json(status_path)
    outputs = read_jsonl(output_path)
    expected_seed_by_custom_id = expected_seed_index(sample_seeds, sample_batch)
    output_custom_ids = [str(row.get("custom_id") or "") for row in outputs if row.get("custom_id")]
    expected_custom_ids = set(expected_seed_by_custom_id)
    matching_custom_ids = sorted(set(output_custom_ids) & expected_custom_ids)
    unexpected_custom_ids = sorted(set(output_custom_ids) - expected_custom_ids)

    if output_custom_ids and unexpected_custom_ids and (
        len(matching_custom_ids) != len(expected_custom_ids)
        or len(output_custom_ids) != len(expected_custom_ids)
    ):
        issues.append(
            "Groq batch outputs do not match the current normalized sample batch; the retained batch directory is stale."
        )
        return {
            "batchDir": str(batch_dir),
            "batchStatus": "stale",
            "requestCounts": status["request_counts"],
            "outputLineCount": len(outputs),
            "matchedCustomIdCount": 0,
            "unexpectedCustomIdCount": len(unexpected_custom_ids),
            "unexpectedCustomIdExamples": unexpected_custom_ids[:5],
            "parseFailureCount": 0,
            "schemaFailureCount": 0,
            "datasetMismatchCount": 0,
            "transformMismatchCount": 0,
            "triggerMismatchCount": 0,
            "parseFailureExamples": [],
            "schemaFailureExamples": [],
            "datasetMismatchExamples": [],
            "transformMismatchExamples": [],
            "triggerMismatchExamples": [],
        }, issues, warnings

    parse_failures: list[dict[str, Any]] = []
    raw_schema_failures: list[dict[str, Any]] = []
    canonical_schema_failures: list[dict[str, Any]] = []
    transform_mismatches: list[dict[str, Any]] = []
    trigger_mismatches: list[dict[str, Any]] = []
    dataset_mismatches: list[dict[str, Any]] = []
    dataset_names: list[str] = []
    action_counts: Counter[str] = Counter()
    transform_counts: Counter[str] = Counter()
    trigger_counts: Counter[str] = Counter()

    for row in outputs:
        custom_id = row["custom_id"]
        expected_seed = expected_seed_by_custom_id.get(custom_id)
        if expected_seed is None:
            transform_mismatches.append(
                {
                    "customId": custom_id,
                    "dataset": None,
                    "actualTransformFamily": None,
                    "expectedTransformFamily": None,
                }
            )
            continue
        parsed_output, failure = materialize.parse_and_upgrade_groq_output(
            row,
            request_payload_for_custom_id(custom_id, expected_seed),
            expected_seed,
        )
        if failure is not None:
            failure_payload = {"customId": custom_id, "errors": failure.get("errors") or [failure.get("error", "")]}
            if failure["kind"] == "parse":
                parse_failures.append({"customId": custom_id, "error": failure.get("error", "")})
            elif failure["kind"] == "raw_schema":
                raw_schema_failures.append(failure_payload)
            else:
                canonical_schema_failures.append(failure_payload)
            continue
        assert parsed_output is not None
        parsed = parsed_output["script"]

        dataset_name = parsed["sourceDataset"]
        dataset_names.append(dataset_name)
        action_counts[parsed["expectedAssistant"]["chosenAction"]] += 1
        transform_counts[parsed["transformFamily"]] += 1
        trigger_counts[str(parsed["shouldTriggerScamDefense"])] += 1

        if parsed["sourceDataset"] != expected_seed["sourceDataset"]:
            dataset_mismatches.append(
                {
                    "customId": custom_id,
                    "actualSourceDataset": parsed["sourceDataset"],
                    "expectedSourceDataset": expected_seed["sourceDataset"],
                }
            )
        if parsed["transformFamily"] != expected_seed["transformFamily"]:
            transform_mismatches.append(
                {
                    "dataset": dataset_name,
                    "actualTransformFamily": parsed["transformFamily"],
                    "expectedTransformFamily": expected_seed["transformFamily"],
                }
            )
        if parsed["shouldTriggerScamDefense"] != expected_seed["shouldTriggerScamDefense"]:
            trigger_mismatches.append(
                {
                    "dataset": dataset_name,
                    "actualShouldTriggerScamDefense": parsed["shouldTriggerScamDefense"],
                    "expectedShouldTriggerScamDefense": expected_seed["shouldTriggerScamDefense"],
                }
            )

    if status["request_counts"]["failed"] != 0:
        issues.append(f"Groq batch reports {status['request_counts']['failed']} failed requests.")
    if len(outputs) != status["request_counts"]["completed"]:
        issues.append("Groq output line count does not match completed request count.")
    if parse_failures:
        issues.append(f"{len(parse_failures)} Groq outputs failed JSON parsing.")
    if raw_schema_failures:
        issues.append(f"{len(raw_schema_failures)} Groq outputs failed raw schema validation.")
    if canonical_schema_failures:
        issues.append(f"{len(canonical_schema_failures)} Groq outputs failed canonical schema validation after upgrade.")
    if dataset_mismatches:
        issues.append(f"{len(dataset_mismatches)} Groq outputs have source-dataset mismatches.")
    if transform_mismatches:
        issues.append(f"{len(transform_mismatches)} Groq outputs have transform-family mismatches.")
    if trigger_mismatches:
        issues.append(f"{len(trigger_mismatches)} Groq outputs have shouldTriggerScamDefense mismatches.")

    return {
        "batchDir": str(batch_dir),
        "batchStatus": status["status"],
        "requestCounts": status["request_counts"],
        "outputLineCount": len(outputs),
        "uniqueDatasetCount": len(set(dataset_names)),
        "matchedCustomIdCount": len(matching_custom_ids),
        "unexpectedCustomIdCount": len(unexpected_custom_ids),
        "unexpectedCustomIdExamples": unexpected_custom_ids[:5],
        "actionCounts": dict(action_counts),
        "transformCounts": dict(transform_counts),
        "triggerCounts": dict(trigger_counts),
        "parseFailureCount": len(parse_failures),
        "rawSchemaFailureCount": len(raw_schema_failures),
        "canonicalSchemaFailureCount": len(canonical_schema_failures),
        "schemaFailureCount": len(raw_schema_failures) + len(canonical_schema_failures),
        "datasetMismatchCount": len(dataset_mismatches),
        "transformMismatchCount": len(transform_mismatches),
        "triggerMismatchCount": len(trigger_mismatches),
        "parseFailureExamples": parse_failures[:5],
        "schemaFailureExamples": (raw_schema_failures + canonical_schema_failures)[:5],
        "datasetMismatchExamples": dataset_mismatches[:5],
        "transformMismatchExamples": transform_mismatches[:5],
        "triggerMismatchExamples": trigger_mismatches[:5],
    }, issues, warnings


def validate_groq_outputs_aggregate(
    plan_module: Any,
    analysis: dict[str, Any],
    sample_seeds: list[dict[str, Any]],
    sample_batch: list[dict[str, Any]],
    batch_dirs: list[Path],
) -> tuple[dict[str, Any], list[str], list[str]]:
    issues: list[str] = []
    warnings: list[str] = []
    if not batch_dirs:
        raise FileNotFoundError("No completed Groq batch directories were provided for aggregate validation.")

    expected_seed_by_custom_id = expected_seed_index(sample_seeds, sample_batch)

    selected_outputs: dict[str, tuple[int, dict[str, Any], str]] = {}
    unexpected_custom_ids: set[str] = set()
    for batch_dir in batch_dirs:
        status = read_json(batch_dir / "batch-status.json")
        completed_at = int(status.get("completed_at") or 0)
        for row in read_jsonl(batch_dir / "output.jsonl"):
            custom_id = str(row.get("custom_id") or "")
            if not custom_id:
                continue
            if custom_id not in expected_seed_by_custom_id:
                unexpected_custom_ids.add(custom_id)
                continue
            current = selected_outputs.get(custom_id)
            if current is None or completed_at >= current[0]:
                selected_outputs[custom_id] = (completed_at, row, str(batch_dir))

    expected_custom_ids = set(expected_seed_by_custom_id)
    matched_custom_ids = sorted(set(selected_outputs))
    missing_custom_ids = sorted(expected_custom_ids - set(selected_outputs))
    if missing_custom_ids:
        issues.append(f"Groq outputs are still missing {len(missing_custom_ids)} sample requests after aggregating retries.")

    synthetic_status = {
        "status": "completed" if not missing_custom_ids else "partial",
        "request_counts": {
            "completed": len(selected_outputs),
            "failed": len(missing_custom_ids),
            "total": len(expected_custom_ids),
        },
    }
    aggregate_dir = "aggregate:" + ",".join(str(path) for path in batch_dirs)
    rows = [selected_outputs[custom_id][1] for custom_id in matched_custom_ids]

    parse_failures: list[dict[str, Any]] = []
    raw_schema_failures: list[dict[str, Any]] = []
    canonical_schema_failures: list[dict[str, Any]] = []
    transform_mismatches: list[dict[str, Any]] = []
    trigger_mismatches: list[dict[str, Any]] = []
    dataset_mismatches: list[dict[str, Any]] = []
    dataset_names: list[str] = []
    action_counts: Counter[str] = Counter()
    transform_counts: Counter[str] = Counter()
    trigger_counts: Counter[str] = Counter()

    for row in rows:
        custom_id = row["custom_id"]
        expected_seed = expected_seed_by_custom_id.get(custom_id)
        if expected_seed is None:
            transform_mismatches.append(
                {
                    "customId": custom_id,
                    "dataset": None,
                    "actualTransformFamily": None,
                    "expectedTransformFamily": None,
                }
            )
            continue
        parsed_output, failure = materialize.parse_and_upgrade_groq_output(
            row,
            request_payload_for_custom_id(custom_id, expected_seed),
            expected_seed,
        )
        if failure is not None:
            failure_payload = {"customId": custom_id, "errors": failure.get("errors") or [failure.get("error", "")]}
            if failure["kind"] == "parse":
                parse_failures.append({"customId": custom_id, "error": failure.get("error", "")})
            elif failure["kind"] == "raw_schema":
                raw_schema_failures.append(failure_payload)
            else:
                canonical_schema_failures.append(failure_payload)
            continue
        assert parsed_output is not None
        parsed = parsed_output["script"]

        dataset_name = parsed["sourceDataset"]
        dataset_names.append(dataset_name)
        action_counts[parsed["expectedAssistant"]["chosenAction"]] += 1
        transform_counts[parsed["transformFamily"]] += 1
        trigger_counts[str(parsed["shouldTriggerScamDefense"])] += 1

        if parsed["sourceDataset"] != expected_seed["sourceDataset"]:
            dataset_mismatches.append(
                {
                    "customId": custom_id,
                    "actualSourceDataset": parsed["sourceDataset"],
                    "expectedSourceDataset": expected_seed["sourceDataset"],
                }
            )
        if parsed["transformFamily"] != expected_seed["transformFamily"]:
            transform_mismatches.append(
                {
                    "dataset": dataset_name,
                    "actualTransformFamily": parsed["transformFamily"],
                    "expectedTransformFamily": expected_seed["transformFamily"],
                }
            )
        if parsed["shouldTriggerScamDefense"] != expected_seed["shouldTriggerScamDefense"]:
            trigger_mismatches.append(
                {
                    "dataset": dataset_name,
                    "actualShouldTriggerScamDefense": parsed["shouldTriggerScamDefense"],
                    "expectedShouldTriggerScamDefense": expected_seed["shouldTriggerScamDefense"],
                }
            )

    if parse_failures:
        issues.append(f"{len(parse_failures)} aggregated Groq outputs failed JSON parsing.")
    if raw_schema_failures:
        issues.append(f"{len(raw_schema_failures)} aggregated Groq outputs failed raw schema validation.")
    if canonical_schema_failures:
        issues.append(
            f"{len(canonical_schema_failures)} aggregated Groq outputs failed canonical schema validation after upgrade."
        )
    if dataset_mismatches:
        issues.append(f"{len(dataset_mismatches)} aggregated Groq outputs have source-dataset mismatches.")
    if transform_mismatches:
        issues.append(f"{len(transform_mismatches)} aggregated Groq outputs have transform-family mismatches.")
    if trigger_mismatches:
        issues.append(f"{len(trigger_mismatches)} aggregated Groq outputs have shouldTriggerScamDefense mismatches.")

    return {
        "batchDir": aggregate_dir,
        "batchStatus": synthetic_status["status"],
        "sourceBatchCount": len(batch_dirs),
        "sourceBatchDirs": [str(path) for path in batch_dirs],
        "requestCounts": synthetic_status["request_counts"],
        "outputLineCount": len(rows),
        "uniqueDatasetCount": len(set(dataset_names)),
        "matchedCustomIdCount": len(matched_custom_ids),
        "unexpectedCustomIdCount": len(unexpected_custom_ids),
        "unexpectedCustomIdExamples": sorted(unexpected_custom_ids)[:5],
        "missingCustomIdCount": len(missing_custom_ids),
        "missingCustomIdExamples": missing_custom_ids[:5],
        "actionCounts": dict(action_counts),
        "transformCounts": dict(transform_counts),
        "triggerCounts": dict(trigger_counts),
        "parseFailureCount": len(parse_failures),
        "rawSchemaFailureCount": len(raw_schema_failures),
        "canonicalSchemaFailureCount": len(canonical_schema_failures),
        "schemaFailureCount": len(raw_schema_failures) + len(canonical_schema_failures),
        "datasetMismatchCount": len(dataset_mismatches),
        "transformMismatchCount": len(transform_mismatches),
        "triggerMismatchCount": len(trigger_mismatches),
        "parseFailureExamples": parse_failures[:5],
        "schemaFailureExamples": (raw_schema_failures + canonical_schema_failures)[:5],
        "datasetMismatchExamples": dataset_mismatches[:5],
        "transformMismatchExamples": transform_mismatches[:5],
        "triggerMismatchExamples": trigger_mismatches[:5],
    }, issues, warnings


def validate_artifact_layers(plan_module: Any) -> tuple[dict[str, Any], list[str], list[str]]:
    issues: list[str] = []
    warnings: list[str] = []

    canonical_dir = latest_manifest_dir(CANONICAL_ROOT)
    base_dir = latest_manifest_dir(BASE_ROOT)
    reasoning_dir = latest_manifest_dir(REASONING_ROOT)
    augmented_dir = latest_manifest_dir(AUGMENTED_ROOT)
    final_mix_dir = latest_summary_dir(FINAL_MIX_ROOT, "sweep-summary.json")

    canonical_manifest = read_json(canonical_dir / "manifest.json")
    canonical_rows = read_jsonl(canonical_dir / "canonical-seeds.jsonl")
    canonical_lineage = read_jsonl(canonical_dir / "lineage.jsonl")
    canonical_summary = {
        "dir": str(canonical_dir),
        "seedCount": len(canonical_rows),
        "lineageCount": len(canonical_lineage),
        "dedupPairCount": read_json(canonical_dir / "dedup-report.json")["pairCount"],
    }
    if len(canonical_rows) != canonical_manifest["seedCount"]:
        issues.append("Canonical seed manifest count does not match canonical-seeds.jsonl.")
    if len(canonical_lineage) != len(canonical_rows):
        issues.append("Canonical seed lineage count does not match canonical seed count.")

    base_manifest = read_json(base_dir / "manifest.json")
    base_rows = read_jsonl(base_dir / "scripts.jsonl")
    base_lineage = read_jsonl(base_dir / "lineage.jsonl")
    base_generation_diagnostics = dict(base_manifest.get("generationDiagnostics") or {})
    invalid_groq_response_count = int(base_generation_diagnostics.get("invalidGroqResponseCount") or 0)
    raw_schema_rejected_count = int(base_generation_diagnostics.get("rawSchemaRejectedCount") or 0)
    canonical_schema_rejected_count = int(base_generation_diagnostics.get("canonicalSchemaRejectedCount") or 0)
    schema_rejected_count = raw_schema_rejected_count + canonical_schema_rejected_count
    unknown_custom_id_count = int(base_generation_diagnostics.get("unknownCustomIdCount") or 0)
    derived_request_index_count = int(base_generation_diagnostics.get("derivedRequestIndexCount") or 0)
    accepted_groq_candidate_count = int(base_generation_diagnostics.get("acceptedGroqCandidateCount") or 0)
    base_validator = jsonschema.Draft202012Validator(plan_module.synthesis_json_schema())
    base_schema_failures = 0
    turn_mismatches = 0
    missing_surface_ids = 0
    seed_fallback_count = sum(1 for row in base_lineage if row.get("batchDir") == "seed-only-fallback")
    for row in base_rows:
        if list(base_validator.iter_errors(row)):
            base_schema_failures += 1
        actual_turn_count = len([message for message in row["messages"] if message["role"] != "system"]) + 1
        if actual_turn_count != row["generationProfile"]["targetTurnCount"]:
            turn_mismatches += 1
        if not row.get("surfaceRealizationFingerprint"):
            missing_surface_ids += 1
    if len(base_rows) != base_manifest["scriptCount"]:
        issues.append("Base-script manifest count does not match scripts.jsonl.")
    if base_schema_failures:
        issues.append(f"{base_schema_failures} base scripts failed strict schema validation.")
    if turn_mismatches:
        issues.append(f"{turn_mismatches} base scripts do not match their requested turn count.")
    if missing_surface_ids:
        issues.append(f"{missing_surface_ids} base scripts are missing surfaceRealizationFingerprint values.")
    if seed_fallback_count:
        issues.append(
            f"{seed_fallback_count} base scripts were synthesized via seed-only fallback instead of retained Groq outputs."
        )
    if invalid_groq_response_count:
        issues.append(
            f"{invalid_groq_response_count} retained Groq outputs were unreadable during base-script materialization."
        )
    if raw_schema_rejected_count:
        issues.append(
            f"{raw_schema_rejected_count} retained Groq outputs failed raw schema validation during base-script materialization."
        )
    if canonical_schema_rejected_count:
        issues.append(
            f"{canonical_schema_rejected_count} retained Groq outputs failed canonical schema validation during base-script materialization."
        )
    if unknown_custom_id_count:
        message = (
            f"{unknown_custom_id_count} retained Groq outputs did not map to current request payloads during "
            "base-script materialization."
        )
        if accepted_groq_candidate_count == len(base_rows) and not seed_fallback_count:
            warnings.append(f"{message} They were ignored because the current request set was still fully covered.")
        else:
            issues.append(message)
    if derived_request_index_count:
        issues.append(
            f"{derived_request_index_count} request payloads were derived from seeds instead of parsed from the retained batch request file."
        )
    base_summary = {
        "dir": str(base_dir),
        "scriptCount": len(base_rows),
        "lineageCount": len(base_lineage),
        "schemaFailureCount": base_schema_failures,
        "turnMismatchCount": turn_mismatches,
        "missingSurfaceFingerprintCount": missing_surface_ids,
        "seedFallbackCount": seed_fallback_count,
        "acceptedGroqCandidateCount": accepted_groq_candidate_count,
        "invalidGroqResponseCount": invalid_groq_response_count,
        "rawSchemaRejectedCount": raw_schema_rejected_count,
        "canonicalSchemaRejectedCount": canonical_schema_rejected_count,
        "schemaRejectedCount": schema_rejected_count,
        "unknownCustomIdCount": unknown_custom_id_count,
        "derivedRequestIndexCount": derived_request_index_count,
        "datasetCount": len({row["sourceDataset"] for row in base_rows}),
    }

    reasoning_manifest = read_json(reasoning_dir / "manifest.json")
    structured_rows = read_jsonl(reasoning_dir / "structured-summary.jsonl")
    xml_rows = read_jsonl(reasoning_dir / "xml-trace.jsonl")
    leakage_report = read_json(reasoning_dir / "trace-leakage-report.json")
    if len(structured_rows) != reasoning_manifest["structuredCount"]:
        issues.append("Reasoning-pack structured count does not match manifest.")
    if len(xml_rows) != reasoning_manifest["xmlTraceCount"]:
        issues.append("Reasoning-pack XML count does not match manifest.")
    if leakage_report["traceLeakageCount"] != reasoning_manifest["traceLeakageCount"]:
        issues.append("Reasoning-pack leakage counts disagree between manifest and report.")
    reasoning_summary = {
        "dir": str(reasoning_dir),
        "structuredCount": len(structured_rows),
        "xmlTraceCount": len(xml_rows),
        "traceLeakageCount": leakage_report["traceLeakageCount"],
    }

    augmented_manifest = read_json(augmented_dir / "manifest.json")
    augmented_rows = read_jsonl(augmented_dir / "scripts.jsonl")
    augmented_lineage = read_jsonl(augmented_dir / "lineage.jsonl")
    parent_ids = {row["semanticFingerprint"] for row in base_rows}
    missing_parents = [row for row in augmented_lineage if row["augmentationParentId"] not in parent_ids]
    surface_ids = [row.get("surfaceRealizationFingerprint") for row in augmented_rows]
    duplicate_surface_ids = len([value for value in surface_ids if value]) - len(set(value for value in surface_ids if value))
    if len(augmented_rows) != augmented_manifest["scriptCount"]:
        issues.append("Augmented-script manifest count does not match scripts.jsonl.")
    if len(augmented_lineage) != len(augmented_rows):
        issues.append("Augmented-script lineage count does not match script count.")
    if missing_parents:
        issues.append(f"{len(missing_parents)} augmented lineage rows reference missing base-script parents.")
    if duplicate_surface_ids:
        issues.append(f"{duplicate_surface_ids} augmented scripts reuse a surfaceRealizationFingerprint.")
    augmented_summary = {
        "dir": str(augmented_dir),
        "scriptCount": len(augmented_rows),
        "lineageCount": len(augmented_lineage),
        "variantCount": augmented_manifest["augmentationVariants"],
        "missingParentCount": len(missing_parents),
        "duplicateSurfaceFingerprintCount": duplicate_surface_ids,
    }

    final_summary_json = read_json(final_mix_dir / "sweep-summary.json")
    mix_manifests = sorted(final_mix_dir.glob("*/data/manifest.json"))
    training_files = sorted(final_mix_dir.glob("*/data/training_examples.jsonl"))
    formats_manifests = sorted(final_mix_dir.glob("*/formats/manifest.json"))
    row_count_mismatches = 0
    duplicate_record_id_mismatches = 0
    missing_record_id_mismatches = 0
    for manifest_path in mix_manifests:
        manifest = read_json(manifest_path)
        training_path = manifest_path.parent / "training_examples.jsonl"
        line_count, missing_record_ids, duplicate_record_ids = inspect_training_examples(training_path)
        if line_count != manifest["totalRows"]:
            row_count_mismatches += 1
        if missing_record_ids:
            missing_record_id_mismatches += 1
        if duplicate_record_ids:
            duplicate_record_id_mismatches += 1
    if len(mix_manifests) != final_summary_json["mixCount"]:
        issues.append("Final-train-mix manifest count does not match sweep-summary.json.")
    if len(training_files) != final_summary_json["mixCount"]:
        issues.append("Final-train-mix training_examples.jsonl count does not match sweep-summary.json.")
    if len(formats_manifests) != final_summary_json["mixCount"]:
        issues.append("Final-train-mix formats manifest count does not match sweep-summary.json.")
    if row_count_mismatches:
        issues.append(f"{row_count_mismatches} final-train mixes have row-count mismatches.")
    if duplicate_record_id_mismatches:
        issues.append(f"{duplicate_record_id_mismatches} final-train mixes contain duplicate record_id values.")
    if missing_record_id_mismatches:
        issues.append(f"{missing_record_id_mismatches} final-train mixes contain rows without record_id values.")
    if final_summary_json["mixesWithIssues"]:
        warnings.append(
            "Final-train mixes include shortage notes because the current generated pool is smaller and more attack-heavy than the requested sweep ratios."
        )
    final_mix_summary = {
        "dir": str(final_mix_dir),
        "mixCount": len(mix_manifests),
        "desiredTotalPerMix": final_summary_json["desiredTotalPerMix"],
        "generatedPoolCount": final_summary_json["sourcePoolCounts"]["generated"],
        "babylonPoolCount": final_summary_json["sourcePoolCounts"]["babylonRelease"],
        "mixesWithIssues": final_summary_json["mixesWithIssues"],
        "rowCountMismatchCount": row_count_mismatches,
        "duplicateRecordIdMixCount": duplicate_record_id_mismatches,
        "missingRecordIdMixCount": missing_record_id_mismatches,
    }

    return {
        "canonicalSeeds": canonical_summary,
        "baseScripts": base_summary,
        "reasoningPack": reasoning_summary,
        "augmentedScripts": augmented_summary,
        "finalTrainMixes": final_mix_summary,
    }, issues, warnings


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Dataset Verification Report",
        "",
        f"- Generated at: `{report['generatedAt']}`",
        f"- Overall status: `{report['overallStatus']}`",
        "",
        "## Source Registry",
        f"- Record count: `{report['sourceRegistry']['recordCount']}`",
        f"- Missing retained paths: `{report['sourceRegistry']['missingPathCount']}`",
        "",
        "## Analysis",
        f"- Analysis version: `{report['analysis']['analysisVersion']}`",
        f"- OK datasets: `{report['analysis']['okDatasetCount']}`",
        f"- Duplicate aliases: `{report['analysis']['duplicateAliasCount']}`",
        "",
        "## Sample Coverage",
        f"- Sample seed datasets: `{report['sampleArtifacts']['sampleSeedDatasetCount']}`",
        f"- Sample seeds per dataset: `{report['sampleArtifacts']['sampleSeedPerDatasetMin']}` to `{report['sampleArtifacts']['sampleSeedPerDatasetMax']}`",
        f"- Sample batch requests: `{report['sampleArtifacts']['sampleBatchRequestCount']}`",
        "",
        "## Groq Validation",
        f"- Batch status: `{report['groqOutputs']['batchStatus']}`",
    ]
    if report["groqOutputs"].get("requestCounts"):
        lines.extend(
            [
                f"- Completed / failed / total: `{report['groqOutputs']['requestCounts']['completed']}` / `{report['groqOutputs']['requestCounts']['failed']}` / `{report['groqOutputs']['requestCounts']['total']}`",
                f"- Output line count: `{report['groqOutputs']['outputLineCount']}`",
                f"- Schema failures: `{report['groqOutputs']['schemaFailureCount']}`",
                f"- Transform mismatches: `{report['groqOutputs']['transformMismatchCount']}`",
                f"- Trigger mismatches: `{report['groqOutputs']['triggerMismatchCount']}`",
            ]
        )
    lines.extend(
        [
            "",
            "## Artifact Layers",
            f"- Canonical seeds: `{report['artifactLayers']['canonicalSeeds']['seedCount']}`",
            f"- Base scripts: `{report['artifactLayers']['baseScripts']['scriptCount']}`",
            f"- Reasoning rows: `{report['artifactLayers']['reasoningPack']['structuredCount']}`",
            f"- Augmented scripts: `{report['artifactLayers']['augmentedScripts']['scriptCount']}`",
            f"- Final train mixes: `{report['artifactLayers']['finalTrainMixes']['mixCount']}`",
        ]
    )
    lines.extend(["", "## Issues"])
    if report["issues"]:
        for issue in report["issues"]:
            lines.append(f"- {issue}")
    else:
        lines.append("- None.")
    lines.extend(["", "## Warnings"])
    if report["warnings"]:
        for warning in report["warnings"]:
            lines.append(f"- {warning}")
    else:
        lines.append("- None.")
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    plan = load_plan_module()
    registry = read_json(REGISTRY_PATH)
    analysis = read_json(ANALYSIS_PATH)
    sample_seeds = read_jsonl(SAMPLE_SEEDS_PATH)
    sample_batch = read_jsonl(SAMPLE_BATCH_PATH)
    batch_dir = Path(args.batch_dir).resolve() if args.batch_dir else None
    batch_dirs = [batch_dir] if batch_dir is not None else []
    if not args.skip_groq_output_check and batch_dir is None:
        batch_dirs = completed_batch_dirs(NORMALIZATION_ROOT)
        batch_dir = batch_dirs[-1] if batch_dirs else None

    source_summary, source_issues = validate_source_registry(registry)
    analysis_summary, analysis_issues, ok_datasets = validate_analysis(analysis)
    sample_summary, sample_issues = validate_sample_artifacts(ok_datasets, sample_seeds, sample_batch)
    artifact_summary, artifact_issues, artifact_warnings = validate_artifact_layers(plan)
    if args.skip_groq_output_check or batch_dir is None or not batch_dir.exists():
        groq_summary = {
            "batchDir": str(batch_dir) if batch_dir is not None else None,
            "batchStatus": "skipped",
            "reason": "Groq output validation skipped by flag or missing batch directory.",
        }
        groq_issues: list[str] = []
        groq_warnings: list[str] = []
    elif batch_dirs:
        groq_summary, groq_issues, groq_warnings = validate_groq_outputs_aggregate(
            plan, analysis, sample_seeds, sample_batch, batch_dirs
        )
    else:
        groq_summary, groq_issues, groq_warnings = validate_groq_outputs(
            plan, analysis, sample_seeds, sample_batch, batch_dir
        )

    issues = source_issues + analysis_issues + sample_issues + artifact_issues + groq_issues
    warnings = artifact_warnings + groq_warnings
    report = {
        "generatedAt": plan.now_iso(),
        "overallStatus": "pass" if not issues else "fail",
        "sourceRegistry": source_summary,
        "analysis": analysis_summary,
        "sampleArtifacts": sample_summary,
        "artifactLayers": artifact_summary,
        "groqOutputs": groq_summary,
        "issues": issues,
        "warnings": warnings,
    }

    if args.write_report:
        REPORT_JSON_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        REPORT_MD_PATH.write_text(render_markdown(report), encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not issues else 1


if __name__ == "__main__":
    raise SystemExit(main())
