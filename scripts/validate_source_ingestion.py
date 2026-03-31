#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import analyze_and_prepare_synthesis as plan
import build_synthesis_batches as batches
import pipeline_paths as paths

WORKSPACE_ROOT = paths.WORKSPACE_ROOT
DATASETS_ROOT = paths.DATASETS_ROOT
ANALYSIS_PATH = paths.INTERMEDIATE_NORMALIZED_ROOT / "analysis.json"
OUTPUT_ROOT = paths.SOURCE_INGESTION_VALIDATION_ROOT
VALIDATION_VERSION = "2026-03-30-source-ingestion-v1"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate that retained source datasets can be ingested by the synthesis pipeline.")
    parser.add_argument("--dataset", action="append", default=None, help="Optional dataset filter.")
    parser.add_argument("--requests-per-dataset", type=int, default=3)
    parser.add_argument("--max-files-per-dataset", type=int, default=3)
    parser.add_argument("--output-path", default=None)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def relevant_datasets(dataset_filters: set[str] | None) -> list[dict[str, Any]]:
    analysis = read_json(ANALYSIS_PATH)
    return batches.relevant_analyses(analysis, dataset_filters)


def validate_dataset(
    analysis: dict[str, Any],
    *,
    requests_per_dataset: int,
    max_files_per_dataset: int,
) -> dict[str, Any]:
    dataset_name = str(analysis["name"])
    local_path = Path(analysis["localPath"])
    data_files = plan.choose_data_files(local_path, kind=analysis["kind"])
    record: dict[str, Any] = {
        "dataset": dataset_name,
        "kind": analysis["kind"],
        "group": analysis["group"],
        "localPath": str(local_path),
        "dataFileCount": len(data_files),
        "validatedFileCount": 0,
        "sourceRowCount": 0,
        "requestCount": 0,
        "status": "ok",
        "files": [],
        "errors": [],
    }
    if not data_files:
        record["status"] = "error"
        record["errors"].append("No supported data files found.")
        return record

    files_to_validate = data_files[: max(max_files_per_dataset, 1)]
    for data_file in files_to_validate:
        file_record: dict[str, Any] = {
            "path": str(data_file),
            "rowsRead": 0,
            "requestsBuilt": 0,
            "status": "ok",
        }
        inferred_shape: str | None = None
        transform_recipe: dict[str, Any] | None = None
        row_index = 0
        try:
            for row in batches.iter_rows(data_file):
                record["sourceRowCount"] += 1
                file_record["rowsRead"] += 1
                parsed_row = {str(key): plan.parse_json_maybe(value) for key, value in row.items()}
                if inferred_shape is None:
                    inferred_shape = plan.infer_shape(dataset_name, parsed_row)
                    transform_recipe = plan.transform_family_for(dataset_name, analysis["group"], inferred_shape)
                    file_record["inferredShape"] = inferred_shape
                    file_record["transformFamily"] = transform_recipe["transform_family"]
                if inferred_shape is None or transform_recipe is None:
                    raise RuntimeError("Failed to infer transform recipe.")
                seed = plan.build_seed_payload(
                    repo_id=dataset_name,
                    group=analysis["group"],
                    inferred_shape=inferred_shape,
                    sample_file=data_file,
                    row_index=row_index,
                    row=parsed_row,
                    transform_recipe=transform_recipe,
                )
                request = batches.batch_request_for_seed(seed, analysis, plan.DEFAULT_MODEL, record["requestCount"])
                if not request.get("custom_id"):
                    raise RuntimeError("Request builder returned an empty custom_id.")
                row_index += 1
                record["requestCount"] += 1
                file_record["requestsBuilt"] += 1
                if record["requestCount"] >= requests_per_dataset:
                    break
        except Exception as exc:  # noqa: BLE001
            file_record["status"] = "error"
            file_record["error"] = f"{type(exc).__name__}: {exc}"
            record["status"] = "error"
            record["errors"].append(f"{data_file}: {type(exc).__name__}: {exc}")
        record["files"].append(file_record)
        record["validatedFileCount"] += 1
        if record["status"] == "error" or record["requestCount"] >= requests_per_dataset:
            break

    if record["requestCount"] == 0 and record["status"] == "ok":
        record["status"] = "error"
        record["errors"].append("Dataset did not yield any buildable requests.")
    return record


def build_report(records: list[dict[str, Any]], *, dataset_count: int, requests_per_dataset: int, max_files_per_dataset: int) -> dict[str, Any]:
    ok_records = [record for record in records if record["status"] == "ok"]
    error_records = [record for record in records if record["status"] != "ok"]
    return {
        "generatedAt": now_iso(),
        "validationVersion": VALIDATION_VERSION,
        "analysisPath": str(ANALYSIS_PATH),
        "datasetCount": dataset_count,
        "requestsPerDataset": requests_per_dataset,
        "maxFilesPerDataset": max_files_per_dataset,
        "okCount": len(ok_records),
        "errorCount": len(error_records),
        "overallStatus": "pass" if not error_records else "fail",
        "totalRequestsBuilt": sum(int(record["requestCount"]) for record in records),
        "totalSourceRowsRead": sum(int(record["sourceRowCount"]) for record in records),
        "datasets": records,
    }


def main() -> int:
    args = parse_args()
    dataset_filters = set(args.dataset or []) or None
    analyses = relevant_datasets(dataset_filters)
    records = [
        validate_dataset(
            analysis,
            requests_per_dataset=args.requests_per_dataset,
            max_files_per_dataset=args.max_files_per_dataset,
        )
        for analysis in analyses
    ]
    report = build_report(
        records,
        dataset_count=len(analyses),
        requests_per_dataset=args.requests_per_dataset,
        max_files_per_dataset=args.max_files_per_dataset,
    )
    if args.output_path:
        output_path = Path(args.output_path).resolve()
    else:
        output_dir = OUTPUT_ROOT / plan.stable_hash(
            {
                "validation_version": VALIDATION_VERSION,
                "analysis_fingerprint": read_json(ANALYSIS_PATH)["manifest"]["output_fingerprint"],
                "dataset_filters": sorted(dataset_filters) if dataset_filters else None,
                "requests_per_dataset": args.requests_per_dataset,
                "max_files_per_dataset": args.max_files_per_dataset,
            }
        )
        output_path = output_dir / "report.json"
    write_json(output_path, report)
    print(str(output_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
