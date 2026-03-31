#!/usr/bin/env python3
"""
Preflight a corpus-wide Groq synthesis run without writing the full request corpus.

The report answers:
- how many retained source rows are in scope
- how many sample synthesis requests were measured
- how large a full Groq request set would likely be
- how many Groq batch files/jobs that would imply under current published limits
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from math import ceil
from pathlib import Path
import sys
from typing import Any

import pyarrow.parquet as pq

import analyze_and_prepare_synthesis as plan
import build_synthesis_batches as batches
import pipeline_paths as paths

WORKSPACE_ROOT = paths.WORKSPACE_ROOT
ANALYSIS_PATH = paths.INTERMEDIATE_NORMALIZED_ROOT / "analysis.json"
OUTPUT_ROOT = paths.INTERMEDIATE_SYNTHESIS_PREFLIGHT_ROOT
PREFLIGHT_VERSION = "2026-03-29-full-synthesis-preflight-v1"

# Groq Batch API docs currently state 50,000 lines and 200 MB per uploaded JSONL file.
GROQ_BATCH_LINE_LIMIT = 50_000
GROQ_BATCH_BYTE_LIMIT = 200_000_000
GROQ_RECOMMENDED_REQUESTS_PER_BATCH = 1_000


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Estimate the size of a full retained-corpus Groq synthesis run.")
    parser.add_argument("--samples-per-dataset", type=int, default=3)
    parser.add_argument("--dataset", action="append", default=None, help="Optional dataset name filter.")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def count_nonblank_lines(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def count_csv_rows(path: Path, *, delimiter: str) -> int:
    csv.field_size_limit(sys.maxsize)
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle, delimiter=delimiter)
        try:
            next(reader)
        except StopIteration:
            return 0
        return sum(1 for _ in reader)


def count_json_rows(path: Path) -> int:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError:
        parsed = json.loads(path.read_text(encoding="latin-1"))
    except json.JSONDecodeError:
        return count_nonblank_lines(path)

    if isinstance(parsed, list):
        return len(parsed)
    if isinstance(parsed, dict):
        expanded = plan.expand_top_level_lists(parsed, 1_000_000_000)
        if expanded:
            return len(expanded)
        for value in parsed.values():
            if isinstance(value, list):
                return len(value)
        return 1
    return 1


def count_rows(path: Path) -> int:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pq.ParquetFile(path).metadata.num_rows
    if suffix == ".jsonl":
        return count_nonblank_lines(path)
    if suffix == ".json":
        return count_json_rows(path)
    if suffix == ".csv":
        return count_csv_rows(path, delimiter=",")
    if suffix == ".tsv":
        return count_csv_rows(path, delimiter="\t")
    if suffix == ".txt":
        return count_nonblank_lines(path)
    if suffix == ".md":
        sections = plan.markdown_sections(path.read_text(encoding="utf-8", errors="replace"), 1_000_000_000)
        return len(sections)
    if suffix in {".yaml", ".yml"}:
        return len(plan.load_yaml_rows(path, 1_000_000_000))
    raise ValueError(f"Unsupported data file type: {path}")


def sample_request_stats(analysis: dict[str, Any], *, samples_per_dataset: int, model: str) -> dict[str, Any]:
    dataset_name = analysis["name"]
    local_path = Path(analysis["localPath"])
    data_files = plan.choose_data_files(local_path, kind=analysis["kind"])
    request_sizes: list[int] = []
    unique_fingerprints: set[str] = set()
    sampled_row_count = 0

    for data_file in data_files:
        inferred_shape: str | None = None
        transform_recipe: dict[str, Any] | None = None
        row_index = 0
        for row in batches.iter_rows(data_file):
            if sampled_row_count >= samples_per_dataset:
                break
            parsed_row = {str(key): plan.parse_json_maybe(value) for key, value in row.items()}
            if inferred_shape is None:
                inferred_shape = plan.infer_shape(dataset_name, parsed_row)
                transform_recipe = plan.transform_family_for(dataset_name, analysis["group"], inferred_shape)
            if inferred_shape is None or transform_recipe is None:
                raise RuntimeError(f"Failed to infer transform recipe for sampled dataset {dataset_name}")
            seed = plan.build_seed_payload(
                repo_id=dataset_name,
                group=analysis["group"],
                inferred_shape=inferred_shape,
                sample_file=data_file,
                row_index=row_index,
                row=parsed_row,
                transform_recipe=transform_recipe,
            )
            request = batches.batch_request_for_seed(seed, analysis, model, sampled_row_count)
            request_sizes.append(batches.jsonl_line_size(request))
            unique_fingerprints.add(str(seed["semanticFingerprint"]))
            sampled_row_count += 1
            row_index += 1
        if sampled_row_count >= samples_per_dataset:
            break

    average_request_bytes = int(round(sum(request_sizes) / len(request_sizes))) if request_sizes else 0
    unique_ratio = (len(unique_fingerprints) / sampled_row_count) if sampled_row_count else 0.0
    return {
        "sampledRowCount": sampled_row_count,
        "sampledUniqueFingerprintCount": len(unique_fingerprints),
        "sampledUniqueRatio": round(unique_ratio, 4),
        "averageRequestBytes": average_request_bytes,
        "maxSampleRequestBytes": max(request_sizes) if request_sizes else 0,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Full Synthesis Preflight",
        "",
        f"- Generated at: `{report['generatedAt']}`",
        f"- Analysis fingerprint: `{report['analysisOutputFingerprint']}`",
        f"- In-scope datasets: `{report['datasetCount']}`",
        f"- Total retained source rows: `{report['totalSourceRows']:,}`",
        f"- Sampled request count: `{report['totalSampledRows']}`",
        f"- Estimated average request size: `{report['averageRequestBytes']:,}` bytes",
        f"- Estimated request volume: `{report['estimatedRequestGiB']:.2f}` GiB",
        f"- Minimum Groq batch files by 50k-line limit: `{report['minimumBatchCountByLineLimit']:,}`",
        f"- Minimum Groq batch files by 200MB limit: `{report['minimumBatchCountByByteLimit']:,}`",
        f"- Recommended 1k-request Groq jobs: `{report['recommendedBatchCountByRequestWindow']:,}`",
        "",
        "## Largest Datasets",
        "",
    ]
    for item in report["largestDatasets"][:15]:
        lines.append(
            f"- `{item['name']}`: `{item['sourceRowCount']:,}` rows, "
            f"sample avg `{item['sample']['averageRequestBytes']:,}` bytes/request"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    analysis_data = json.loads(ANALYSIS_PATH.read_text(encoding="utf-8"))
    dataset_filters = set(args.dataset or []) or None
    analyses = batches.relevant_analyses(analysis_data, dataset_filters)
    analysis_manifest = analysis_data["manifest"]

    report_fingerprint = plan.stable_hash(
        {
            "version": PREFLIGHT_VERSION,
            "analysis_output_fingerprint": analysis_manifest["output_fingerprint"],
            "samples_per_dataset": args.samples_per_dataset,
            "dataset_filters": sorted(dataset_filters) if dataset_filters else None,
        }
    )
    output_dir = OUTPUT_ROOT / report_fingerprint
    report_path = output_dir / "report.json"
    markdown_path = output_dir / "report.md"
    if report_path.exists() and not args.force:
        print(f"preflight report already exists at {output_dir}")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_reports: list[dict[str, Any]] = []
    total_source_rows = 0
    total_sampled_rows = 0
    weighted_request_bytes = 0

    for analysis in analyses:
        local_path = Path(analysis["localPath"])
        data_files = plan.choose_data_files(local_path, kind=analysis["kind"])
        source_row_count = sum(count_rows(path) for path in data_files)
        sample = sample_request_stats(analysis, samples_per_dataset=args.samples_per_dataset, model=plan.DEFAULT_MODEL)
        total_source_rows += source_row_count
        total_sampled_rows += int(sample["sampledRowCount"])
        weighted_request_bytes += source_row_count * int(sample["averageRequestBytes"])
        dataset_reports.append(
            {
                "name": analysis["name"],
                "kind": analysis["kind"],
                "group": analysis["group"],
                "sourceRetained": bool(analysis.get("sourceRetained")),
                "dataFileCount": len(data_files),
                "sourceRowCount": source_row_count,
                "sample": sample,
            }
        )

    average_request_bytes = int(round(weighted_request_bytes / total_source_rows)) if total_source_rows else 0
    estimated_request_bytes = total_source_rows * average_request_bytes
    report = {
        "generatedAt": now_iso(),
        "version": PREFLIGHT_VERSION,
        "analysisOutputFingerprint": analysis_manifest["output_fingerprint"],
        "datasetCount": len(analyses),
        "datasetFilters": sorted(dataset_filters) if dataset_filters else None,
        "samplesPerDataset": args.samples_per_dataset,
        "groqBatchLimits": {
            "lineLimit": GROQ_BATCH_LINE_LIMIT,
            "byteLimit": GROQ_BATCH_BYTE_LIMIT,
            "recommendedRequestWindow": GROQ_RECOMMENDED_REQUESTS_PER_BATCH,
        },
        "totalSourceRows": total_source_rows,
        "totalSampledRows": total_sampled_rows,
        "averageRequestBytes": average_request_bytes,
        "estimatedRequestBytes": estimated_request_bytes,
        "estimatedRequestGiB": round(estimated_request_bytes / (1024**3), 3),
        "minimumBatchCountByLineLimit": ceil(total_source_rows / GROQ_BATCH_LINE_LIMIT) if total_source_rows else 0,
        "minimumBatchCountByByteLimit": ceil(estimated_request_bytes / GROQ_BATCH_BYTE_LIMIT) if estimated_request_bytes else 0,
        "recommendedBatchCountByRequestWindow": ceil(total_source_rows / GROQ_RECOMMENDED_REQUESTS_PER_BATCH) if total_source_rows else 0,
        "largestDatasets": sorted(dataset_reports, key=lambda item: item["sourceRowCount"], reverse=True),
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    print(f"wrote preflight report to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
