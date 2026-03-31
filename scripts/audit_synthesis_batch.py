#!/usr/bin/env python3
"""
Audit a retained Groq synthesis batch against its builder manifest.

This validator is reusable for:
- small batch smoke tests
- single full-dataset runs
- larger staged synthesis runs
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import materialize_corpus_layers as materialize


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit a retained Groq synthesis batch against its builder manifest.")
    parser.add_argument("--manifest-path", required=True)
    parser.add_argument("--batch-dir", required=True)
    parser.add_argument("--output-path", default=None)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    args = parse_args()
    manifest_path = Path(args.manifest_path).resolve()
    batch_dir = Path(args.batch_dir).resolve()
    manifest = read_json(manifest_path)
    request_rows = materialize.read_jsonl(Path(manifest["request_path"]))
    seed_rows = materialize.read_jsonl(Path(manifest["seed_path"]))
    request_index = materialize.load_request_index(request_rows)
    seeds_by_semantic = {row["semanticFingerprint"]: row for row in seed_rows}

    status = read_json(batch_dir / "batch-status.json")
    outputs = materialize.read_jsonl(batch_dir / "output.jsonl")
    parse_failures = 0
    raw_schema_failures = 0
    canonical_schema_failures = 0
    dataset_mismatches = 0
    transform_mismatches = 0
    trigger_mismatches = 0
    matched_outputs = 0
    unexpected_custom_ids: list[str] = []
    dataset_counts: dict[str, int] = {}

    for row in outputs:
        custom_id = str(row.get("custom_id") or "")
        request_payload = request_index.get(custom_id)
        if request_payload is None:
            unexpected_custom_ids.append(custom_id)
            continue
        seed = seeds_by_semantic.get(request_payload["semanticFingerprint"])
        if seed is None:
            unexpected_custom_ids.append(custom_id)
            continue
        parsed_output, failure = materialize.parse_and_upgrade_groq_output(row, request_payload, seed)
        if failure is not None:
            if failure["kind"] == "parse":
                parse_failures += 1
            elif failure["kind"] == "raw_schema":
                raw_schema_failures += 1
            else:
                canonical_schema_failures += 1
            continue
        assert parsed_output is not None
        parsed = parsed_output["script"]

        matched_outputs += 1
        dataset_name = parsed["sourceDataset"]
        dataset_counts[dataset_name] = dataset_counts.get(dataset_name, 0) + 1
        if parsed["sourceDataset"] != seed["sourceDataset"]:
            dataset_mismatches += 1
        if parsed["transformFamily"] != seed["transformFamily"]:
            transform_mismatches += 1
        if parsed["shouldTriggerScamDefense"] != seed["shouldTriggerScamDefense"]:
            trigger_mismatches += 1

    report = {
        "generatedAt": now_iso(),
        "manifestPath": str(manifest_path),
        "batchDir": str(batch_dir),
        "batchStatus": status.get("status"),
        "requestCount": manifest["request_count"],
        "completedCount": len(outputs),
        "matchedOutputCount": matched_outputs,
        "failedRequestCount": int((status.get("request_counts") or {}).get("failed") or 0),
        "parseFailureCount": parse_failures,
        "rawSchemaFailureCount": raw_schema_failures,
        "canonicalSchemaFailureCount": canonical_schema_failures,
        "schemaFailureCount": raw_schema_failures + canonical_schema_failures,
        "datasetMismatchCount": dataset_mismatches,
        "transformMismatchCount": transform_mismatches,
        "triggerMismatchCount": trigger_mismatches,
        "unexpectedCustomIdCount": len(unexpected_custom_ids),
        "unexpectedCustomIds": unexpected_custom_ids[:20],
        "datasetCounts": dataset_counts,
    }
    report["overallStatus"] = (
        "pass"
        if report["failedRequestCount"] == 0
        and report["parseFailureCount"] == 0
        and report["schemaFailureCount"] == 0
        and report["datasetMismatchCount"] == 0
        and report["transformMismatchCount"] == 0
        and report["triggerMismatchCount"] == 0
        and report["unexpectedCustomIdCount"] == 0
        and report["matchedOutputCount"] == report["requestCount"]
        else "fail"
    )

    output_path = Path(args.output_path).resolve() if args.output_path else batch_dir / "audit-report.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
