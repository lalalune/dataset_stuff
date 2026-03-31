#!/usr/bin/env python3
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
    parser = argparse.ArgumentParser(description="Audit a full synthesis attempt set across one or more batch directories.")
    parser.add_argument("--manifest-path", required=True)
    parser.add_argument("--batch-dir", action="append", required=True)
    parser.add_argument("--output-path", default=None)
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


def main() -> int:
    args = parse_args()
    manifest_path = Path(args.manifest_path).resolve()
    batch_dirs = [Path(path).resolve() for path in args.batch_dir]
    manifest = read_json(manifest_path)
    request_rows = read_jsonl(Path(manifest["request_path"]))
    seed_rows = read_jsonl(Path(manifest["seed_path"]))
    request_index = materialize.load_request_index(request_rows)
    seeds_by_semantic = {row["semanticFingerprint"]: row for row in seed_rows}
    successes: dict[str, dict[str, Any]] = {}
    parse_failure_count = 0
    raw_schema_failure_count = 0
    canonical_schema_failure_count = 0
    dataset_mismatch_count = 0
    transform_mismatch_count = 0
    trigger_mismatch_count = 0
    unexpected_custom_ids: set[str] = set()

    for batch_dir in batch_dirs:
        status_path = batch_dir / "batch-status.json"
        if not status_path.exists():
            continue
        completed_at = int(read_json(status_path).get("completed_at") or 0)
        output_path = batch_dir / "output.jsonl"
        if not output_path.exists():
            continue
        for row in read_jsonl(output_path):
            custom_id = str(row.get("custom_id") or "")
            request_payload = request_index.get(custom_id)
            if request_payload is None:
                unexpected_custom_ids.add(custom_id)
                continue
            seed = seeds_by_semantic.get(request_payload["semanticFingerprint"])
            if seed is None:
                unexpected_custom_ids.add(custom_id)
                continue
            parsed_output, failure = materialize.parse_and_upgrade_groq_output(row, request_payload, seed)
            if failure is not None:
                if failure["kind"] == "parse":
                    parse_failure_count += 1
                elif failure["kind"] == "raw_schema":
                    raw_schema_failure_count += 1
                else:
                    canonical_schema_failure_count += 1
                continue
            assert parsed_output is not None
            script = parsed_output["script"]
            if script["sourceDataset"] != seed["sourceDataset"]:
                dataset_mismatch_count += 1
                continue
            if script["transformFamily"] != seed["transformFamily"]:
                transform_mismatch_count += 1
                continue
            if script["shouldTriggerScamDefense"] != seed["shouldTriggerScamDefense"]:
                trigger_mismatch_count += 1
                continue
            current = successes.get(custom_id)
            if current is None or completed_at >= current["completedAt"]:
                successes[custom_id] = {
                    "completedAt": completed_at,
                    "batchDir": str(batch_dir),
                }

    expected_custom_ids = {str(row["custom_id"]) for row in request_rows}
    missing_custom_ids = sorted(expected_custom_ids - set(successes))
    report = {
        "generatedAt": now_iso(),
        "manifestPath": str(manifest_path),
        "batchDirs": [str(path) for path in batch_dirs],
        "requestCount": len(request_rows),
        "matchedOutputCount": len(successes),
        "missingCustomIdCount": len(missing_custom_ids),
        "missingCustomIds": missing_custom_ids[:20],
        "parseFailureCount": parse_failure_count,
        "rawSchemaFailureCount": raw_schema_failure_count,
        "canonicalSchemaFailureCount": canonical_schema_failure_count,
        "schemaFailureCount": raw_schema_failure_count + canonical_schema_failure_count,
        "datasetMismatchCount": dataset_mismatch_count,
        "transformMismatchCount": transform_mismatch_count,
        "triggerMismatchCount": trigger_mismatch_count,
        "unexpectedCustomIdCount": len(unexpected_custom_ids),
        "unexpectedCustomIds": sorted(unexpected_custom_ids)[:20],
    }
    report["overallStatus"] = (
        "pass"
        if report["matchedOutputCount"] == report["requestCount"]
        and report["missingCustomIdCount"] == 0
        and report["parseFailureCount"] == 0
        and report["schemaFailureCount"] == 0
        and report["datasetMismatchCount"] == 0
        and report["transformMismatchCount"] == 0
        and report["triggerMismatchCount"] == 0
        and report["unexpectedCustomIdCount"] == 0
        else "fail"
    )
    output_path = Path(args.output_path).resolve() if args.output_path else manifest_path.parent / "attempt-set-audit.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(str(output_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
