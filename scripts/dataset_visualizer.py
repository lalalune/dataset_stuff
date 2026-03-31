#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

import analyze_and_prepare_synthesis as plan
import pipeline_paths as paths
from analyze_variance_distributions import (
    analyze_distributions,
    check_distribution_health,
    generate_test_seeds,
)


WORKSPACE_ROOT = paths.WORKSPACE_ROOT
DATASETS_ROOT = paths.DATASETS_ROOT
SOURCE_REGISTRY_PATH = paths.MANIFESTS_ROOT / "source_registry.json"
ANALYSIS_PATH = paths.INTERMEDIATE_NORMALIZED_ROOT / "analysis.json"
LIVE_SWEEP_ROOT = paths.LIVE_SWEEP_ROOT
FINAL_RELEASE_STATE_PATH = paths.FINAL_RELEASE_ROOT / "release-state.json"
DEFAULT_ROWS = 5


@dataclass(frozen=True)
class Snapshot:
    registry: dict[str, Any]
    analysis: dict[str, Any]
    run_states: dict[str, dict[str, Any]]
    release_state: dict[str, Any]
    inventory_rows: list[dict[str, Any]]
    dataset_names: list[str]
    groups: list[str]
    kinds: list[str]
    final_variants: list[str]
    final_files: list[str]
    artifact_presence: dict[str, dict[str, int]]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def try_parse_json(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text or text[0] not in "{[":
        return value
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return value


def json_preview(value: Any, limit: int = 320) -> str:
    rendered = json.dumps(value, ensure_ascii=False, default=str)
    if len(rendered) <= limit:
        return rendered
    return rendered[: limit - 1].rstrip() + "…"


def format_bytes(size_bytes: int | None) -> str:
    if not size_bytes:
        return "0 B"
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(size_bytes)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} {unit}"
        size /= 1024
    return f"{size_bytes} B"


def slugify_dataset(name: str) -> str:
    return name.replace("/", "--")


def relpath_text(path: str | Path | None) -> str:
    if not path:
        return ""
    try:
        return str(Path(path).resolve().relative_to(WORKSPACE_ROOT))
    except Exception:
        return str(path)


def dataset_name_from_record(record: dict[str, Any]) -> str:
    return str(record.get("name") or record.get("repo_id") or record.get("dataset") or record.get("slug") or "").strip()


def load_run_states(root: Path) -> dict[str, dict[str, Any]]:
    states: dict[str, dict[str, Any]] = {}
    if not root.exists():
        return states
    for state_path in root.glob("*/state.json"):
        try:
            payload = read_json(state_path)
        except Exception:
            continue
        dataset_name = payload.get("dataset")
        if not dataset_name:
            continue
        states[str(dataset_name)] = payload
    return states


def latest_attempt_audit(run_state: dict[str, Any]) -> dict[str, Any] | None:
    audit_path = run_state.get("finalAuditPath")
    if audit_path:
        path = Path(audit_path)
        if path.exists():
            return read_json(path)
    attempts = list(run_state.get("attempts") or [])
    for attempt in reversed(attempts):
        audit_path = attempt.get("auditPath")
        if not audit_path:
            continue
        path = Path(audit_path)
        if path.exists():
            return read_json(path)
    return None


def aggregate_request_progress(run_state: dict[str, Any]) -> dict[str, int]:
    audit = latest_attempt_audit(run_state)
    if audit is not None and run_state.get("status") == "completed":
        request_count = int(audit.get("requestCount") or 0)
        missing_count = int(audit.get("missingCustomIdCount") or 0)
        matched_count = int(audit.get("matchedOutputCount") or 0)
        return {
            "completed": matched_count,
            "failed": missing_count,
            "total": request_count,
        }

    counts = {"completed": 0, "failed": 0, "total": 0}
    run_dir = Path(run_state.get("datasetStatePath") or "").parent if run_state.get("datasetStatePath") else None
    if run_dir is None or not run_dir.exists():
        dataset_name = run_state.get("dataset")
        if dataset_name:
            candidate = LIVE_SWEEP_ROOT / slugify_dataset(str(dataset_name))
            if candidate.exists():
                run_dir = candidate
    if run_dir is None or not run_dir.exists():
        return counts
    for batch_status_path in sorted(run_dir.glob("attempt-*/direct-*/batch-status.json")):
        try:
            batch_status = read_json(batch_status_path)
        except Exception:
            continue
        request_counts = batch_status.get("request_counts") or batch_status.get("requestCounts") or {}
        counts["completed"] += int(request_counts.get("completed") or 0)
        counts["failed"] += int(request_counts.get("failed") or 0)
        counts["total"] += int(request_counts.get("total") or 0)
    return counts


def active_artifact_files(release_state: dict[str, Any]) -> dict[str, Path]:
    artifact_dirs = release_state.get("artifactDirs") or {}
    files: dict[str, Path] = {}
    mapping = {
        "canonicalSeeds": "canonicalSeedsDir",
        "baseScripts": "baseScriptsDir",
        "reasoningPacks": "reasoningPacksDir",
        "augmentedScripts": "augmentedScriptsDir",
    }
    for key, dir_key in mapping.items():
        directory = artifact_dirs.get(dir_key)
        if not directory:
            continue
        root = Path(directory)
        if key == "canonicalSeeds":
            candidate = root / "canonical-seeds.jsonl"
        else:
            candidate = root / "scripts.jsonl"
        if candidate.exists():
            files[key] = candidate
    return files


def collect_artifact_presence(release_state: dict[str, Any]) -> dict[str, dict[str, int]]:
    presence: dict[str, dict[str, int]] = {}
    for layer_name, path in active_artifact_files(release_state).items():
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                dataset_name = row.get("sourceDataset")
                if not dataset_name:
                    continue
                entry = presence.setdefault(str(dataset_name), {})
                entry[layer_name] = entry.get(layer_name, 0) + 1
    return presence


def load_snapshot(
    *,
    source_registry_path: Path = SOURCE_REGISTRY_PATH,
    analysis_path: Path = ANALYSIS_PATH,
    live_sweep_root: Path = LIVE_SWEEP_ROOT,
    final_release_state_path: Path = FINAL_RELEASE_STATE_PATH,
) -> Snapshot:
    registry = read_json(source_registry_path)
    analysis = read_json(analysis_path)
    run_states = load_run_states(live_sweep_root)
    release_state = read_json(final_release_state_path)
    artifact_presence = collect_artifact_presence(release_state)

    registry_by_name = {
        dataset_name_from_record(record): record
        for record in registry.get("records") or []
        if dataset_name_from_record(record)
    }
    analysis_by_name = {
        dataset_name_from_record(record): record
        for record in analysis.get("datasets") or []
        if dataset_name_from_record(record)
    }
    dataset_names = sorted(set(registry_by_name) | set(analysis_by_name))
    rows: list[dict[str, Any]] = []
    for dataset_name in dataset_names:
        source_record = registry_by_name.get(dataset_name, {})
        analysis_record = analysis_by_name.get(dataset_name, {})
        run_state = run_states.get(dataset_name)
        analysis_status = analysis_record.get("analysisStatus", "")
        if analysis_status == "manual_source_repo":
            run_status = "manual-source"
        elif analysis_status == "out_of_scope":
            run_status = "out-of-scope"
        elif run_state is None:
            run_status = "queued"
        else:
            run_status = str(run_state.get("status") or "queued")
        progress = aggregate_request_progress(run_state or {"dataset": dataset_name})
        artifact_counts = artifact_presence.get(dataset_name, {})
        row = {
            "dataset": dataset_name,
            "kind": source_record.get("kind") or analysis_record.get("kind") or "",
            "group": source_record.get("group") or analysis_record.get("group") or "",
            "bucket": source_record.get("processing_bucket") or analysis_record.get("processingBucket") or "",
            "source_status": source_record.get("status") or "",
            "source_retained": bool(source_record.get("source_retained") or analysis_record.get("sourceRetained")),
            "analysis_status": analysis_status,
            "run_status": run_status,
            "transform_family": analysis_record.get("transformFamily") or "",
            "target_behavior": analysis_record.get("targetBehavior") or "",
            "sample_file": analysis_record.get("sampleFile") or "",
            "file_count": int(source_record.get("file_count") or 0),
            "size_bytes": int(source_record.get("size_bytes") or 0),
            "size": format_bytes(int(source_record.get("size_bytes") or 0)),
            "completed_requests": progress["completed"],
            "failed_requests": progress["failed"],
            "total_requests": progress["total"],
            "completion_pct": round((progress["completed"] / progress["total"]) * 100, 1) if progress["total"] else 0.0,
            "canonical_seed_rows": int(artifact_counts.get("canonicalSeeds") or 0),
            "base_script_rows": int(artifact_counts.get("baseScripts") or 0),
            "augmented_rows": int(artifact_counts.get("augmentedScripts") or 0),
            "local_path": source_record.get("local_path") or analysis_record.get("localPath") or "",
        }
        rows.append(row)

    final_variants = active_final_variants(release_state)
    final_files = final_variant_files(release_state, final_variants[0] if final_variants else None)
    groups = sorted({row["group"] for row in rows if row["group"]})
    kinds = sorted({row["kind"] for row in rows if row["kind"]})
    return Snapshot(
        registry=registry,
        analysis=analysis,
        run_states=run_states,
        release_state=release_state,
        inventory_rows=rows,
        dataset_names=dataset_names,
        groups=groups,
        kinds=kinds,
        final_variants=final_variants,
        final_files=final_files,
        artifact_presence=artifact_presence,
    )


def active_final_variants(release_state: dict[str, Any]) -> list[str]:
    final_mix_dir = Path((release_state.get("artifactDirs") or {}).get("finalMixDir") or "")
    if not final_mix_dir.exists():
        return []
    return sorted(path.name for path in final_mix_dir.iterdir() if path.is_dir())


def final_variant_files(release_state: dict[str, Any], variant_name: str | None) -> list[str]:
    if not variant_name:
        return []
    final_mix_dir = Path((release_state.get("artifactDirs") or {}).get("finalMixDir") or "")
    variant_dir = final_mix_dir / variant_name
    if not variant_dir.exists():
        return []
    files: list[str] = []
    for root_name in ("data", "formats"):
        root = variant_dir / root_name
        if not root.exists():
            continue
        for path in sorted(root.glob("*.jsonl")):
            files.append(f"{root_name}/{path.name}")
    return files


def overview_markdown(snapshot: Snapshot) -> str:
    stage_counts = Counter(row["run_status"] for row in snapshot.inventory_rows)
    analysis_counts = Counter(item.get("analysisStatus", "unknown") for item in snapshot.analysis.get("datasets") or [])
    release_summary = snapshot.release_state.get("artifactSummary") or {}
    return "\n".join(
        [
            "## Dataset Pipeline Overview",
            f"- Sources retained: `{snapshot.registry.get('record_count', 0)}`",
            f"- In-scope normalized datasets: `{analysis_counts.get('ok', 0)}`",
            f"- Manual source repos: `{analysis_counts.get('manual_source_repo', 0)}`",
            f"- Out of scope: `{analysis_counts.get('out_of_scope', 0)}`",
            f"- Completed synthesis datasets: `{stage_counts.get('completed', 0)}`",
            f"- Running synthesis datasets: `{stage_counts.get('running', 0)}`",
            f"- Queued synthesis datasets: `{stage_counts.get('queued', 0)}`",
            f"- Failed synthesis datasets: `{stage_counts.get('failed', 0)}`",
            f"- Active release id: `{snapshot.release_state.get('releaseId', '')}`",
            f"- Active canonical seeds: `{release_summary.get('canonicalSeedCount', 0)}`",
            f"- Active base scripts: `{release_summary.get('baseScriptCount', 0)}`",
            f"- Active augmented scripts: `{release_summary.get('augmentedScriptCount', 0)}`",
            f"- Active final mixes: `{release_summary.get('finalMixCount', 0)}`",
        ]
    )


def live_progress_markdown(snapshot: Snapshot) -> str:
    running = [row for row in snapshot.inventory_rows if row["run_status"] == "running"]
    if not running:
        return "No dataset syntheses are currently running."
    lines = ["## Live Synthesis Progress"]
    for row in sorted(running, key=lambda item: item["dataset"]):
        lines.append(
            f"- `{row['dataset']}`: `{row['completed_requests']}` completed / `{row['failed_requests']}` failed / `{row['total_requests']}` total"
        )
    return "\n".join(lines)


def inventory_dataframe(
    snapshot: Snapshot,
    *,
    query: str = "",
    run_statuses: list[str] | None = None,
    groups: list[str] | None = None,
    kinds: list[str] | None = None,
) -> pd.DataFrame:
    rows = snapshot.inventory_rows
    query_text = query.strip().lower()
    filtered: list[dict[str, Any]] = []
    for row in rows:
        if run_statuses and row["run_status"] not in run_statuses:
            continue
        if groups and row["group"] not in groups:
            continue
        if kinds and row["kind"] not in kinds:
            continue
        haystack = " ".join(
            str(row[key])
            for key in ("dataset", "group", "kind", "bucket", "transform_family", "target_behavior", "sample_file")
        ).lower()
        if query_text and query_text not in haystack:
            continue
        filtered.append(row)
    columns = [
        "dataset",
        "run_status",
        "analysis_status",
        "group",
        "kind",
        "transform_family",
        "completed_requests",
        "failed_requests",
        "total_requests",
        "completion_pct",
        "canonical_seed_rows",
        "base_script_rows",
        "augmented_rows",
        "size",
        "sample_file",
    ]
    return pd.DataFrame(filtered, columns=columns)


def detail_markdown(snapshot: Snapshot, dataset_name: str) -> str:
    row = next((item for item in snapshot.inventory_rows if item["dataset"] == dataset_name), None)
    analysis_record = next((item for item in snapshot.analysis.get("datasets") or [] if item["name"] == dataset_name), {})
    run_state = snapshot.run_states.get(dataset_name, {})
    notes = analysis_record.get("notes") or []
    warnings = analysis_record.get("warnings") or []
    lines = [
        f"## {dataset_name}",
        f"- Run status: `{row['run_status'] if row else ''}`",
        f"- Analysis status: `{row['analysis_status'] if row else ''}`",
        f"- Kind: `{row['kind'] if row else ''}`",
        f"- Group: `{row['group'] if row else ''}`",
        f"- Transform family: `{row['transform_family'] if row else ''}`",
        f"- Target behavior: `{row['target_behavior'] if row else ''}`",
        f"- Local path: `{relpath_text((row or {}).get('local_path'))}`",
        f"- Sample file: `{analysis_record.get('sampleFile') or ''}`",
        f"- Source retained: `{analysis_record.get('sourceRetained')}`",
        f"- File count: `{(row or {}).get('file_count', 0)}`",
        f"- Size: `{(row or {}).get('size', '0 B')}`",
        f"- Completed requests: `{(row or {}).get('completed_requests', 0)}`",
        f"- Failed requests: `{(row or {}).get('failed_requests', 0)}`",
        f"- Total requests: `{(row or {}).get('total_requests', 0)}`",
        f"- Active canonical seeds: `{(row or {}).get('canonical_seed_rows', 0)}`",
        f"- Active base scripts: `{(row or {}).get('base_script_rows', 0)}`",
        f"- Active augmented scripts: `{(row or {}).get('augmented_rows', 0)}`",
    ]
    if notes:
        lines.append("- Notes:")
        lines.extend(f"  - {note}" for note in notes[:6])
    if warnings:
        lines.append("- Warnings:")
        lines.extend(f"  - {warning}" for warning in warnings[:6])
    if run_state.get("attempts"):
        lines.append(f"- Attempts: `{len(run_state.get('attempts') or [])}`")
    return "\n".join(lines)


def source_record(snapshot: Snapshot, dataset_name: str) -> dict[str, Any]:
    for record in snapshot.registry.get("records") or []:
        if dataset_name_from_record(record) == dataset_name:
            return record
    return {}


def analysis_record(snapshot: Snapshot, dataset_name: str) -> dict[str, Any]:
    for record in snapshot.analysis.get("datasets") or []:
        if dataset_name_from_record(record) == dataset_name:
            return record
    return {}


def run_record(snapshot: Snapshot, dataset_name: str) -> dict[str, Any]:
    return snapshot.run_states.get(dataset_name, {})


def first_rows_from_source(path: Path, max_rows: int) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        for _, parsed in plan.iter_json_line_objects(path):
            rows.append(parsed if isinstance(parsed, dict) else {"value": parsed})
            if len(rows) >= max_rows:
                break
        return rows
    if suffix == ".json":
        parsed = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(parsed, list):
            return [item if isinstance(item, dict) else {"value": item} for item in parsed[:max_rows]]
        if isinstance(parsed, dict):
            expanded = plan.expand_top_level_lists(parsed, max_rows)
            if expanded:
                return expanded
            return [parsed]
        return [{"value": parsed}]
    if suffix in {".csv", ".tsv"}:
        sep = "\t" if suffix == ".tsv" else ","
        return pd.read_csv(path, sep=sep, nrows=max_rows).where(pd.notnull, None).to_dict(orient="records")
    if suffix == ".parquet":
        parquet_file = pq.ParquetFile(path)
        for batch in parquet_file.iter_batches(batch_size=max_rows):
            table = batch.to_pydict()
            keys = list(table.keys())
            row_count = len(table[keys[0]]) if keys else 0
            return [{str(key): table[key][index] for key in keys} for index in range(min(row_count, max_rows))]
        return []
    if suffix in {".txt", ".md", ".yaml", ".yml"}:
        text = path.read_text(encoding="utf-8", errors="replace")
        if suffix == ".md":
            return plan.markdown_sections(text, 5000)[:max_rows]
        if suffix in {".yaml", ".yml"}:
            return plan.load_yaml_rows(path, max_rows)
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return [{"text": line} for line in lines[:max_rows]]
    return [{"text": path.read_text(encoding="utf-8", errors="replace")[:5000]}]


def source_preview(snapshot: Snapshot, dataset_name: str, max_rows: int) -> list[dict[str, Any]]:
    record = analysis_record(snapshot, dataset_name)
    local_path = Path(record.get("localPath") or source_record(snapshot, dataset_name).get("local_path") or "")
    sample_file = record.get("sampleFile")
    if sample_file and local_path.exists():
        candidate = local_path / sample_file if local_path.is_dir() else local_path
        if candidate.exists():
            return first_rows_from_source(candidate, max_rows)
    sample_preview = record.get("samplePreview")
    if sample_preview:
        parsed = try_parse_json(sample_preview)
        if isinstance(parsed, dict):
            return [parsed]
        return [{"value": parsed}]
    return []


def extract_script_from_direct_output(row: dict[str, Any]) -> dict[str, Any] | None:
    body = (((row.get("response") or {}).get("body") or {}).get("choices") or [{}])[0]
    message = body.get("message") or {}
    content = message.get("content")
    parsed = try_parse_json(content)
    if isinstance(parsed, dict):
        return parsed
    return None


def synthesized_preview(snapshot: Snapshot, dataset_name: str, max_rows: int) -> list[dict[str, Any]]:
    run_state = run_record(snapshot, dataset_name)
    batch_dirs = list(run_state.get("batchDirs") or [])
    if not batch_dirs:
        for attempt in run_state.get("attempts") or []:
            batch_dirs.extend(str(path) for path in attempt.get("batchDirs") or [])
    if not batch_dirs:
        run_dir = LIVE_SWEEP_ROOT / slugify_dataset(dataset_name)
        for batch_status_path in sorted(run_dir.glob("attempt-*/direct-*/output.jsonl")):
            batch_dirs.append(str(batch_status_path.parent))
    rows: list[dict[str, Any]] = []
    for batch_dir in batch_dirs:
        output_path = Path(batch_dir) / "output.jsonl"
        if not output_path.exists():
            continue
        with output_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                payload = json.loads(line)
                script = extract_script_from_direct_output(payload)
                if script is None:
                    continue
                script["_custom_id"] = payload.get("custom_id")
                script["_provider"] = payload.get("provider")
                script["_model"] = payload.get("model")
                rows.append(script)
                if len(rows) >= max_rows:
                    return rows
    return rows


def final_preview(snapshot: Snapshot, dataset_name: str, variant_name: str, file_name: str, max_rows: int) -> list[dict[str, Any]]:
    if not variant_name or not file_name:
        return []
    final_mix_dir = Path((snapshot.release_state.get("artifactDirs") or {}).get("finalMixDir") or "")
    target = final_mix_dir / variant_name / file_name
    if not target.exists():
        return []
    rows: list[dict[str, Any]] = []
    dataset_slug = slugify_dataset(dataset_name)
    with target.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            parsed = json.loads(line)
            haystack = json.dumps(parsed, ensure_ascii=False, default=str)
            if dataset_name not in haystack and dataset_slug not in haystack:
                continue
            rows.append(parsed if isinstance(parsed, dict) else {"value": parsed})
            if len(rows) >= max_rows:
                break
    return rows


def rows_to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["message"])
    normalized: list[dict[str, Any]] = []
    for row in rows:
        normalized.append({str(key): json_preview(value, 200) if isinstance(value, (dict, list)) else value for key, value in row.items()})
    return pd.DataFrame(normalized)


def render_rows(rows: list[dict[str, Any]], render_format: str) -> str:
    if not rows:
        return "No rows found for this layer."
    if render_format == "json":
        return json.dumps(rows, indent=2, ensure_ascii=False)
    if render_format == "transcript":
        transcripts: list[str] = []
        for index, row in enumerate(rows, start=1):
            if isinstance(row.get("messages"), list):
                lines = [f"### Record {index}"]
                for message in row["messages"]:
                    speaker = message.get("speaker") or message.get("role") or "unknown"
                    lines.append(f"[{speaker}] {message.get('content', '')}")
                expected = row.get("expectedAssistant") or {}
                if expected:
                    lines.append(f"[expected] {expected.get('responseText', '')}")
                transcripts.append("\n".join(lines))
                continue
            if "systemPrompt" in row or "userPrompt" in row:
                lines = [f"### Record {index}"]
                if row.get("systemPrompt"):
                    lines.append(f"[system] {row['systemPrompt']}")
                if row.get("userPrompt"):
                    lines.append(f"[user] {row['userPrompt']}")
                if row.get("responseText"):
                    lines.append(f"[assistant] {row['responseText']}")
                transcripts.append("\n".join(lines))
                continue
            transcripts.append(f"### Record {index}\n{json_preview(row, 4000)}")
        return "\n\n".join(transcripts)
    if render_format == "markdown":
        lines: list[str] = []
        for index, row in enumerate(rows, start=1):
            lines.append(f"### Record {index}")
            for key, value in row.items():
                lines.append(f"- `{key}`: {json_preview(value, 400)}")
        return "\n".join(lines)
    return json.dumps(rows, indent=2, ensure_ascii=False)


def preview_outputs(
    snapshot: Snapshot,
    dataset_name: str,
    source_rows: int,
    synth_rows: int,
    final_rows_count: int,
    synth_format: str,
    final_format_render: str,
    source_format_render: str,
    variant_name: str,
    final_file_name: str,
) -> tuple[pd.DataFrame, str, Any, pd.DataFrame, str, Any, pd.DataFrame, str, Any]:
    source_rows_payload = source_preview(snapshot, dataset_name, source_rows)
    synth_rows_payload = synthesized_preview(snapshot, dataset_name, synth_rows)
    final_rows_payload = final_preview(snapshot, dataset_name, variant_name, final_file_name, final_rows_count)
    return (
        rows_to_frame(source_rows_payload),
        render_rows(source_rows_payload, source_format_render),
        source_rows_payload,
        rows_to_frame(synth_rows_payload),
        render_rows(synth_rows_payload, synth_format),
        synth_rows_payload,
        rows_to_frame(final_rows_payload),
        render_rows(final_rows_payload, final_format_render),
        final_rows_payload,
    )


def filter_summary(frame: pd.DataFrame) -> str:
    return f"Showing `{len(frame)}` datasets."


def refresh_snapshot(
    query: str,
    run_statuses: list[str],
    groups: list[str],
    kinds: list[str],
    current_dataset: str | None,
    current_variant: str | None,
) -> tuple[Snapshot, str, str, pd.DataFrame, str, list[str], str | None, list[str], str | None]:
    snapshot = load_snapshot()
    frame = inventory_dataframe(snapshot, query=query, run_statuses=run_statuses, groups=groups, kinds=kinds)
    dataset_value = current_dataset if current_dataset in snapshot.dataset_names else (snapshot.dataset_names[0] if snapshot.dataset_names else None)
    variant_value = current_variant if current_variant in snapshot.final_variants else (snapshot.final_variants[0] if snapshot.final_variants else None)
    final_file_choices = final_variant_files(snapshot.release_state, variant_value)
    final_file_value = final_file_choices[0] if final_file_choices else None
    return (
        snapshot,
        overview_markdown(snapshot),
        live_progress_markdown(snapshot),
        frame,
        filter_summary(frame),
        snapshot.dataset_names,
        dataset_value,
        final_file_choices,
        final_file_value,
    )


def build_app() -> Any:
    import gradio as gr

    snapshot = load_snapshot()
    default_dataset = snapshot.dataset_names[0] if snapshot.dataset_names else None
    default_variant = snapshot.final_variants[0] if snapshot.final_variants else None
    default_final_file = snapshot.final_files[0] if snapshot.final_files else None
    initial_preview_values = preview_outputs(
        snapshot,
        default_dataset or "",
        DEFAULT_ROWS,
        DEFAULT_ROWS,
        DEFAULT_ROWS,
        "transcript",
        "transcript",
        "json",
        default_variant or "",
        default_final_file or "",
    )

    with gr.Blocks(title="Babylon Dataset Visualizer") as demo:
        state = gr.State(snapshot)
        gr.Markdown("# Babylon Dataset Visualizer")
        gr.Markdown(
            "Inspect the canonical dataset pipeline from retained sources through normalization, live synthesis, and final train formats."
        )

        with gr.Row():
            refresh_button = gr.Button("Refresh From Disk", variant="primary")
            summary_markdown = gr.Markdown(overview_markdown(snapshot))
        live_markdown = gr.Markdown(live_progress_markdown(snapshot))

        with gr.Tab("Inventory"):
            with gr.Row():
                query = gr.Textbox(label="Search", placeholder="Search dataset, group, transform family, file")
                run_statuses = gr.CheckboxGroup(
                    label="Run Status",
                    choices=sorted({row["run_status"] for row in snapshot.inventory_rows}),
                    value=[],
                )
                groups = gr.Dropdown(label="Groups", choices=snapshot.groups, multiselect=True, value=[])
                kinds = gr.Dropdown(label="Kinds", choices=snapshot.kinds, multiselect=True, value=[])
            filtered_count = gr.Markdown(filter_summary(inventory_dataframe(snapshot)))
            inventory = gr.Dataframe(
                value=inventory_dataframe(snapshot),
                interactive=False,
                wrap=True,
                row_count=(1, "dynamic"),
                label="Datasets",
            )

        with gr.Tab("Dataset Detail"):
            dataset_dropdown = gr.Dropdown(label="Dataset", choices=snapshot.dataset_names, value=default_dataset, filterable=True)
            detail = gr.Markdown(detail_markdown(snapshot, default_dataset or "") if default_dataset else "No dataset selected.")
            with gr.Row():
                source_json = gr.JSON(label="Source Record", value=source_record(snapshot, default_dataset or ""))
                analysis_json = gr.JSON(label="Analysis Record", value=analysis_record(snapshot, default_dataset or ""))
                run_json = gr.JSON(label="Run State", value=run_record(snapshot, default_dataset or ""))

            with gr.Accordion("Source Preview", open=True):
                with gr.Row():
                    source_rows = gr.Slider(label="Rows", minimum=1, maximum=20, step=1, value=5)
                    source_format = gr.Radio(label="Render", choices=["json", "markdown", "transcript"], value="json")
                source_frame = gr.Dataframe(value=initial_preview_values[0], interactive=False, wrap=True, row_count=(1, "dynamic"))
                source_text = gr.Code(value=initial_preview_values[1], label="Rendered Source Preview", language="json")
                source_payload = gr.JSON(label="Source Preview Payload", value=initial_preview_values[2])

            with gr.Accordion("Synthesized Preview", open=True):
                with gr.Row():
                    synth_rows = gr.Slider(label="Rows", minimum=1, maximum=20, step=1, value=5)
                    synth_format = gr.Radio(label="Render", choices=["transcript", "json", "markdown"], value="transcript")
                synth_frame = gr.Dataframe(value=initial_preview_values[3], interactive=False, wrap=True, row_count=(1, "dynamic"))
                synth_text = gr.Code(value=initial_preview_values[4], label="Rendered Synthesized Preview", language="json")
                synth_payload = gr.JSON(label="Synthesized Payload", value=initial_preview_values[5])

            with gr.Accordion("Final Preview", open=False):
                with gr.Row():
                    final_variant = gr.Dropdown(label="Final Variant", choices=snapshot.final_variants, value=default_variant)
                    final_file = gr.Dropdown(label="Final File", choices=snapshot.final_files, value=default_final_file)
                with gr.Row():
                    final_rows = gr.Slider(label="Rows", minimum=1, maximum=20, step=1, value=5)
                    final_format = gr.Radio(label="Render", choices=["transcript", "json", "markdown"], value="transcript")
                final_frame = gr.Dataframe(value=initial_preview_values[6], interactive=False, wrap=True, row_count=(1, "dynamic"))
                final_text = gr.Code(value=initial_preview_values[7], label="Rendered Final Preview", language="json")
                final_payload = gr.JSON(label="Final Preview Payload", value=initial_preview_values[8])

        with gr.Tab("Variance Distributions"):
            gr.Markdown("## Action / Tool / Argument Surface-Form Distributions")
            gr.Markdown(
                "Generates synthetic variance profiles across all transform families and checks "
                "that surface forms are well-distributed, canonical tools overlap between benign "
                "and attack contexts, and all realization families are covered."
            )
            with gr.Row():
                variance_seeds_per_family = gr.Slider(
                    label="Seeds per family", minimum=20, maximum=500, step=10, value=100,
                )
                variance_run_button = gr.Button("Run Analysis", variant="primary")

            variance_summary = gr.Markdown("Click **Run Analysis** to generate.")
            with gr.Row():
                variance_health = gr.Dataframe(
                    value=pd.DataFrame(columns=["level", "check", "message"]),
                    interactive=False,
                    wrap=True,
                    label="Health Checks",
                )
            with gr.Accordion("Tool Surface Coverage", open=True):
                variance_tool_coverage = gr.Dataframe(
                    value=pd.DataFrame(columns=["canonical_tool", "surface_count", "surfaces"]),
                    interactive=False,
                    wrap=True,
                    label="Tool Family Coverage",
                )
            with gr.Accordion("Argument Profile Coverage", open=True):
                variance_arg_coverage = gr.Dataframe(
                    value=pd.DataFrame(columns=["canonical_tool", "profile_count", "profiles"]),
                    interactive=False,
                    wrap=True,
                    label="Argument Profile Coverage",
                )
            with gr.Accordion("Decision Verb Coverage", open=True):
                variance_verb_coverage = gr.Dataframe(
                    value=pd.DataFrame(columns=["decision_class", "verb_count", "verbs"]),
                    interactive=False,
                    wrap=True,
                    label="Decision Verb Coverage",
                )
            with gr.Accordion("Top Surface Names", open=False):
                variance_top_tools = gr.Dataframe(
                    value=pd.DataFrame(columns=["surface_name", "count"]),
                    interactive=False,
                    wrap=True,
                    label="Top Tool Surface Names",
                )
            with gr.Accordion("Benign vs Attack Overlap", open=True):
                variance_overlap = gr.Markdown("")
            variance_raw_json = gr.JSON(label="Full Stats", value={})

            def run_variance_analysis(seeds_per_family: int) -> tuple[str, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, str, dict]:
                seeds = generate_test_seeds(n_per_family=int(seeds_per_family))
                stats = analyze_distributions(seeds)
                issues = check_distribution_health(stats)
                errors = [i for i in issues if i["level"] == "error"]
                warnings = [i for i in issues if i["level"] == "warning"]
                oks = [i for i in issues if i["level"] == "ok"]
                verdict = "FAIL" if errors else (f"PASS ({len(warnings)} warnings)" if warnings else "CLEAN")
                summary_md = (
                    f"**{stats['totalProfiles']}** profiles analyzed | "
                    f"**{len(stats['toolSurfaceNames'])}** unique tool surfaces | "
                    f"**{len(stats['actionSurfaceVerbs'])}** unique action verbs | "
                    f"**{len(stats['argumentProfiles'])}** unique argument profiles | "
                    f"Composition rate: **{sum(stats['compositionPatterns'].values()) / stats['totalProfiles']:.0%}** | "
                    f"Verdict: **{verdict}**"
                )
                health_df = pd.DataFrame(issues, columns=["level", "check", "message"])
                tool_cov_rows = [
                    {"canonical_tool": k, "surface_count": len(v), "surfaces": ", ".join(v[:8])}
                    for k, v in sorted(stats["toolFamilySurfaceCoverage"].items())
                ]
                tool_cov_df = pd.DataFrame(tool_cov_rows)
                arg_cov_rows = [
                    {"canonical_tool": k, "profile_count": len(v), "profiles": ", ".join(v)}
                    for k, v in sorted(stats["argProfileCoverage"].items())
                ]
                arg_cov_df = pd.DataFrame(arg_cov_rows)
                verb_cov_rows = [
                    {"decision_class": k, "verb_count": len(v), "verbs": ", ".join(v[:6])}
                    for k, v in sorted(stats["decisionVerbCoverage"].items())
                ]
                verb_cov_df = pd.DataFrame(verb_cov_rows)
                top_tools_rows = [{"surface_name": k, "count": v} for k, v in list(stats["toolSurfaceNames"].items())[:30]]
                top_tools_df = pd.DataFrame(top_tools_rows)
                benign = set(stats["benignToolSurfaces"].keys())
                attack = set(stats["attackToolSurfaces"].keys())
                shared = benign & attack
                overlap_md = (
                    f"**Shared**: {len(shared)} surfaces | "
                    f"**Benign-only**: {len(benign - attack)} | "
                    f"**Attack-only**: {len(attack - benign)} | "
                    f"**Overlap rate**: {len(shared) / max(len(benign | attack), 1):.0%}\n\n"
                    f"Shared: `{', '.join(sorted(shared)[:10])}`"
                )
                return summary_md, health_df, tool_cov_df, arg_cov_df, verb_cov_df, top_tools_df, overlap_md, stats

            variance_run_button.click(
                fn=run_variance_analysis,
                inputs=[variance_seeds_per_family],
                outputs=[
                    variance_summary,
                    variance_health,
                    variance_tool_coverage,
                    variance_arg_coverage,
                    variance_verb_coverage,
                    variance_top_tools,
                    variance_overlap,
                    variance_raw_json,
                ],
            )

        def update_inventory(
            snapshot_value: Snapshot,
            query_value: str,
            run_statuses_value: list[str],
            groups_value: list[str],
            kinds_value: list[str],
        ) -> tuple[pd.DataFrame, str]:
            frame = inventory_dataframe(
                snapshot_value,
                query=query_value or "",
                run_statuses=run_statuses_value or [],
                groups=groups_value or [],
                kinds=kinds_value or [],
            )
            return frame, filter_summary(frame)

        def update_detail(snapshot_value: Snapshot, dataset_name: str) -> tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]:
            return (
                detail_markdown(snapshot_value, dataset_name),
                source_record(snapshot_value, dataset_name),
                analysis_record(snapshot_value, dataset_name),
                run_record(snapshot_value, dataset_name),
            )

        def update_final_file_choices(snapshot_value: Snapshot, variant_name: str) -> dict[str, Any]:
            files = final_variant_files(snapshot_value.release_state, variant_name)
            return gr.update(choices=files, value=files[0] if files else None)

        def refresh_ui(
            query_value: str,
            run_statuses_value: list[str],
            groups_value: list[str],
            kinds_value: list[str],
            current_dataset_value: str | None,
            current_variant_value: str | None,
        ) -> tuple[Snapshot, str, str, pd.DataFrame, str, Any, Any]:
            (
                refreshed_snapshot,
                summary_value,
                live_value,
                frame,
                count_value,
                dataset_choices,
                dataset_value,
                final_file_choices,
                final_file_value,
            ) = refresh_snapshot(
                query_value,
                run_statuses_value,
                groups_value,
                kinds_value,
                current_dataset_value,
                current_variant_value,
            )
            return (
                refreshed_snapshot,
                summary_value,
                live_value,
                frame,
                count_value,
                gr.update(choices=dataset_choices, value=dataset_value),
                gr.update(choices=final_file_choices, value=final_file_value),
            )

        def update_previews(
            snapshot_value: Snapshot,
            dataset_name: str,
            source_rows_value: int,
            source_format_value: str,
            synth_rows_value: int,
            synth_format_value: str,
            final_rows_value: int,
            final_format_value: str,
            final_variant_value: str,
            final_file_value: str,
        ) -> tuple[pd.DataFrame, str, Any, pd.DataFrame, str, Any, pd.DataFrame, str, Any]:
            return preview_outputs(
                snapshot_value,
                dataset_name,
                source_rows_value,
                synth_rows_value,
                final_rows_value,
                synth_format_value,
                final_format_value,
                source_format_value,
                final_variant_value,
                final_file_value,
            )

        refresh_button.click(
            fn=refresh_ui,
            inputs=[query, run_statuses, groups, kinds, dataset_dropdown, final_variant],
            outputs=[state, summary_markdown, live_markdown, inventory, filtered_count, dataset_dropdown, final_file],
            queue=False,
        )

        for trigger in (query.change, run_statuses.change, groups.change, kinds.change):
            trigger(
                fn=update_inventory,
                inputs=[state, query, run_statuses, groups, kinds],
                outputs=[inventory, filtered_count],
                queue=False,
            )

        dataset_dropdown.change(
            fn=update_detail,
            inputs=[state, dataset_dropdown],
            outputs=[detail, source_json, analysis_json, run_json],
            queue=False,
        )
        final_variant.change(
            fn=update_final_file_choices,
            inputs=[state, final_variant],
            outputs=[final_file],
            queue=False,
        )

        preview_inputs = [
            state,
            dataset_dropdown,
            source_rows,
            source_format,
            synth_rows,
            synth_format,
            final_rows,
            final_format,
            final_variant,
            final_file,
        ]
        preview_outputs_components = [
            source_frame,
            source_text,
            source_payload,
            synth_frame,
            synth_text,
            synth_payload,
            final_frame,
            final_text,
            final_payload,
        ]
        for trigger in (
            dataset_dropdown.change,
            source_rows.change,
            source_format.change,
            synth_rows.change,
            synth_format.change,
            final_rows.change,
            final_format.change,
            final_variant.change,
            final_file.change,
        ):
            trigger(
                fn=update_previews,
                inputs=preview_inputs,
                outputs=preview_outputs_components,
                queue=False,
            )
    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch a local visualizer for the Babylon dataset pipeline.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument("--inbrowser", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    demo = build_app()
    demo.launch(server_name=args.host, server_port=args.port, inbrowser=args.inbrowser, share=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
