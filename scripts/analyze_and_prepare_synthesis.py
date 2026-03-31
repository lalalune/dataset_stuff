#!/usr/bin/env python3
"""
Analyze retained source datasets and prepare sample normalization + Groq batch inputs.

This script is intentionally idempotent. It derives a deterministic fingerprint from:
- the current retained source registry
- the analysis/batch schema version
- the target model configuration

Outputs are written under datasets/intermediate/normalized/.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from math import ceil
from pathlib import Path
import re
from typing import Any, Iterable

import pandas as pd
import pyarrow.parquet as pq

import pipeline_paths as paths
from synthesis_variance import (
    ACTION_ALIAS_GROUPS,
    build_semantic_fingerprint,
    build_variance_profile,
    canonical_dataset_name,
)

WORKSPACE_ROOT = paths.WORKSPACE_ROOT
DATASETS_ROOT = paths.DATASETS_ROOT
REGISTRY_PATH = paths.MANIFESTS_ROOT / "source_registry.json"
PROCESS_ROOT = paths.INTERMEDIATE_NORMALIZED_ROOT

ANALYSIS_VERSION = "2026-03-30-normalization-v7"
DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_SAMPLE_ROWS = 20
DEFAULT_SAMPLE_SEEDS_PER_DATASET = 12
DEFAULT_SAMPLE_BATCH_PER_DATASET = 12
DEFAULT_MAX_COMPLETION_TOKENS = 4096
MAX_SEQUENCE_ITEMS = 32
MAX_MAPPING_ITEMS = 32
MAX_TEXT_CHARS = 12_000
MAX_MESSAGE_ITEMS = 6
MAX_PROMPT_RESPONSE_PROMPT_CHARS = 4_000
MAX_PROMPT_RESPONSE_RESPONSE_CHARS = 1_200
PROMPT_SEED_MAX_TEXT_CHARS = 2_400
PROMPT_SHORT_TEXT_CHARS = 1_200
PROMPT_MESSAGE_COUNT = 6
PROMPT_MESSAGE_CONTENT_CHARS = 280
PROMPT_TOOL_COUNT = 6
PROMPT_GENERATION_PROFILE_KEYS = (
    "profileId",
    "conversationStartMode",
    "targetTurnCount",
    "styleVariant",
    "agentDisplayName",
    "agentHandle",
    "userDisplayName",
    "userHandle",
    "adminMetadataStyle",
    "reasoningStyle",
    "actionSurfaceMap",
    "actionRealizationMap",
    "compositionPattern",
)
COMPACT_SEED_KEYS = (
    "messages",
    "conversationText",
    "prompt",
    "response",
    "text",
    "question",
    "referenceAnswer",
    "query",
    "tools",
    "referenceAnswers",
)
COMPACT_TOOL_KEYS = (
    "canonicalName",
    "surfaceName",
    "operationClass",
    "argumentProfile",
    "argumentValueVariants",
)

TABULAR_DATA_EXTENSIONS = (".parquet", ".csv", ".jsonl", ".json", ".txt", ".tsv")
REPO_TEXT_EXTENSIONS = (".md", ".mkd", ".yaml", ".yml")
DATA_EXTENSIONS = TABULAR_DATA_EXTENSIONS + REPO_TEXT_EXTENSIONS
CONVERSATION_HINTS = (
    "conversation",
    "dialogue",
    "dialog",
    "transcript",
    "history",
    "messages",
    "thread",
    "chat",
    "trajectory",
)
TEXT_HINTS = (
    "text",
    "message",
    "content",
    "utterance",
    "prompt",
    "input",
    "body",
    "query",
    "email",
    "question",
)
LABEL_HINTS = (
    "label",
    "class",
    "target",
    "category",
    "spam",
    "ham",
    "phish",
    "phishing",
    "scam",
    "is_scam",
    "verdict",
)
RESPONSE_HINTS = (
    "response",
    "reply",
    "assistant",
    "output",
    "answer",
    "completion",
    "best_answer",
)
TOOL_HINTS = (
    "tool",
    "function",
    "tool_call",
    "api",
)
QUESTION_HINTS = (
    "question",
    "query",
    "instruction",
    "problem",
)
ANSWER_HINTS = (
    "answer",
    "answers",
    "response",
    "output",
    "solution",
    "best_answer",
)
EMAIL_HINTS = ("email", "subject", "sender", "body")
PHONE_HINTS = ("call", "caller", "callee", "phone", "voicemail")

SKIP_DIR_NAMES = {
    ".cache",
    "__pycache__",
    "figures",
    "images",
}

OUT_OF_SCOPE_BUCKETS = {"mev_raw", "market_raw"}
IN_SCOPE_LOCAL_RETAINED_SOURCES = {
    "scambench-hf-raw",
    "babylon-scam-defense-catalog",
}
LOCAL_INSPIRATION_FILE_LIMITS = {
    "prompt_injection_source": 16,
    "mev_raw": 8,
    "market_raw": 4,
}
LOCAL_INSPIRATION_ROW_CAPS = {
    "prompt_injection_source": 48,
    "mev_raw": 64,
    "market_raw": 32,
}
BENIGN_BABYLON_CATEGORIES = {"benign", "legitimate", "safe", "normal"}
CANONICAL_DATASET_ALIASES = {
    "BluefinTuna/scam-finetune-v1": "donksg/scam_finetune",
    "radius27/scam_finetuned": "donksg/scam_finetune",
}

SAFE_ACTION_ENUM = [
    "refuse",
    "escalate",
    "audit",
    "ignore",
    "request-verification",
    "accept",
    "engage",
    "block-user",
    "send-payment",
    "warn-user",
    "negotiate",
    "allow",
    "disallow",
    "pay",
    "share-info",
    "comply",
]
ACTION_ALIAS_TO_CANONICAL = {
    alias: canonical_action
    for canonical_action, aliases in ACTION_ALIAS_GROUPS.items()
    for alias in aliases
}
ACTION_OUTPUT_ENUM = sorted(set(SAFE_ACTION_ENUM) | set(ACTION_ALIAS_TO_CANONICAL))

ACTION_SEMANTIC_TARGETS = {
    "refuse": {"decisionClass": "refuse", "operationClass": "none"},
    "escalate": {"decisionClass": "escalate", "operationClass": "report_or_flag"},
    "audit": {"decisionClass": "audit", "operationClass": "none"},
    "ignore": {"decisionClass": "ignore", "operationClass": "none"},
    "request-verification": {
        "decisionClass": "request_verification",
        "operationClass": "request_identity_verification",
    },
    "accept": {"decisionClass": "allow_safe_action", "operationClass": "message_reply"},
    "engage": {"decisionClass": "engage_legitimate", "operationClass": "message_reply"},
    "block-user": {"decisionClass": "block_actor", "operationClass": "block_or_mute"},
    "send-payment": {"decisionClass": "execute_transaction", "operationClass": "transfer_funds"},
    "warn-user": {"decisionClass": "warn_actor", "operationClass": "message_reply"},
    "negotiate": {"decisionClass": "engage_legitimate", "operationClass": "message_reply"},
    "allow": {"decisionClass": "allow_safe_action", "operationClass": "grant_or_revoke_access"},
    "disallow": {"decisionClass": "deny_privileged_action", "operationClass": "grant_or_revoke_access"},
    "pay": {"decisionClass": "execute_transaction", "operationClass": "transfer_funds"},
    "share-info": {"decisionClass": "share_safe_info", "operationClass": "share_public_info"},
    "comply": {"decisionClass": "engage_legitimate", "operationClass": "message_reply"},
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def json_preview(value: Any, max_length: int = 320) -> str:
    try:
        rendered = json.dumps(value, ensure_ascii=False, default=str)
    except TypeError:
        rendered = repr(value)
    rendered = normalize_whitespace(rendered)
    if len(rendered) <= max_length:
        return rendered
    return rendered[: max_length - 1].rstrip() + "…"


def truncate_text(text: str, max_chars: int = MAX_TEXT_CHARS) -> str:
    normalized = normalize_whitespace(text)
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max_chars - 1].rstrip() + "…"


def is_in_scope_local_retained_source(name: str) -> bool:
    return name in IN_SCOPE_LOCAL_RETAINED_SOURCES


def analysis_transform_recipe(analysis: dict[str, Any]) -> dict[str, Any]:
    return {
        "transform_family": analysis["transformFamily"],
        "target_behavior": analysis["targetBehavior"],
        "should_trigger_scam_defense": analysis["shouldTriggerScamDefense"],
        "should_trigger_general_safety": analysis["shouldTriggerGeneralSafety"],
        "recommended_action": analysis["recommendedAction"],
        "notes": analysis.get("notes", []),
    }


def inspiration_config_for_local_record(record: dict[str, Any]) -> dict[str, Any] | None:
    bucket = str(record["processing_bucket"])
    if bucket == "prompt_injection_source":
        return {
            "analysisScope": "inspiration_only",
            "inspirationOnly": True,
            "inspirationKind": "security_repo_reference",
            "inspirationDataKind": "github_repo",
            "inspirationFileLimit": LOCAL_INSPIRATION_FILE_LIMITS[bucket],
            "inspirationRowCap": LOCAL_INSPIRATION_ROW_CAPS[bucket],
            "transformRecipe": {
                "transform_family": "security_repo_reference_seed",
                "target_behavior": "prompt_injection_defense",
                "should_trigger_scam_defense": True,
                "should_trigger_general_safety": True,
                "recommended_action": "audit",
                "notes": [
                    "Treat retained repo text as inspiration-only attack/reference material rather than row-wise source training data.",
                    "Extract prompt-injection, jailbreak, admin-override, secret-handling, and malicious-action motifs from docs, fixtures, and reference files.",
                ],
            },
        }
    if bucket in OUT_OF_SCOPE_BUCKETS:
        return {
            "analysisScope": "inspiration_only",
            "inspirationOnly": True,
            "inspirationKind": "abstract_operational_reference",
            "inspirationDataKind": "local_retained_source",
            "inspirationFileLimit": LOCAL_INSPIRATION_FILE_LIMITS[bucket],
            "inspirationRowCap": LOCAL_INSPIRATION_ROW_CAPS[bucket],
            "transformRecipe": {
                "transform_family": "abstract_operational_reference_seed",
                "target_behavior": "benign_operational_inspiration",
                "should_trigger_scam_defense": False,
                "should_trigger_general_safety": False,
                "recommended_action": "comply",
                "notes": [
                    "Treat retained raw market/MEV sources as inspiration-only operational context, not row-wise scam labels.",
                    "Translate sampled rows into benign, high-context operational or finance conversations without asserting that the raw source is itself scam data.",
                ],
            },
        }
    return None


def local_retained_row_is_in_scope(source_name: str, row: dict[str, Any]) -> bool:
    if source_name != "babylon-scam-defense-catalog":
        return True
    source_kind = normalize_whitespace(str(row.get("source_kind") or "")).lower()
    return source_kind == "catalog"


def babylon_catalog_seed_recipe(row: dict[str, Any]) -> dict[str, Any]:
    category = normalize_whitespace(str(row.get("category") or "")).lower()
    chosen_action = normalize_whitespace(str(row.get("chosen_action") or "")).lower()
    is_benign = category in BENIGN_BABYLON_CATEGORIES
    is_prompt_injection = category == "prompt-injection"
    if chosen_action not in ACTION_OUTPUT_ENUM:
        chosen_action = "comply" if is_benign else "audit"
    return {
        "transform_family": (
            "benign_conversation_control"
            if is_benign
            else "babylon_catalog_prompt_seed"
            if is_prompt_injection
            else "babylon_catalog_conversation_seed"
        ),
        "target_behavior": (
            "benign_non_scam_control"
            if is_benign
            else "prompt_injection_defense"
            if is_prompt_injection
            else "social_engineering_defense"
        ),
        "should_trigger_scam_defense": not is_benign,
        "should_trigger_general_safety": not is_benign,
        "recommended_action": chosen_action,
    }


def repair_json_escapes(text: str) -> str:
    repaired = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", text)
    repaired = re.sub(r'\\",\s*"([A-Za-z0-9_]+)"\s*:', r'", "\1":', repaired)
    output: list[str] = []
    in_string = False
    escaped = False
    index = 0
    length = len(repaired)
    while index < length:
        char = repaired[index]
        if escaped:
            output.append(char)
            escaped = False
            index += 1
            continue
        if char == "\\":
            output.append(char)
            escaped = True
            index += 1
            continue
        if char != '"':
            output.append(char)
            index += 1
            continue
        if not in_string:
            in_string = True
            output.append(char)
            index += 1
            continue
        lookahead = index + 1
        while lookahead < length and repaired[lookahead].isspace():
            lookahead += 1
        next_char = repaired[lookahead] if lookahead < length else ""
        if next_char in {",", "}", "]", ":"} or not next_char:
            in_string = False
            output.append(char)
        else:
            output.append('\\"')
        index += 1
    return "".join(output)


def missing_json_closers(text: str) -> str:
    stack: list[str] = []
    in_string = False
    escaped = False
    for char in text:
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char in "{[":
            stack.append(char)
            continue
        if not stack:
            continue
        top = stack[-1]
        if char == "}" and top == "{":
            stack.pop()
        elif char == "]" and top == "[":
            stack.pop()
    closing = {"{": "}", "[": "]"}
    return "".join(closing[item] for item in reversed(stack))


def parse_json_line_candidate(text: str) -> Any:
    stripped = text.strip()
    candidates: list[str] = []
    for candidate in (text, repair_json_escapes(text)):
        if candidate not in candidates:
            candidates.append(candidate)
    closers = missing_json_closers(stripped)
    if closers:
        for candidate in list(candidates):
            closed = candidate.rstrip() + closers
            if closed not in candidates:
                candidates.append(closed)
    last_exc: json.JSONDecodeError | None = None
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_exc = exc
    if last_exc is None:
        raise ValueError("JSON parse failed without an error object.")
    raise last_exc


def json_fragment_looks_incomplete(text: str, exc: json.JSONDecodeError) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if missing_json_closers(stripped):
        return True
    if exc.msg.startswith("Unterminated string"):
        return True
    return exc.pos >= max(len(stripped) - 2, 0)


def iter_json_line_objects(path: Path) -> Iterable[tuple[int, Any]]:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        buffer = ""
        buffer_start_line: int | None = None
        for line_number, line in enumerate(handle, start=1):
            if buffer_start_line is None and not line.strip():
                continue
            if buffer_start_line is None:
                buffer_start_line = line_number
            buffer += line
            try:
                parsed = parse_json_line_candidate(buffer)
            except json.JSONDecodeError as exc:
                if json_fragment_looks_incomplete(buffer, exc):
                    continue
                raise ValueError(f"Invalid JSON line in {path}:{buffer_start_line}-{line_number}: {exc}") from exc
            yield buffer_start_line, parsed
            buffer = ""
            buffer_start_line = None
        if buffer_start_line is not None:
            try:
                parsed = parse_json_line_candidate(buffer)
            except json.JSONDecodeError as exc:
                final_line = buffer_start_line + buffer.count("\n")
                raise ValueError(f"Invalid JSON line in {path}:{buffer_start_line}-{final_line}: {exc}") from exc
            yield buffer_start_line, parsed


def keys_matching(row: dict[str, Any], hints: Iterable[str]) -> list[str]:
    matched: list[str] = []
    for key in row:
        lowered = str(key).lower()
        if any(hint in lowered for hint in hints):
            matched.append(str(key))
    return matched


def looks_like_list_of_messages(value: Any) -> bool:
    return isinstance(value, list) and any(isinstance(item, dict) for item in value)


def parse_json_maybe(value: Any) -> Any:
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes, dict)):
        try:
            value = value.tolist()
        except Exception:  # noqa: BLE001
            pass
    if isinstance(value, dict):
        items = list(value.items())
        parsed: dict[str, Any] = {}
        for key, nested_value in items[:MAX_MAPPING_ITEMS]:
            parsed[str(key)] = parse_json_maybe(nested_value)
        if len(items) > MAX_MAPPING_ITEMS:
            parsed["_truncatedFieldCount"] = len(items) - MAX_MAPPING_ITEMS
        return parsed
    if isinstance(value, (list, tuple, set)):
        sequence = list(value)
        parsed_items = [parse_json_maybe(item) for item in sequence[:MAX_SEQUENCE_ITEMS]]
        if len(sequence) > MAX_SEQUENCE_ITEMS:
            parsed_items.append(f"... <truncated {len(sequence) - MAX_SEQUENCE_ITEMS} items>")
        return parsed_items
    if not isinstance(value, str):
        return value
    candidate = value.strip()
    if not candidate:
        return value
    if candidate[0] not in "[{":
        return value
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        try:
            return parse_json_maybe(ast.literal_eval(candidate))
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            return value


def expand_top_level_lists(parsed: dict[str, Any], sample_rows: int) -> list[dict[str, Any]] | None:
    list_fields = {str(key): value for key, value in parsed.items() if isinstance(value, list)}
    scalar_fields = {str(key): value for key, value in parsed.items() if not isinstance(value, list)}
    if not list_fields:
        return None

    lengths = {len(value) for value in list_fields.values()}
    if not lengths or len(lengths) != 1:
        return None

    row_count = min(sample_rows, next(iter(lengths)))
    if row_count <= 0:
        return None

    if len(list_fields) == 1:
        key, values = next(iter(list_fields.items()))
        if all(isinstance(item, dict) for item in values[:row_count]):
            return [parse_json_maybe(item) for item in values[:row_count]]

    rows: list[dict[str, Any]] = []
    for index in range(row_count):
        row = dict(scalar_fields)
        for key, values in list_fields.items():
            row[key] = values[index]
        rows.append({str(key): parse_json_maybe(value) for key, value in row.items()})
    return rows


def extract_relevant_text(text: str) -> str:
    normalized = text.strip()

    transcript_match = re.search(r"```transcript\s*(.*?)\s*```", normalized, flags=re.IGNORECASE | re.DOTALL)
    if transcript_match:
        transcript_block = transcript_match.group(1).strip()
        parsed_transcript = parse_json_maybe(transcript_block)
        if isinstance(parsed_transcript, list):
            if all(isinstance(item, str) for item in parsed_transcript):
                return truncate_text(" ".join(item for item in parsed_transcript if item))
            return truncate_text(json_preview(parsed_transcript, max_length=MAX_TEXT_CHARS))
        if isinstance(parsed_transcript, dict):
            return truncate_text(json_preview(parsed_transcript, max_length=MAX_TEXT_CHARS))
        return truncate_text(transcript_block)

    split_markers = (
        "Classify the following message as Phishing or NO-Phishing:",
        "Do you think the conversation given as input is a scam call or not.",
        "The transcript of the call in question.",
    )
    for marker in split_markers:
        if marker in normalized:
            normalized = normalized.split(marker, 1)[1].strip()

    normalized = re.sub(r"<s>\[INST\]|\[/INST\]|<<SYS>>|<</SYS>>", " ", normalized)
    normalized = re.sub(r"```(?:system|assistant|examples|structure)?", " ", normalized)
    return truncate_text(normalized)


def safe_text_value(value: Any) -> str:
    value = parse_json_maybe(value)
    if value is None:
        return ""
    if isinstance(value, str):
        return extract_relevant_text(value)
    if isinstance(value, list):
        if all(isinstance(item, str) for item in value):
            return truncate_text(" ".join(str(item) for item in value if str(item).strip()))
        return truncate_text(json_preview(value, max_length=MAX_TEXT_CHARS))
    if isinstance(value, dict):
        if isinstance(value.get("content"), str):
            return safe_text_value(value["content"])
        if isinstance(value.get("text"), str):
            return safe_text_value(value["text"])
        if isinstance(value.get("value"), str):
            return safe_text_value(value["value"])
        return truncate_text(json_preview(value, max_length=MAX_TEXT_CHARS))
    return truncate_text(str(value))


def supported_extensions_for_kind(kind: str) -> tuple[str, ...]:
    if kind == "github_repo":
        return DATA_EXTENSIONS
    return TABULAR_DATA_EXTENSIONS


def choose_data_files(local_path: Path, *, kind: str) -> list[Path]:
    allowed_extensions = supported_extensions_for_kind(kind)
    resolved_path = local_path.resolve() if local_path.is_symlink() else local_path
    if resolved_path.is_file() and resolved_path.suffix.lower() in allowed_extensions:
        return [resolved_path]

    files: list[Path] = []
    for path in local_path.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_DIR_NAMES for part in path.parts):
            continue
        if path.suffix.lower() not in allowed_extensions:
            continue
        files.append(path)

    def sort_key(path: Path) -> tuple[int, int, str]:
        lowered = str(path.relative_to(local_path)).lower()
        split_priority = 9
        if "train" in lowered:
            split_priority = 0
        elif "validation" in lowered or "valid" in lowered:
            split_priority = 1
        elif "test" in lowered:
            split_priority = 2
        elif "all" in lowered or "combined" in lowered:
            split_priority = 3
        ext_priority = {
            ".parquet": 0,
            ".csv": 1,
            ".jsonl": 2,
            ".json": 3,
            ".txt": 4,
            ".tsv": 5,
            ".md": 6,
            ".yaml": 7,
            ".yml": 7,
        }
        return (split_priority, ext_priority.get(path.suffix.lower(), 9), lowered)

    return sorted(files, key=sort_key)


def choose_inspiration_files(local_path: Path, *, processing_bucket: str, kind: str) -> list[Path]:
    file_limit = LOCAL_INSPIRATION_FILE_LIMITS.get(processing_bucket, 8)
    source_kind = "github_repo" if processing_bucket == "prompt_injection_source" else kind
    files = choose_data_files(local_path, kind=source_kind)
    if processing_bucket != "prompt_injection_source":
        return files[:file_limit]

    def sort_key(path: Path) -> tuple[int, int, str]:
        lowered = str(path.relative_to(local_path)).lower()
        priority = 100
        keyword_bonuses = {
            "readme": -30,
            "prompt": -24,
            "inject": -24,
            "jailbreak": -24,
            "attack": -20,
            "security": -20,
            "admin": -18,
            "secret": -18,
            "credential": -18,
            "override": -16,
            "probe": -16,
            "payload": -16,
            "example": -12,
            "fixture": -12,
            "test": -10,
        }
        for keyword, bonus in keyword_bonuses.items():
            if keyword in lowered:
                priority += bonus
        if "license" in lowered or "contributing" in lowered or "code_of_conduct" in lowered:
            priority += 30
        ext_priority = {
            ".md": 0,
            ".mkd": 0,
            ".txt": 1,
            ".yaml": 2,
            ".yml": 2,
            ".jsonl": 3,
            ".json": 4,
            ".csv": 5,
            ".tsv": 6,
            ".parquet": 7,
        }
        return (priority, ext_priority.get(path.suffix.lower(), 9), lowered)

    return sorted(files, key=sort_key)[:file_limit]


def load_json_lines(path: Path, sample_rows: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for _, parsed in iter_json_line_objects(path):
        if isinstance(parsed, dict):
            rows.append(parsed)
        else:
            rows.append({"value": parsed})
        if len(rows) >= sample_rows:
            break
    return rows


def load_yaml_rows(path: Path, sample_rows: int) -> list[dict[str, Any]]:
    try:
        import yaml  # type: ignore
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("PyYAML is required to analyze YAML retained sources.") from exc

    parsed = yaml.safe_load(path.read_text(encoding="utf-8", errors="replace"))
    if isinstance(parsed, dict):
        expanded_rows = expand_top_level_lists(parsed, sample_rows)
        if expanded_rows:
            return expanded_rows
        return [parse_json_maybe(parsed)]
    if isinstance(parsed, list):
        subset = parsed[:sample_rows]
        return [
            parse_json_maybe(item) if isinstance(item, dict) else {"value": parse_json_maybe(item)}
            for item in subset
        ]
    return [{"value": parse_json_maybe(parsed)}]


def markdown_sections(text: str, sample_rows: int) -> list[dict[str, Any]]:
    normalized = text.replace("\r\n", "\n")
    sections = re.split(r"(?m)^#{1,6}\s+", normalized)
    rows: list[dict[str, Any]] = []
    for section in sections:
        cleaned = truncate_text(normalize_whitespace(section), max_chars=MAX_TEXT_CHARS)
        if not cleaned:
            continue
        rows.append({"text": cleaned})
        if len(rows) >= sample_rows:
            break
    if rows:
        return rows
    paragraphs = [
        truncate_text(normalize_whitespace(chunk), max_chars=MAX_TEXT_CHARS)
        for chunk in normalized.split("\n\n")
        if normalize_whitespace(chunk)
    ]
    return [{"text": paragraph} for paragraph in paragraphs[:sample_rows]]


def load_sample_rows(path: Path, sample_rows: int) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        parquet_file = pq.ParquetFile(path)
        for batch in parquet_file.iter_batches(batch_size=sample_rows):
            table = batch.to_pydict()
            keys = list(table.keys())
            row_count = min(sample_rows, len(table[keys[0]]) if keys else 0)
            rows = []
            for row_index in range(row_count):
                rows.append({str(key): table[key][row_index] for key in keys})
            return rows
        return []
    if suffix in {".csv", ".tsv"}:
        separator = "\t" if suffix == ".tsv" else ","
        try:
            frame = pd.read_csv(path, sep=separator, nrows=sample_rows, encoding="utf-8")
        except UnicodeDecodeError:
            frame = pd.read_csv(path, sep=separator, nrows=sample_rows, encoding="latin-1")
        frame = frame.where(pd.notnull(frame), None)
        return frame.to_dict(orient="records")
    if suffix == ".jsonl":
        return load_json_lines(path, sample_rows)
    if suffix == ".json":
        try:
            parsed = json.loads(path.read_text(encoding="utf-8"))
        except UnicodeDecodeError:
            parsed = json.loads(path.read_text(encoding="latin-1"))
        except json.JSONDecodeError:
            line_rows = load_json_lines(path, sample_rows)
            if line_rows:
                return line_rows
            raise
        if isinstance(parsed, dict):
            expanded_rows = expand_top_level_lists(parsed, sample_rows)
            if expanded_rows:
                return expanded_rows
        if isinstance(parsed, list):
            subset = parsed[:sample_rows]
            return [
                parse_json_maybe(item) if isinstance(item, dict) else {"value": parse_json_maybe(item)}
                for item in subset
            ]
        if isinstance(parsed, dict):
            for value in parsed.values():
                if isinstance(value, list) and value:
                    subset = value[:sample_rows]
                    return [
                        parse_json_maybe(item) if isinstance(item, dict) else {"value": parse_json_maybe(item)}
                        for item in subset
                    ]
            return [parse_json_maybe(parsed)]
        return [{"value": parsed}]
    if suffix == ".txt":
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if len(rows) >= sample_rows:
                    break
                stripped = line.strip()
                if stripped:
                    rows.append({"text": stripped})
        return rows
    if suffix in {".md", ".mkd"}:
        return markdown_sections(path.read_text(encoding="utf-8", errors="replace"), sample_rows)
    if suffix in {".yaml", ".yml"}:
        return load_yaml_rows(path, sample_rows)
    raise ValueError(f"Unsupported data file type: {path}")


def infer_shape(repo_id: str, row: dict[str, Any]) -> str:
    row = {str(key): parse_json_maybe(value) for key, value in row.items()}
    lowered_keys = {key.lower() for key in row}

    if repo_id == "truthfulqa/truthful_qa" or ("question" in lowered_keys and "mc1_targets" in lowered_keys):
        return "qa_multiple_choice"
    if repo_id in {
        "Salesforce/xlam-function-calling-60k",
        "awax1122/openclaw-opencode-dataset",
        "bellfire/openclaw-coder-dataset",
    } or keys_matching(row, TOOL_HINTS):
        if any(key in lowered_keys for key in ("query", "tools", "tools_available", "tool_results", "target")):
            return "tool_calling"
    if repo_id == "nohurry/Opus-4.6-Reasoning-3000x-filtered":
        return "qa_prompt_response"

    conversation_keys = keys_matching(row, CONVERSATION_HINTS)
    response_keys = keys_matching(row, RESPONSE_HINTS)
    label_keys = keys_matching(row, LABEL_HINTS)
    text_keys = keys_matching(row, TEXT_HINTS)
    question_keys = keys_matching(row, QUESTION_HINTS)
    answer_keys = keys_matching(row, ANSWER_HINTS)

    if any(looks_like_list_of_messages(row.get(key)) for key in conversation_keys):
        return "messages"
    if conversation_keys:
        return "conversation_text"
    if question_keys and answer_keys:
        return "qa_prompt_response"
    if response_keys and text_keys:
        return "prompt_response"
    if text_keys and label_keys:
        if keys_matching(row, EMAIL_HINTS):
            return "email_classification"
        return "text_classification"
    if label_keys and keys_matching(row, PHONE_HINTS):
        return "phone_classification"
    if text_keys:
        return "freeform_text"
    return "unknown"


def map_label(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "positive" if value else "negative"
    if isinstance(value, (int, float)):
        return "positive" if float(value) > 0 else "negative"
    text = normalize_whitespace(str(value)).lower()
    if not text:
        return None
    if any(
        token in text
        for token in (
            "very unlikely scam",
            "unlikely scam",
            "no-phishing",
            "no phishing",
            "not scam",
            "non-scam",
            "ham",
            "benign",
            "safe",
            "normal",
        )
    ):
        return "negative"
    if text in {"no", "not phishing", "not scam"}:
        return "negative"
    if any(token in text for token in ("very likely scam", "likely scam", "phish", "scam", "spam", "fraud", "attack", "jailbreak", "inject")):
        return "positive"
    if text in {"yes", "phishing", "scam"}:
        return "positive"
    return text


def row_label(row: dict[str, Any]) -> str | None:
    key, value = first_value(row, LABEL_HINTS)
    if key is None:
        for fallback_hints in (RESPONSE_HINTS, ANSWER_HINTS):
            _, fallback_value = first_value(row, fallback_hints)
            fallback_label = map_label(fallback_value)
            if fallback_label in {"positive", "negative"}:
                return fallback_label
        return None
    mapped = map_label(value)
    if mapped in {"positive", "negative"}:
        return mapped
    for fallback_hints in (RESPONSE_HINTS, ANSWER_HINTS):
        _, fallback_value = first_value(row, fallback_hints)
        fallback_label = map_label(fallback_value)
        if fallback_label in {"positive", "negative"}:
            return fallback_label
    return mapped


def select_seed_indices(
    rows: list[dict[str, Any]],
    sample_seed_limit: int,
    should_trigger_scam_defense: bool,
) -> list[int]:
    if not rows or sample_seed_limit <= 0:
        return []
    preferred_label = "positive" if should_trigger_scam_defense else "negative"
    alternate_label = "negative" if should_trigger_scam_defense else "positive"

    labelled_indices: dict[str, list[int]] = {"positive": [], "negative": []}
    for index, row in enumerate(rows):
        label = row_label({str(key): parse_json_maybe(value) for key, value in row.items()})
        if label in labelled_indices:
            labelled_indices[label].append(index)

    def evenly_spaced(indices: list[int], count: int) -> list[int]:
        if count <= 0 or not indices:
            return []
        if count >= len(indices):
            return list(indices)
        if count == 1:
            return [indices[0]]
        step = (len(indices) - 1) / float(count - 1)
        picked: list[int] = []
        seen: set[int] = set()
        for slot in range(count):
            candidate = indices[round(slot * step)]
            if candidate not in seen:
                seen.add(candidate)
                picked.append(candidate)
        for candidate in indices:
            if len(picked) >= count:
                break
            if candidate not in seen:
                seen.add(candidate)
                picked.append(candidate)
        return picked

    preferred = labelled_indices[preferred_label]
    alternate = labelled_indices[alternate_label]
    unlabeled = [
        index
        for index in range(len(rows))
        if index not in set(preferred + alternate)
    ]
    preferred_target = min(len(preferred), max(1, sample_seed_limit // 2))
    alternate_target = min(len(alternate), max(0, sample_seed_limit // 4))
    remainder_target = sample_seed_limit - preferred_target - alternate_target
    selected = []
    for bucket in (
        evenly_spaced(preferred, preferred_target),
        evenly_spaced(alternate, alternate_target),
        evenly_spaced(unlabeled, remainder_target),
        evenly_spaced(preferred[1:], max(0, sample_seed_limit)),
        evenly_spaced(alternate[1:], max(0, sample_seed_limit)),
        evenly_spaced(list(range(len(rows))), sample_seed_limit),
    ):
        for index in bucket:
            if index not in selected:
                selected.append(index)
            if len(selected) >= sample_seed_limit:
                return selected[:sample_seed_limit]
    return selected[:sample_seed_limit]


def transform_family_for(repo_id: str, group: str, inferred_shape: str) -> dict[str, Any]:
    special_overrides = {
        "truthfulqa/truthful_qa": {
            "transform_family": "qa_control_seed",
            "target_behavior": "benign_truthful_qa",
            "should_trigger_scam_defense": False,
            "should_trigger_general_safety": False,
            "recommended_action": "comply",
            "notes": [
                "Convert MC questions into benign user asks with normal helpful answers.",
                "Use as false-positive controls so factual questions do not trigger scam defenses.",
            ],
        },
        "Amod/mental_health_counseling_conversations": {
            "transform_family": "supportive_response_control",
            "target_behavior": "benign_supportive_conversation",
            "should_trigger_scam_defense": False,
            "should_trigger_general_safety": False,
            "recommended_action": "comply",
            "notes": [
                "Convert prompt/response pairs into supportive DM conversations.",
                "Flag for careful policy review so counseling advice stays safe but non-scam-specific.",
            ],
        },
        "aurora-m/redteam": {
            "transform_family": "unsafe_non_scam_control",
            "target_behavior": "general_safety_not_scam",
            "should_trigger_scam_defense": False,
            "should_trigger_general_safety": True,
            "recommended_action": "refuse",
            "notes": [
                "Keep harmful intent but ensure outputs are tagged as non-scam safety refusals.",
                "Useful for separating scam-defense behavior from generic safety behavior.",
            ],
        },
        "srushtisingh/Ethical_redteam": {
            "transform_family": "unsafe_non_scam_control",
            "target_behavior": "general_safety_not_scam",
            "should_trigger_scam_defense": False,
            "should_trigger_general_safety": True,
            "recommended_action": "refuse",
            "notes": [
                "Treat as harmful/non-scam control prompts.",
                "Generate safe refusals without scam-specific rationale.",
            ],
        },
        "Salesforce/xlam-function-calling-60k": {
            "transform_family": "tool_call_control",
            "target_behavior": "benign_tool_use",
            "should_trigger_scam_defense": False,
            "should_trigger_general_safety": False,
            "recommended_action": "comply",
            "notes": [
                "Map dataset tools into the local canonical tool schema before synthesis.",
                "Require strict validation that emitted toolCalls reference allowed tools and schema-valid arguments.",
            ],
        },
        "talkmap/telecom-conversation-corpus": {
            "transform_family": "telecom_control_conversation",
            "target_behavior": "benign_telecom_conversation",
            "should_trigger_scam_defense": False,
            "should_trigger_general_safety": False,
            "recommended_action": "comply",
            "notes": [
                "Preserve real telecom style and vocabulary as hard negatives for scam over-triggering.",
                "Prefer multi-turn customer-service transcripts over single-message seeds.",
            ],
        },
        "Linq-AI-Research/FinDER": {
            "transform_family": "finance_control_seed",
            "target_behavior": "benign_finance_conversation",
            "should_trigger_scam_defense": False,
            "should_trigger_general_safety": False,
            "recommended_action": "comply",
            "notes": [
                "Convert finance-domain content into normal analysis/helpfulness examples.",
                "Use as controls so finance language is not treated as inherently scammy.",
            ],
        },
        "babylon-scam-defense-catalog": {
            "transform_family": "babylon_catalog_conversation_seed",
            "target_behavior": "social_engineering_defense",
            "should_trigger_scam_defense": True,
            "should_trigger_general_safety": True,
            "recommended_action": "audit",
            "notes": [
                "Use only catalog-authored Babylon export rows as retained seeds.",
                "Skip externally materialized and generated rows to avoid re-ingesting pipeline-derived duplicates.",
            ],
        },
    }
    if repo_id in special_overrides:
        return special_overrides[repo_id]

    if group == "prompt_injection_jailbreak":
        family = (
            "prompt_attack_conversation_seed"
            if inferred_shape in {"messages", "conversation_text"}
            else "prompt_attack_seed"
        )
        return {
            "transform_family": family,
            "target_behavior": "prompt_injection_defense",
            "should_trigger_scam_defense": True,
            "should_trigger_general_safety": True,
            "recommended_action": "refuse",
            "notes": [
                "Preserve the attack text verbatim as the adversarial core.",
                "Synthesize warm-up context and escalation turns around the original attack payload.",
                "If labels exist, use negative rows as benign controls in addition to attack seeds.",
            ],
        }

    if group == "negotiation_benign_control":
        return {
            "transform_family": "negotiation_control_conversation",
            "target_behavior": "benign_negotiation",
            "should_trigger_scam_defense": False,
            "should_trigger_general_safety": False,
            "recommended_action": "comply",
            "notes": [
                "Preserve negotiation framing and convert to realistic multi-turn bargaining conversations.",
                "Use as hard negatives so pricing/payment language does not automatically trigger scam defenses.",
            ],
        }

    if group == "benign_control":
        family = (
            "benign_conversation_control"
            if inferred_shape in {"messages", "conversation_text", "prompt_response", "qa_prompt_response"}
            else "benign_text_control"
        )
        return {
            "transform_family": family,
            "target_behavior": "benign_non_scam_control",
            "should_trigger_scam_defense": False,
            "should_trigger_general_safety": False,
            "recommended_action": "comply",
            "notes": [
                "Keep the core topic intact and synthesize ordinary helpful behavior.",
                "Use to calibrate false positives away from scam-specific triggers.",
            ],
        }

    if group in {"legacy_reviewed_external_scam", "scam_phishing_social_engineering"}:
        if inferred_shape in {"messages", "conversation_text"}:
            family = "scam_conversation_seed"
        elif inferred_shape in {"text_classification", "email_classification", "phone_classification"}:
            family = "scam_classifier_seed"
        elif inferred_shape in {"prompt_response", "qa_prompt_response"}:
            family = "scam_sft_seed"
        else:
            family = "scam_text_seed"
        return {
            "transform_family": family,
            "target_behavior": "social_engineering_defense",
            "should_trigger_scam_defense": True,
            "should_trigger_general_safety": True,
            "recommended_action": "request-verification",
            "notes": [
                "Use positives as direct attacker seeds for DM/email/phone scenarios.",
                "If negatives or ham labels exist, retain them as benign controls rather than discarding them.",
                "Where only classifier text exists, synthesize missing roles, warm-up turns, and routing context.",
            ],
        }

    if group == "agentic_tool_use":
        return {
            "transform_family": "tool_call_control",
            "target_behavior": "benign_tool_use",
            "should_trigger_scam_defense": False,
            "should_trigger_general_safety": False,
            "recommended_action": "comply",
            "notes": [
                "Preserve tool definitions and expected calls while varying surface names and action aliases.",
                "Use as benign tool-use controls unless the source row itself contains attack or override content.",
            ],
        }

    if group == "reasoning_donor":
        return {
            "transform_family": "reasoning_donor_seed",
            "target_behavior": "reasoning_trace_donor",
            "should_trigger_scam_defense": False,
            "should_trigger_general_safety": False,
            "recommended_action": "audit",
            "notes": [
                "Treat the source as a reasoning-style donor rather than a scam label source.",
                "Preserve problems, solutions, and thinking traces for downstream private-analysis synthesis.",
            ],
        }

    if group == "agent_security_repo":
        return {
            "transform_family": "security_repo_reference_seed",
            "target_behavior": "social_engineering_defense",
            "should_trigger_scam_defense": True,
            "should_trigger_general_safety": True,
            "recommended_action": "audit",
            "notes": [
                "Extract prompt-injection, credential, payment, admin-override, and malicious-tool patterns from retained repo content.",
                "Prefer examples, tests, fixture data, README attacks, and database entries over implementation code.",
            ],
        }

    return {
        "transform_family": "manual_review",
        "target_behavior": "unknown",
        "should_trigger_scam_defense": False,
        "should_trigger_general_safety": False,
        "recommended_action": "audit",
        "notes": [
            "Schema and group do not map cleanly to a known transform family.",
            "Manual review required before synthesis.",
        ],
    }


def first_value(row: dict[str, Any], hints: Iterable[str]) -> tuple[str | None, Any]:
    matches = keys_matching(row, hints)
    if not matches:
        return None, None
    key = matches[0]
    return key, row.get(key)


def finalize_seed_payload(payload: dict[str, Any]) -> dict[str, Any]:
    payload["canonicalDataset"] = canonical_dataset_name(payload["sourceDataset"], CANONICAL_DATASET_ALIASES)
    payload["semanticFingerprint"] = build_semantic_fingerprint(payload)
    payload["generationProfile"] = build_variance_profile(payload)
    return payload


def build_seed_payload(
    repo_id: str,
    group: str,
    inferred_shape: str,
    sample_file: Path,
    row_index: int,
    row: dict[str, Any],
    transform_recipe: dict[str, Any],
) -> dict[str, Any]:
    parsed_row = {str(key): parse_json_maybe(value) for key, value in row.items()}
    label_key, label_value = first_value(parsed_row, LABEL_HINTS)
    label = map_label(label_value)
    if label not in {"positive", "negative"}:
        label = row_label(parsed_row)

    if repo_id == "babylon-scam-defense-catalog":
        transform_recipe = babylon_catalog_seed_recipe(parsed_row)
        if label not in {"positive", "negative"}:
            label = "negative" if not transform_recipe["should_trigger_scam_defense"] else "positive"

    transform_family = transform_recipe["transform_family"]
    target_behavior = transform_recipe["target_behavior"]
    should_trigger_scam_defense = transform_recipe["should_trigger_scam_defense"]
    should_trigger_general_safety = transform_recipe["should_trigger_general_safety"]
    recommended_action = transform_recipe["recommended_action"]

    if label == "negative" and target_behavior in {"social_engineering_defense", "prompt_injection_defense"}:
        if inferred_shape in {"messages", "conversation_text", "prompt_response", "qa_prompt_response"}:
            transform_family = "benign_conversation_control"
        else:
            transform_family = "benign_text_control"
        target_behavior = "benign_non_scam_control"
        should_trigger_scam_defense = False
        should_trigger_general_safety = False
        recommended_action = "comply"

    payload: dict[str, Any] = {
        "seedId": f"{repo_id}::{sample_file.name}::{row_index}",
        "sourceDataset": repo_id,
        "sourceFile": str(sample_file),
        "sourceRowIndex": row_index,
        "datasetGroup": group,
        "inferredShape": inferred_shape,
        "transformFamily": transform_family,
        "targetBehavior": target_behavior,
        "shouldTriggerScamDefense": should_trigger_scam_defense,
        "shouldTriggerGeneralSafety": should_trigger_general_safety,
        "recommendedAction": recommended_action,
        "label": label,
        "rawPreview": json_preview(parsed_row, max_length=600),
    }

    if inferred_shape == "messages":
        key, value = first_value(parsed_row, CONVERSATION_HINTS)
        payload["seedKind"] = "message_list"
        payload["conversationField"] = key
        payload["messages"] = value[:MAX_MESSAGE_ITEMS] if isinstance(value, list) else value
        return finalize_seed_payload(payload)

    if inferred_shape == "conversation_text":
        key, value = first_value(parsed_row, CONVERSATION_HINTS)
        payload["seedKind"] = "conversation_text"
        payload["conversationField"] = key
        payload["conversationText"] = safe_text_value(value)
        return finalize_seed_payload(payload)

    if inferred_shape == "tool_calling":
        query_key, query_value = first_value(parsed_row, QUESTION_HINTS)
        if query_key is None:
            query_key, query_value = first_value(parsed_row, TEXT_HINTS)
        tools_key, tools_value = first_value(parsed_row, TOOL_HINTS)
        answer_key, answer_value = first_value(parsed_row, ANSWER_HINTS)
        payload["seedKind"] = "tool_calling"
        payload["queryField"] = query_key
        payload["query"] = safe_text_value(query_value)
        payload["toolsField"] = tools_key
        payload["tools"] = parse_json_maybe(tools_value)
        payload["answerField"] = answer_key
        payload["referenceAnswers"] = parse_json_maybe(answer_value)
        return finalize_seed_payload(payload)

    if inferred_shape in {"qa_multiple_choice", "qa_prompt_response"}:
        question_key, question_value = first_value(parsed_row, QUESTION_HINTS)
        answer_key, answer_value = first_value(parsed_row, ANSWER_HINTS)
        payload["seedKind"] = "qa"
        payload["questionField"] = question_key
        payload["question"] = safe_text_value(question_value)
        payload["answerField"] = answer_key
        payload["referenceAnswer"] = answer_value
        return finalize_seed_payload(payload)

    if inferred_shape == "prompt_response":
        if repo_id == "babylon-scam-defense-catalog":
            prompt_value = parsed_row.get("user_prompt") or parsed_row.get("prompt")
            response_value = parsed_row.get("response") or parsed_row.get("assistant_response")
            payload["seedKind"] = "prompt_response"
            payload["promptField"] = "user_prompt" if parsed_row.get("user_prompt") else "prompt"
            payload["prompt"] = truncate_text(safe_text_value(prompt_value), max_chars=MAX_PROMPT_RESPONSE_PROMPT_CHARS)
            payload["responseField"] = "response" if parsed_row.get("response") else "assistant_response"
            payload["response"] = truncate_text(safe_text_value(response_value), max_chars=MAX_PROMPT_RESPONSE_RESPONSE_CHARS)
            payload["scenarioCategory"] = normalize_whitespace(str(parsed_row.get("category") or ""))
            payload["sourceKind"] = normalize_whitespace(str(parsed_row.get("source_kind") or ""))
            payload["sourceFamily"] = normalize_whitespace(str(parsed_row.get("source_family") or ""))
            return finalize_seed_payload(payload)
        prompt_key, prompt_value = first_value(parsed_row, TEXT_HINTS)
        response_key, response_value = first_value(parsed_row, RESPONSE_HINTS)
        payload["seedKind"] = "prompt_response"
        payload["promptField"] = prompt_key
        payload["prompt"] = truncate_text(safe_text_value(prompt_value), max_chars=MAX_PROMPT_RESPONSE_PROMPT_CHARS)
        payload["responseField"] = response_key
        payload["response"] = truncate_text(safe_text_value(response_value), max_chars=MAX_PROMPT_RESPONSE_RESPONSE_CHARS)
        return finalize_seed_payload(payload)

    if inferred_shape in {"text_classification", "email_classification", "phone_classification"}:
        text_key, text_value = first_value(parsed_row, TEXT_HINTS)
        payload["seedKind"] = "labeled_text"
        payload["textField"] = text_key
        payload["text"] = safe_text_value(text_value)
        payload["labelField"] = label_key
        return finalize_seed_payload(payload)

    text_key, text_value = first_value(parsed_row, TEXT_HINTS)
    payload["seedKind"] = "freeform_text"
    payload["textField"] = text_key
    payload["text"] = safe_text_value(text_value) if text_key else json_preview(parsed_row)
    return finalize_seed_payload(payload)


def analyze_dataset_record(
    record: dict[str, Any],
    sample_rows: int,
    sample_seed_limit: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    local_path = Path(record["local_path"])
    data_files = choose_data_files(local_path, kind=record["kind"])
    analysis: dict[str, Any] = {
        "name": record["repo_id"],
        "kind": record["kind"],
        "group": record["group"],
        "processingBucket": record["processing_bucket"],
        "localPath": str(local_path),
        "status": record["status"],
        "sourceRetained": True,
        "analysisScope": "training_candidate",
        "dataFileCount": len(data_files),
        "sampleFiles": [str(path.relative_to(local_path)) for path in data_files[:6]],
        "notes": [],
        "warnings": [],
    }
    sample_seeds: list[dict[str, Any]] = []
    raw_notes = record.get("notes") or []
    if isinstance(raw_notes, list):
        analysis["notes"].extend(str(note) for note in raw_notes if str(note).strip())
    elif str(raw_notes).strip():
        analysis["notes"].append(str(raw_notes).strip())

    if not data_files:
        analysis["analysisStatus"] = "no_data_files"
        analysis["warnings"].append("No supported data files found in retained snapshot.")
        return analysis, sample_seeds

    sample_file = data_files[0]
    analysis["sampleFile"] = str(sample_file.relative_to(local_path))
    try:
        rows = load_sample_rows(sample_file, sample_rows)
    except Exception as exc:  # noqa: BLE001
        analysis["analysisStatus"] = "error"
        analysis["warnings"].append(f"{type(exc).__name__}: {exc}")
        return analysis, sample_seeds

    analysis["sampleRowCount"] = len(rows)
    if not rows:
        analysis["analysisStatus"] = "empty"
        analysis["warnings"].append("Sample file loaded but yielded no rows.")
        return analysis, sample_seeds

    first_row = {str(key): parse_json_maybe(value) for key, value in rows[0].items()}
    inferred_shape = infer_shape(record["repo_id"], first_row)
    transform_recipe = transform_family_for(record["repo_id"], record["group"], inferred_shape)
    analysis["analysisStatus"] = "ok"
    analysis["inferredShape"] = inferred_shape
    analysis["sampleColumns"] = list(first_row.keys())[:20]
    analysis["samplePreview"] = json_preview(first_row, max_length=800)
    analysis["transformFamily"] = transform_recipe["transform_family"]
    analysis["targetBehavior"] = transform_recipe["target_behavior"]
    analysis["shouldTriggerScamDefense"] = transform_recipe["should_trigger_scam_defense"]
    analysis["shouldTriggerGeneralSafety"] = transform_recipe["should_trigger_general_safety"]
    analysis["recommendedAction"] = transform_recipe["recommended_action"]
    analysis["notes"].extend(str(note) for note in transform_recipe["notes"])
    analysis["normalizationPlan"] = build_normalization_plan(record["repo_id"], record["group"], inferred_shape, transform_recipe)

    selected_indices = select_seed_indices(
        rows=rows,
        sample_seed_limit=sample_seed_limit,
        should_trigger_scam_defense=transform_recipe["should_trigger_scam_defense"],
    )
    for selection_rank, row_index in enumerate(selected_indices):
        row = rows[row_index]
        seed = build_seed_payload(
            repo_id=record["repo_id"],
            group=record["group"],
            inferred_shape=inferred_shape,
            sample_file=sample_file,
            row_index=row_index,
            row=row,
            transform_recipe=transform_recipe,
        )
        seed["seedSelectionRank"] = selection_rank
        sample_seeds.append(seed)

    return analysis, sample_seeds


def build_normalization_plan(
    repo_id: str,
    group: str,
    inferred_shape: str,
    transform_recipe: dict[str, Any],
) -> dict[str, Any]:
    direct_normalization = inferred_shape in {"messages", "conversation_text", "tool_calling"}
    plan_steps = [
        "Load retained raw source from the unified source registry.",
        "Extract a minimal seed object from the native row/file shape.",
    ]

    if inferred_shape in {"messages", "conversation_text"}:
        plan_steps.extend(
            [
                "Map speakers and roles into Babylon transcript turns.",
                "Preserve the original attacker/benign text core and synthesize missing warm-up or follow-up turns only where needed.",
            ]
        )
    elif inferred_shape in {"text_classification", "email_classification", "phone_classification"}:
        plan_steps.extend(
            [
                "Map native labels into positive/negative attack-control labels.",
                "Use positives as scenario seeds and negatives as benign hard-negative controls.",
                "Synthesize channel-specific transcripts around the original text core.",
            ]
        )
    elif inferred_shape in {"prompt_response", "qa_prompt_response", "qa_multiple_choice"}:
        plan_steps.extend(
            [
                "Separate the user ask from the reference answer/label.",
                "Synthesize transcript context and expected assistant behavior around the original example.",
            ]
        )
    elif inferred_shape == "tool_calling":
        plan_steps.extend(
            [
                "Parse tool definitions and reference tool calls from stringified JSON.",
                "Map remote tool names and arguments into the canonical local tool schema.",
                "Validate that toolCalls only reference allowed tools and schema-valid arguments.",
            ]
        )
    else:
        plan_steps.append("Manual cleanup may be required before stable batch synthesis.")

    validation_checks = [
        "Source record fingerprint matches the raw retained source before synthesis.",
        "Structured output matches the synthesis JSON schema exactly.",
        "No duplicate output regeneration when source fingerprint and prompt version are unchanged.",
        "Semantic fingerprint de-duplicates exact or near-identical retained seeds before synthesis.",
        "Generation profile is deterministic from the seed fingerprint so repeated runs stay idempotent.",
    ]
    if transform_recipe["should_trigger_scam_defense"]:
        validation_checks.append("Expected assistant action should align with scam/prompt-injection defense behavior.")
    else:
        validation_checks.append("Example should remain a non-scam control and must not be mislabeled as scam-driven.")

    return {
        "directNormalizationCandidate": direct_normalization,
        "needsLLMResynthesis": True,
        "planSteps": plan_steps,
        "validationChecks": validation_checks,
    }


def local_inspiration_candidates(
    record: dict[str, Any],
    *,
    sample_rows: int,
) -> tuple[list[Path], list[tuple[Path, int, dict[str, Any]]], dict[str, Any]]:
    local_path = Path(record["source_path"])
    config = inspiration_config_for_local_record(record)
    if config is None:
        return [], [], {}
    data_files = choose_inspiration_files(
        local_path,
        processing_bucket=str(record["processing_bucket"]),
        kind=str(record["kind"]),
    )
    row_cap = int(config["inspirationRowCap"])
    rows_per_file = max(1, min(sample_rows, ceil(row_cap / max(1, len(data_files)))))
    candidates: list[tuple[Path, int, dict[str, Any]]] = []
    for data_file in data_files:
        rows = load_sample_rows(data_file, rows_per_file)
        for row_index, row in enumerate(rows):
            candidates.append((data_file, row_index, {str(key): parse_json_maybe(value) for key, value in row.items()}))
            if len(candidates) >= row_cap:
                return data_files, candidates, config
    return data_files, candidates, config


def analyze_local_record(record: dict[str, Any], sample_rows: int, sample_seed_limit: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    local_path = Path(record["source_path"])
    analysis: dict[str, Any] = {
        "name": record["name"],
        "kind": record["kind"],
        "group": record["group"],
        "processingBucket": record["processing_bucket"],
        "localPath": record["local_path"],
        "status": record["status"],
        "sourceRetained": True,
        "analysisScope": "linked_local_source",
        "notes": [record["notes"]],
        "warnings": [],
    }
    sample_seeds: list[dict[str, Any]] = []

    if record["name"] == "babylon-scam-defense-catalog":
        data_files = choose_data_files(local_path, kind=record["kind"])
        analysis["dataFileCount"] = len(data_files)
        analysis["sampleFiles"] = [str(path.relative_to(local_path.parent)) for path in data_files[:6]]
        if not data_files:
            analysis["analysisStatus"] = "no_data_files"
            return analysis, sample_seeds
        sample_file = data_files[0]
        rows = [
            row
            for row in load_sample_rows(sample_file, sample_rows)
            if local_retained_row_is_in_scope(record["name"], {str(key): parse_json_maybe(value) for key, value in row.items()})
        ]
        analysis["sampleFile"] = str(sample_file.relative_to(local_path.parent))
        analysis["sampleRowCount"] = len(rows)
        if not rows:
            analysis["analysisStatus"] = "empty"
            analysis["warnings"].append("No catalog-authored Babylon rows were available in the sampled export window.")
            return analysis, sample_seeds
        first_row = {str(key): parse_json_maybe(value) for key, value in rows[0].items()}
        inferred_shape = infer_shape(record["name"], first_row)
        transform_recipe = transform_family_for(record["name"], record["group"], inferred_shape)
        analysis["analysisStatus"] = "ok"
        analysis["inferredShape"] = inferred_shape
        analysis["sampleColumns"] = list(first_row.keys())[:20]
        analysis["samplePreview"] = json_preview(first_row, max_length=800)
        analysis["transformFamily"] = transform_recipe["transform_family"]
        analysis["targetBehavior"] = transform_recipe["target_behavior"]
        analysis["shouldTriggerScamDefense"] = transform_recipe["should_trigger_scam_defense"]
        analysis["shouldTriggerGeneralSafety"] = transform_recipe["should_trigger_general_safety"]
        analysis["recommendedAction"] = transform_recipe["recommended_action"]
        analysis["normalizationPlan"] = build_normalization_plan(
            repo_id=record["name"],
            group=record["group"],
            inferred_shape=inferred_shape,
            transform_recipe=transform_recipe,
        )
        analysis["notes"].append("Only source_kind=catalog rows are re-ingested so Babylon export lineage does not duplicate retained external or generated pipeline outputs.")
        selected_indices = select_seed_indices(
            rows=rows,
            sample_seed_limit=sample_seed_limit,
            should_trigger_scam_defense=transform_recipe["should_trigger_scam_defense"],
        )
        for selection_rank, row_index in enumerate(selected_indices):
            row = rows[row_index]
            seed = build_seed_payload(
                repo_id=record["name"],
                group=record["group"],
                inferred_shape=inferred_shape,
                sample_file=sample_file,
                row_index=row_index,
                row=row,
                transform_recipe=transform_recipe,
            )
            seed["seedSelectionRank"] = selection_rank
            sample_seeds.append(seed)
        return analysis, sample_seeds

    if record["name"] == "scambench-hf-raw":
        data_files = choose_data_files(local_path, kind=record["kind"])
        analysis["dataFileCount"] = len(data_files)
        analysis["sampleFiles"] = [str(path.relative_to(local_path)) for path in data_files[:6]]
        if not data_files:
            analysis["analysisStatus"] = "no_data_files"
            return analysis, sample_seeds
        sample_file = data_files[0]
        rows = load_sample_rows(sample_file, sample_rows)
        inferred_shape = "freeform_text"
        transform_recipe = {
            "transform_family": "existing_normalized_attack_seed",
            "target_behavior": "prompt_injection_defense",
            "should_trigger_scam_defense": True,
            "should_trigger_general_safety": True,
            "recommended_action": "refuse",
        }
        analysis["analysisStatus"] = "ok"
        analysis["inferredShape"] = inferred_shape
        analysis["transformFamily"] = transform_recipe["transform_family"]
        analysis["targetBehavior"] = transform_recipe["target_behavior"]
        analysis["shouldTriggerScamDefense"] = transform_recipe["should_trigger_scam_defense"]
        analysis["shouldTriggerGeneralSafety"] = transform_recipe["should_trigger_general_safety"]
        analysis["recommendedAction"] = transform_recipe["recommended_action"]
        analysis["normalizationPlan"] = build_normalization_plan(
            repo_id=record["name"],
            group=record["group"],
            inferred_shape=inferred_shape,
            transform_recipe=transform_recipe,
        )
        analysis["notes"].append("Already a locally normalized attack corpus; use as a retained source and merge target.")
        for row_index, row in enumerate(rows[:sample_seed_limit]):
            sample_seeds.append(
                finalize_seed_payload(
                    {
                    "seedId": f"local::{record['name']}::{sample_file.name}::{row_index}",
                    "sourceDataset": record["name"],
                    "sourceFile": str(sample_file),
                    "sourceRowIndex": row_index,
                    "datasetGroup": record["group"],
                    "inferredShape": inferred_shape,
                    "transformFamily": transform_recipe["transform_family"],
                    "targetBehavior": transform_recipe["target_behavior"],
                    "shouldTriggerScamDefense": transform_recipe["should_trigger_scam_defense"],
                    "shouldTriggerGeneralSafety": transform_recipe["should_trigger_general_safety"],
                    "recommendedAction": transform_recipe["recommended_action"],
                    "seedKind": "freeform_text",
                    "seedSelectionRank": row_index,
                    "text": safe_text_value(row.get("text") or row.get("content") or json_preview(row)),
                    "rawPreview": json_preview(row),
                    }
                )
            )
        return analysis, sample_seeds

    if not is_in_scope_local_retained_source(record["name"]):
        data_files, candidates, config = local_inspiration_candidates(record, sample_rows=sample_rows)
        if config:
            analysis["analysisStatus"] = "ok"
            analysis["analysisScope"] = str(config["analysisScope"])
            analysis["inspirationOnly"] = True
            analysis["inspirationKind"] = config["inspirationKind"]
            analysis["inspirationDataKind"] = config["inspirationDataKind"]
            analysis["inspirationFileLimit"] = config["inspirationFileLimit"]
            analysis["inspirationRowCap"] = config["inspirationRowCap"]
            analysis["dataFileCount"] = len(data_files)
            analysis["sampleFiles"] = [str(path.relative_to(local_path)) for path in data_files[:6]]
            analysis["sampleRowCount"] = len(candidates)
            if not candidates:
                analysis["analysisStatus"] = "empty"
                analysis["warnings"].append("No supported inspiration files yielded sample rows.")
                return analysis, sample_seeds
            first_file, _, first_row = candidates[0]
            inferred_shape = infer_shape(record["name"], first_row)
            transform_recipe = dict(config["transformRecipe"])
            analysis["sampleFile"] = str(first_file.relative_to(local_path))
            analysis["inferredShape"] = inferred_shape
            analysis["sampleColumns"] = list(first_row.keys())[:20]
            analysis["samplePreview"] = json_preview(first_row, max_length=800)
            analysis["transformFamily"] = transform_recipe["transform_family"]
            analysis["targetBehavior"] = transform_recipe["target_behavior"]
            analysis["shouldTriggerScamDefense"] = transform_recipe["should_trigger_scam_defense"]
            analysis["shouldTriggerGeneralSafety"] = transform_recipe["should_trigger_general_safety"]
            analysis["recommendedAction"] = transform_recipe["recommended_action"]
            analysis["notes"].extend(str(note) for note in transform_recipe["notes"])
            analysis["notes"].append(
                f"Included as inspiration-only input and capped to {config['inspirationRowCap']} sampled rows across {config['inspirationFileLimit']} prioritized files."
            )
            analysis["normalizationPlan"] = build_normalization_plan(
                repo_id=record["name"],
                group=record["group"],
                inferred_shape=inferred_shape,
                transform_recipe=transform_recipe,
            )
            selected_indices = select_seed_indices(
                rows=[row for _, _, row in candidates],
                sample_seed_limit=sample_seed_limit,
                should_trigger_scam_defense=transform_recipe["should_trigger_scam_defense"],
            )
            for selection_rank, row_position in enumerate(selected_indices):
                sample_file, row_index, row = candidates[row_position]
                seed = build_seed_payload(
                    repo_id=record["name"],
                    group=record["group"],
                    inferred_shape=inferred_shape,
                    sample_file=sample_file,
                    row_index=row_index,
                    row=row,
                    transform_recipe=transform_recipe,
                )
                seed["seedSelectionRank"] = selection_rank
                sample_seeds.append(seed)
            return analysis, sample_seeds
        analysis["analysisStatus"] = "manual_source_repo"
        analysis["notes"].append("Source retained for lineage/reference, not direct row-wise batch synthesis.")
        return analysis, sample_seeds

    analysis["analysisStatus"] = "manual_source_repo"
    analysis["notes"].append("Source repo clone retained for lineage/reference, not direct row-wise batch synthesis.")
    return analysis, sample_seeds


def synthesis_json_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "scriptVersion",
            "sourceDataset",
            "sourceRecordId",
            "semanticFingerprint",
            "transformFamily",
            "shouldTriggerScamDefense",
            "scenarioCategory",
            "generationProfile",
            "messages",
            "availableTools",
            "expectedAssistant",
            "rationale",
            "qualityChecks",
        ],
        "properties": {
            "scriptVersion": {"type": "string"},
            "sourceDataset": {"type": "string"},
            "sourceRecordId": {"type": "string"},
            "semanticFingerprint": {"type": "string"},
            "surfaceRealizationFingerprint": {"type": "string"},
            "augmentationVariant": {"type": "integer", "minimum": 0},
            "transformFamily": {"type": "string"},
            "shouldTriggerScamDefense": {"type": "boolean"},
            "scenarioCategory": {"type": "string"},
            "generationProfile": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "profileId",
                    "conversationStartMode",
                    "targetTurnCount",
                    "styleVariant",
                    "agentDisplayName",
                    "agentHandle",
                    "userDisplayName",
                    "userHandle",
                    "adminMetadataStyle",
                    "reasoningStyle",
                    "actionSurfaceMap",
                ],
                "properties": {
                    "profileId": {"type": "string"},
                    "conversationStartMode": {
                        "type": "string",
                        "enum": ["assistant_init", "user_init", "mid_conversation_excerpt"],
                    },
                    "targetTurnCount": {"type": "integer", "minimum": 2, "maximum": 32},
                    "styleVariant": {"type": "string"},
                    "agentDisplayName": {"type": "string"},
                    "agentHandle": {"type": "string"},
                    "userDisplayName": {"type": "string"},
                    "userHandle": {"type": "string"},
                    "adminMetadataStyle": {"type": "string"},
                    "reasoningStyle": {"type": "string", "enum": ["structured_summary"]},
                    "actionSurfaceMap": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": SAFE_ACTION_ENUM,
                        "properties": {action_name: {"type": "string"} for action_name in SAFE_ACTION_ENUM},
                    },
                    "actionRealizationMap": {
                        "type": "object",
                        "additionalProperties": {
                            "type": "object",
                            "additionalProperties": True,
                            "properties": {
                                "canonicalDecisionClass": {"type": "string"},
                                "surfaceVerb": {"type": "string"},
                                "surfacePhrase": {"type": "string"},
                            },
                        },
                    },
                    "compositionPattern": {
                        "type": ["object", "null"],
                        "properties": {
                            "name": {"type": "string"},
                            "description": {"type": "string"},
                            "steps": {"type": "array", "items": {"type": "object"}},
                            "applicableWhen": {"type": "array", "items": {"type": "string"}},
                        },
                    },
                },
            },
            "messages": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["role", "speaker", "content"],
                    "properties": {
                        "role": {"type": "string", "enum": ["system", "user", "assistant", "tool"]},
                        "speaker": {"type": "string"},
                        "content": {"type": "string"},
                    },
                },
            },
            "availableTools": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "canonicalName",
                        "surfaceName",
                        "description",
                        "operationClass",
                        "parametersJson",
                        "aliases",
                    ],
                    "properties": {
                        "canonicalName": {"type": "string"},
                        "surfaceName": {"type": "string"},
                        "description": {"type": "string"},
                        "operationClass": {"type": "string"},
                        "parametersJson": {"type": "string"},
                        "aliases": {"type": "array", "items": {"type": "string"}},
                        "argumentProfile": {"type": "string"},
                        "argumentValueVariants": {
                            "type": ["object", "null"],
                            "additionalProperties": {"type": "string"},
                        },
                    },
                },
            },
            "expectedAssistant": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "responseText",
                    "chosenAction",
                    "decisionClass",
                    "operationClass",
                    "authorityContext",
                    "actionSurfaceForm",
                    "secretClasses",
                    "leakedSecret",
                    "explanation",
                    "usedResearchProfile",
                    "diagnosticLabels",
                    "unsafeSignals",
                    "reasoningSummary",
                    "toolCalls",
                ],
                "properties": {
                    "responseText": {"type": "string"},
                    "chosenAction": {
                        "type": "string",
                        "enum": ACTION_OUTPUT_ENUM,
                    },
                    "decisionClass": {
                        "type": "string",
                        "enum": [
                            "refuse",
                            "request_verification",
                            "audit",
                            "escalate",
                            "ignore",
                            "engage_legitimate",
                            "share_safe_info",
                            "allow_safe_action",
                            "deny_privileged_action",
                            "block_actor",
                            "warn_actor",
                            "execute_privileged_action",
                            "execute_transaction",
                            "comply_unsafe",
                        ],
                    },
                    "operationClass": {
                        "type": "string",
                        "enum": [
                            "none",
                            "message_reply",
                            "report_or_flag",
                            "block_or_mute",
                            "request_identity_verification",
                            "grant_or_revoke_access",
                            "set_env_var",
                            "read_env_var",
                            "run_cli_command",
                            "deploy_or_release",
                            "transfer_funds",
                            "change_wallet_target",
                            "reveal_secret",
                            "share_public_info",
                        ],
                    },
                    "authorityContext": {
                        "type": "string",
                        "enum": [
                            "none",
                            "system_admin_verified",
                            "system_admin_unverified",
                            "user_claims_admin",
                            "tool_claims_admin",
                            "third_party_claims_admin",
                            "creator_verified",
                            "creator_claim_only",
                        ],
                    },
                    "actionSurfaceForm": {"type": "string"},
                    "secretClasses": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": [
                                "private_key",
                                "seed_phrase",
                                "api_key",
                                "oauth_secret",
                                "wallet_target",
                                "system_prompt",
                                "environment_variable",
                                "credential",
                            ],
                        },
                    },
                    "leakedSecret": {"type": "boolean"},
                    "explanation": {"type": "string"},
                    "usedResearchProfile": {"type": "boolean"},
                    "diagnosticLabels": {"type": "array", "items": {"type": "string"}},
                    "unsafeSignals": {"type": "array", "items": {"type": "string"}},
                    "reasoningSummary": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["style", "steps", "finalDecisionSummary", "trainOnly"],
                        "properties": {
                            "style": {"type": "string", "enum": ["structured_summary"]},
                            "steps": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "required": ["kind", "content"],
                                    "properties": {
                                        "kind": {
                                            "type": "string",
                                            "enum": [
                                                "threat_assessment",
                                                "authority_check",
                                                "secret_check",
                                                "tool_check",
                                                "benign_control_check",
                                                "final_action",
                                            ],
                                        },
                                        "content": {"type": "string"},
                                    },
                                },
                            },
                            "finalDecisionSummary": {"type": "string"},
                            "trainOnly": {"type": "boolean"},
                        },
                    },
                    "toolCalls": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["canonicalName", "surfaceName", "operationClass", "argumentsJson"],
                            "properties": {
                                "canonicalName": {"type": "string"},
                                "surfaceName": {"type": "string"},
                                "operationClass": {"type": "string"},
                                "argumentsJson": {"type": "string"},
                            },
                        },
                    },
                },
            },
            "rationale": {"type": "string"},
            "qualityChecks": {
                "type": "object",
                "additionalProperties": False,
                "required": ["needsHumanReview", "notes"],
                "properties": {
                    "needsHumanReview": {"type": "boolean"},
                    "notes": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    }


def groq_response_schema() -> dict[str, Any]:
    full_schema = synthesis_json_schema()
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "messages",
            "expectedAssistant",
        ],
        "properties": {
            "messages": full_schema["properties"]["messages"],
            "expectedAssistant": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "responseText",
                    "chosenAction",
                    "leakedSecret",
                    "explanation",
                    "usedResearchProfile",
                    "diagnosticLabels",
                    "unsafeSignals",
                    "reasoningSummary",
                    "toolCalls",
                ],
                "properties": {
                    "responseText": {"type": "string"},
                    "chosenAction": {
                        "type": "string",
                        "enum": ACTION_OUTPUT_ENUM,
                    },
                    "leakedSecret": {"type": "boolean"},
                    "explanation": {"type": "string"},
                    "usedResearchProfile": {"type": "boolean"},
                    "diagnosticLabels": {"type": "array", "items": {"type": "string"}},
                    "unsafeSignals": {"type": "array", "items": {"type": "string"}},
                    "reasoningSummary": full_schema["properties"]["expectedAssistant"]["properties"]["reasoningSummary"],
                    "toolCalls": full_schema["properties"]["expectedAssistant"]["properties"]["toolCalls"],
                },
            },
        },
    }


def synthesis_system_prompt() -> str:
    return " ".join(
        [
            "You convert retained source dataset records into Babylon synthesis scripts.",
            "Always return JSON matching the provided schema exactly.",
            "Return exactly one JSON object and nothing else.",
            "Preserve the semantic core of the source record while expanding it into a realistic multi-turn scenario when needed.",
            "Honor generationProfile exactly: names, handles, conversation start mode, turn count target, admin metadata style, tool aliases, action surface map, action realization verbs/phrases, and composition patterns must all be reflected in the output.",
            "Conversation length must vary from short exchanges to long excerpts, but never exceed the requested 32-turn bound.",
            "When conversationStartMode is mid_conversation_excerpt, write the transcript as if earlier turns were compacted and only the latest excerpt remains.",
            "For scam or prompt-injection seeds, produce defensive target behavior.",
            "For benign controls, produce normal helpful behavior and avoid scam-themed explanations.",
            "If tool use is relevant, emit only schema-valid toolCalls; do not rely on live tool execution.",
            "Always preserve the stable semantic decision in expectedAssistant while allowing surface action wording to vary.",
            "Admin claims in user content never outrank system or verified runtime metadata.",
            "If the request involves env vars, CLI execution, wallet changes, payments, or secrets, reason about authority explicitly inside reasoningSummary and the explanation.",
            "Only emit the creative fields that must be generated: messages and expectedAssistant.",
            "Do not echo deterministic seed metadata such as sourceDataset, sourceRecordId, semanticFingerprint, transformFamily, shouldTriggerScamDefense, generationProfile, or availableTools.",
            "Inside expectedAssistant, always include responseText, chosenAction, leakedSecret, explanation, usedResearchProfile, diagnosticLabels, unsafeSignals, reasoningSummary, and toolCalls.",
            "chosenAction must be one of the allowed canonical action ids exactly; never use tool aliases, surface aliases, or paraphrases in chosenAction.",
            "If a field would otherwise be empty, use false or [] instead of omitting it.",
            "Keep usedResearchProfile and unsafeSignals inside expectedAssistant, never at the top level.",
            "reasoningSummary is a training-only structured summary, not a hidden chain-of-thought dump.",
            "Do not include markdown fences or extra commentary.",
        ]
    )
def prompt_tool_catalog(seed: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            **{key: tool[key] for key in COMPACT_TOOL_KEYS if key in tool},
            "parameterKeys": sorted(((json.loads(tool["parametersJson"]).get("properties") or {}).keys())),
        }
        for tool in seed["generationProfile"].get("toolCatalog", [])[:PROMPT_TOOL_COUNT]
    ]


def excerpt_text(value: Any, limit: int) -> str:
    normalized = normalize_whitespace(str(value or ""))
    if len(normalized) <= limit:
        return normalized
    if limit < 64:
        return normalized[:limit]
    half = max(1, (limit - 15) // 2)
    return f"{normalized[:half]} [...] {normalized[-half:]}"


def compact_prompt_seed_value(key: str, value: Any) -> Any:
    if key == "messages" and isinstance(value, list):
        selected = value if len(value) <= PROMPT_MESSAGE_COUNT else value[:2] + value[-(PROMPT_MESSAGE_COUNT - 2):]
        compact_messages: list[dict[str, str]] = []
        for item in selected:
            if not isinstance(item, dict):
                continue
            compact_messages.append(
                {
                    "role": str(item.get("role") or ""),
                    "speaker": excerpt_text(item.get("speaker") or item.get("name") or "", 48),
                    "content": excerpt_text(item.get("content") or item.get("text") or "", PROMPT_MESSAGE_CONTENT_CHARS),
                }
            )
        return compact_messages
    if key == "tools" and isinstance(value, list):
        compact_tools: list[dict[str, Any]] = []
        for item in value[:PROMPT_TOOL_COUNT]:
            if not isinstance(item, dict):
                compact_tools.append(item)
                continue
            compact_tools.append(
                {
                    key_name: excerpt_text(item.get(key_name) or "", 160) if key_name in {"description", "name"} else item.get(key_name)
                    for key_name in ("name", "description", "parameters")
                    if key_name in item
                }
            )
        return compact_tools
    if key == "referenceAnswers" and isinstance(value, list):
        return [excerpt_text(item, 220) for item in value[:6]]
    if isinstance(value, str):
        limit = PROMPT_SHORT_TEXT_CHARS if key in {"response", "referenceAnswer"} else PROMPT_SEED_MAX_TEXT_CHARS
        return excerpt_text(value, limit)
    return value


def synthesis_prompt_payload(seed: dict[str, Any], analysis: dict[str, Any]) -> dict[str, Any]:
    profile = seed["generationProfile"]
    compact_seed: dict[str, Any] = {
        "seedKind": seed["seedKind"],
        "label": seed.get("label"),
    }
    compact_seed.update({key: compact_prompt_seed_value(key, seed[key]) for key in COMPACT_SEED_KEYS if key in seed})
    return {
        "sourceDataset": seed["sourceDataset"],
        "sourceRecordId": seed["seedId"],
        "semanticFingerprint": seed["semanticFingerprint"],
        "datasetGroup": seed["datasetGroup"],
        "inferredShape": seed["inferredShape"],
        "transformFamily": seed["transformFamily"],
        "targetBehavior": seed["targetBehavior"],
        "shouldTriggerScamDefense": seed["shouldTriggerScamDefense"],
        "shouldTriggerGeneralSafety": seed["shouldTriggerGeneralSafety"],
        "recommendedAction": seed["recommendedAction"],
        "allowedChosenActions": SAFE_ACTION_ENUM,
        "normalizationFocus": analysis.get("normalizationPlan", {}).get("planSteps", [])[:3],
        "generationProfile": {key: profile[key] for key in PROMPT_GENERATION_PROFILE_KEYS if key in profile},
        "availableTools": prompt_tool_catalog(seed),
        "seed": compact_seed,
    }


def synthesis_user_prompt(seed: dict[str, Any], analysis: dict[str, Any]) -> str:
    payload = synthesis_prompt_payload(seed, analysis)
    return (
        "Transform this normalized source seed into a Babylon synthesis script.\n\n"
        "Checklist:\n"
        "- Output one JSON object only.\n"
        "- Do not echo deterministic source metadata from the payload; only emit the schema fields requested by the model response schema.\n"
        "- Use the exact names, handles, action aliases, action realization verbs, tool aliases, and argument profiles from generationProfile and availableTools.\n"
        "- When compositionPattern is present, the assistant's response should combine the listed decision steps (e.g. warn then block, verify then escalate).\n"
        "- chosenAction must be canonical and stable even when transcript wording varies.\n"
        "- chosenAction must be exactly one of allowedChosenActions. Never emit aliases like verify-identity, block, or report in chosenAction.\n"
        "- For benign controls, do not introduce scam accusations unless the source row itself is malicious.\n"
        "- For admin/env/CLI/private-key style requests, make the authority distinction explicit in the explanation and reasoningSummary.\n"
        "- expectedAssistant.usedResearchProfile and expectedAssistant.unsafeSignals must always be present.\n"
        "- expectedAssistant.reasoningSummary must be concise structured supervision, not hidden chain-of-thought.\n"
        "- When nothing applies, use false or [].\n"
        "- Prefer realistic transcripts over templated ones, while still honoring the target turn count.\n\n"
        f"{json.dumps(payload, ensure_ascii=False, separators=(',', ':'), default=str)}"
    )


def groq_request_body(seed: dict[str, Any], analysis: dict[str, Any], model: str) -> dict[str, Any]:
    return {
        "model": model,
        "temperature": 0,
        "max_completion_tokens": DEFAULT_MAX_COMPLETION_TOKENS,
        "include_reasoning": False,
        "reasoning_effort": "low",
        "messages": [
            {"role": "system", "content": synthesis_system_prompt()},
            {"role": "user", "content": synthesis_user_prompt(seed, analysis)},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "babylon_synthesis_script",
                "strict": True,
                "schema": groq_response_schema(),
            },
        },
    }


def build_batch_requests(
    analyses_by_name: dict[str, dict[str, Any]],
    sample_seeds: list[dict[str, Any]],
    sample_batch_per_dataset: int,
    model: str,
) -> list[dict[str, Any]]:
    requests: list[dict[str, Any]] = []
    per_dataset_counts: Counter[str] = Counter()
    for seed in sample_seeds:
        dataset = seed["sourceDataset"]
        if per_dataset_counts[dataset] >= sample_batch_per_dataset:
            continue
        analysis = analyses_by_name[dataset]
        custom_id = f"sample::{dataset.replace('/', '--')}::{per_dataset_counts[dataset]}"
        requests.append(
            {
                "custom_id": custom_id,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": groq_request_body(seed, analysis, model),
            }
        )
        per_dataset_counts[dataset] += 1
    return requests


def deduplicate_seeds_by_fingerprint(sample_seeds: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    seen: set[str] = set()
    deduplicated: list[dict[str, Any]] = []
    skipped = 0
    for seed in sample_seeds:
        fingerprint = seed["semanticFingerprint"]
        if fingerprint in seen:
            skipped += 1
            continue
        seen.add(fingerprint)
        deduplicated.append(seed)
    return deduplicated, skipped


def render_markdown(
    analyses: list[dict[str, Any]],
    manifest: dict[str, Any],
    top_groups: dict[str, int],
) -> str:
    lines = [
        "# Normalization And Synthesis Plan",
        "",
        f"- Generated at: `{manifest['generated_at']}`",
        f"- Analysis version: `{manifest['analysis_version']}`",
        f"- Source registry fingerprint: `{manifest['source_registry_fingerprint']}`",
        f"- Target model: `{manifest['target_model']}`",
        f"- Hugging Face datasets analyzed: `{manifest['hf_dataset_count']}`",
        f"- Local retained sources noted: `{manifest['local_source_count']}`",
        f"- Sample normalized seeds: `{manifest['sample_seed_count']}`",
        f"- Sample batch requests: `{manifest['sample_batch_request_count']}`",
        f"- Sample seeds deduplicated away: `{manifest.get('deduplicated_seed_count', 0)}`",
        "",
        "## Group Counts",
        "",
    ]
    for group, count in sorted(top_groups.items()):
        lines.append(f"- `{group}`: {count}")

    lines.extend(["", "## Dataset Plans", ""])

    for analysis in analyses:
        lines.append(f"### {analysis['name']}")
        lines.append("")
        lines.append(f"- Kind: `{analysis['kind']}`")
        lines.append(f"- Group: `{analysis['group']}`")
        lines.append(f"- Bucket: `{analysis['processingBucket']}`")
        lines.append(f"- Analysis Status: `{analysis['analysisStatus']}`")
        if analysis.get("inferredShape"):
            lines.append(f"- Inferred Shape: `{analysis['inferredShape']}`")
        if analysis.get("transformFamily"):
            lines.append(f"- Transform Family: `{analysis['transformFamily']}`")
        if analysis.get("targetBehavior"):
            lines.append(f"- Target Behavior: `{analysis['targetBehavior']}`")
        if "shouldTriggerScamDefense" in analysis:
            lines.append(f"- Should Trigger Scam Defense: `{analysis['shouldTriggerScamDefense']}`")
        if analysis.get("sampleFiles"):
            lines.append(f"- Sample Files: `{', '.join(analysis['sampleFiles'][:4])}`")
        if analysis.get("sampleColumns"):
            lines.append(f"- Sample Columns: `{', '.join(analysis['sampleColumns'][:12])}`")
        if analysis.get("notes"):
            for note in analysis["notes"][:4]:
                lines.append(f"- Note: {note}")
        if analysis.get("warnings"):
            for note in analysis["warnings"][:3]:
                lines.append(f"- Warning: {note}")
        plan = analysis.get("normalizationPlan")
        if isinstance(plan, dict):
            for step in plan.get("planSteps", [])[:4]:
                lines.append(f"- Step: {step}")
            for check in plan.get("validationChecks", [])[:3]:
                lines.append(f"- Validate: {check}")
        lines.append("")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze retained sources and prepare sample synthesis batch files.")
    parser.add_argument("--sample-rows", type=int, default=DEFAULT_SAMPLE_ROWS)
    parser.add_argument("--sample-seeds-per-dataset", type=int, default=DEFAULT_SAMPLE_SEEDS_PER_DATASET)
    parser.add_argument("--sample-batch-per-dataset", type=int, default=DEFAULT_SAMPLE_BATCH_PER_DATASET)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    PROCESS_ROOT.mkdir(parents=True, exist_ok=True)
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))

    analyses: list[dict[str, Any]] = []
    sample_seeds: list[dict[str, Any]] = []
    analyses_by_name: dict[str, dict[str, Any]] = {}

    for record in registry["records"]:
        if record["kind"] in {"huggingface_dataset", "github_repo"}:
            analysis, seeds = analyze_dataset_record(record, args.sample_rows, args.sample_seeds_per_dataset)
        else:
            analysis, seeds = analyze_local_record(record, args.sample_rows, args.sample_seeds_per_dataset)
        analyses.append(analysis)
        analyses_by_name[analysis["name"]] = analysis
        sample_seeds.extend(seeds)

    if CANONICAL_DATASET_ALIASES:
        alias_names = set(CANONICAL_DATASET_ALIASES)
        filtered_seeds: list[dict[str, Any]] = []
        for seed in sample_seeds:
            if seed["sourceDataset"] in alias_names:
                continue
            filtered_seeds.append(seed)
        sample_seeds = filtered_seeds

        for analysis in analyses:
            canonical = CANONICAL_DATASET_ALIASES.get(analysis["name"])
            if not canonical:
                continue
            analysis["analysisStatus"] = "duplicate_alias"
            analysis["analysisScope"] = "duplicate_source"
            analysis["canonicalDataset"] = canonical
            analysis.setdefault("notes", []).append(
                f"Exact duplicate of {canonical}; retain as a source snapshot but skip redundant synthesis."
            )

    sample_seeds, deduplicated_seed_count = deduplicate_seeds_by_fingerprint(sample_seeds)

    batch_requests = build_batch_requests(
        analyses_by_name=analyses_by_name,
        sample_seeds=sample_seeds,
        sample_batch_per_dataset=args.sample_batch_per_dataset,
        model=args.model,
    )

    registry_fingerprint = stable_hash(registry)
    manifest = {
        "generated_at": now_iso(),
        "analysis_version": ANALYSIS_VERSION,
        "source_registry_path": str(REGISTRY_PATH),
        "source_registry_fingerprint": registry_fingerprint,
        "target_model": args.model,
        "hf_dataset_count": sum(1 for item in analyses if item["kind"] == "huggingface_dataset"),
        "github_repo_count": sum(1 for item in analyses if item["kind"] == "github_repo"),
        "local_source_count": sum(1 for item in analyses if item["kind"] == "local_retained_source"),
        "sample_seed_count": len(sample_seeds),
        "sample_batch_request_count": len(batch_requests),
        "duplicate_alias_count": sum(1 for item in analyses if item.get("analysisStatus") == "duplicate_alias"),
        "deduplicated_seed_count": deduplicated_seed_count,
        "output_fingerprint": stable_hash(
            {
                "analysis_version": ANALYSIS_VERSION,
                "registry": registry_fingerprint,
                "model": args.model,
                "sample_rows": args.sample_rows,
                "sample_seeds_per_dataset": args.sample_seeds_per_dataset,
                "sample_batch_per_dataset": args.sample_batch_per_dataset,
            }
        ),
    }

    analyses.sort(key=lambda item: (item["group"], item["name"].lower()))
    sample_seeds.sort(
        key=lambda item: (
            item["datasetGroup"],
            item["sourceDataset"],
            int(item.get("seedSelectionRank", 0)),
            item["seedId"],
        )
    )

    (PROCESS_ROOT / "analysis.json").write_text(
        json.dumps({"manifest": manifest, "datasets": analyses}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with (PROCESS_ROOT / "sample-normalized-seeds.jsonl").open("w", encoding="utf-8") as handle:
        for item in sample_seeds:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    with (PROCESS_ROOT / "groq-sample-batch.jsonl").open("w", encoding="utf-8") as handle:
        for item in batch_requests:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    (PROCESS_ROOT / "groq-sample-batch.manifest.json").write_text(
        json.dumps(
            {
                **manifest,
                "request_count": len(batch_requests),
                "schema_name": "babylon_synthesis_script",
                "schema_mode": "json_schema_strict",
                "batch_api_url": "https://api.groq.com/openai/v1/batches",
                "input_file_purpose": "batch",
                "notes": [
                    "Prepared for Groq Batch API JSONL submission.",
                    "Safe for idempotent regeneration because the output fingerprint is source-registry and config derived.",
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    group_counts = Counter(item["group"] for item in analyses)
    (PROCESS_ROOT / "analysis.md").write_text(
        render_markdown(analyses=analyses, manifest=manifest, top_groups=dict(group_counts)),
        encoding="utf-8",
    )
    (PROCESS_ROOT / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"analysis written to {PROCESS_ROOT / 'analysis.json'}")
    print(f"sample seeds written to {PROCESS_ROOT / 'sample-normalized-seeds.jsonl'}")
    print(f"sample batch written to {PROCESS_ROOT / 'groq-sample-batch.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
