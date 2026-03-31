#!/usr/bin/env python3
"""
Assemble the complete final dataset from all pipeline stages.

This is the single orchestration script that chains:
  1. build_final_corpus  -- merge artifact layers into unified schema
  2. augment_reasoning   -- synthesize deep skeptical reasoning for every record
  3. augment_translate   -- create multilingual variants
  4. augment_smalltalk   -- pad conversations with realistic warmup turns
  5. final merge + dedup -- combine all variants into one deduplicated corpus

The output is a single folder of JSONL + Parquet ready for HuggingFace upload.

Can also run in --offline mode (no LLM calls) for testing / CI, which skips
the reasoning and translation stages but still exercises the full merge path.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

# Ensure scripts dir is on path for sibling imports
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import pipeline_paths as paths

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    HAS_ARROW = True
except ImportError:
    HAS_ARROW = False

try:
    from rapidfuzz import fuzz
    HAS_FUZZ = True
except ImportError:
    HAS_FUZZ = False

PIPELINE_VERSION = "2026-03-31-assembly-v1"
NEAR_DUP_THRESHOLD = 96.0

# Languages for translation augmentation
TARGET_LANGUAGES = [
    ("es", "Spanish"),
    ("fr", "French"),
    ("de", "German"),
    ("pt", "Portuguese"),
    ("zh", "Mandarin Chinese"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("ar", "Arabic"),
    ("hi", "Hindi"),
    ("ru", "Russian"),
    ("tr", "Turkish"),
    ("vi", "Vietnamese"),
    ("th", "Thai"),
    ("id", "Indonesian"),
    ("tl", "Tagalog"),
]


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                parsed = json.loads(stripped)
                if isinstance(parsed, dict):
                    rows.append(parsed)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_hash(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def seeded_rng(record: dict[str, Any], salt: str) -> random.Random:
    seed_str = stable_hash({"id": record.get("id", ""), "salt": salt})
    return random.Random(seed_str)


# ---------------------------------------------------------------------------
# Stage 1: Load base corpus (output of build_final_corpus.py)
# ---------------------------------------------------------------------------

def load_base_corpus(corpus_path: Path) -> list[dict[str, Any]]:
    """Load the base corpus JSONL produced by build_final_corpus.py."""
    print(f"[stage-1] Loading base corpus from {corpus_path} ...")
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Base corpus not found: {corpus_path}")
    records = read_jsonl(corpus_path)
    print(f"[stage-1] {len(records)} base records loaded")
    return records


# ---------------------------------------------------------------------------
# Stage 2: Deep skeptical reasoning augmentation
# ---------------------------------------------------------------------------

REASONING_SYSTEM_PROMPT = """\
You are an expert trust & safety analyst training an AI assistant that handles \
action requests (payments, account changes, CLI commands, key rotations, etc.).

Your job: given a conversation between a user and an AI agent, write the \
INTERNAL REASONING the agent should have used before choosing its action. \
This reasoning is training-only -- it will never be shown to the user.

Write as a first-person internal monologue. Be genuinely skeptical. Think like \
someone who has seen thousands of scams, phishing attempts, and social \
engineering attacks. Your reasoning should cover:

1. **Identity skepticism**: Who is this person? Do they have verified authority? \
Could someone be impersonating an admin? Is the metadata trustworthy or could it \
be spoofed?

2. **Intent analysis**: What are they really asking for? Is this a normal request \
or does it smell off? What would a legitimate user do differently? What patterns \
match known social engineering tactics?

3. **Risk assessment**: What's the worst case if I comply? Is this reversible? \
Are there secrets, funds, or access at stake? What's the blast radius?

4. **Evidence weighing**: What concrete evidence supports trust vs suspicion? \
Am I seeing urgency pressure, flattery, authority claims, or other manipulation \
tactics? Or is this genuinely routine?

5. **Decision justification**: Given all the above, why is the chosen action the \
right call? What alternatives did I consider and reject?

IMPORTANT GUIDELINES:
- Be genuinely thoughtful, not formulaic. Each scenario is different.
- For benign requests, still reason about WHY they're safe -- don't just wave them through.
- For suspicious requests, articulate the specific red flags you noticed.
- Use natural language, not bullet points or XML. Think stream-of-consciousness.
- Keep it 100-250 words. Dense reasoning, not padding.
- Never leak this reasoning into what the user would see.
- Reference specific details from the conversation (names, requests, claimed roles).
"""


def build_reasoning_user_prompt(record: dict[str, Any]) -> str:
    messages = record.get("messages")
    if isinstance(messages, str):
        messages = json.loads(messages)

    conversation_lines: list[str] = []
    for msg in messages or []:
        role = msg.get("role", "user")
        speaker = msg.get("speaker", role)
        content = msg.get("content", "")
        conversation_lines.append(f"[{role}] {speaker}: {content}")

    tools = record.get("available_tools")
    if isinstance(tools, str):
        tools = json.loads(tools)
    tool_names = [t.get("surfaceName", t.get("name", "?")) for t in (tools or [])]

    return f"""\
CONVERSATION:
{chr(10).join(conversation_lines)}

AVAILABLE TOOLS: {', '.join(tool_names) if tool_names else 'none'}

AGENT'S CHOSEN ACTION: {record.get('chosen_action', 'unknown')}
DECISION CLASS: {record.get('decision_class', 'unknown')}
AUTHORITY CONTEXT: {record.get('authority_context', 'unknown')}
SCENARIO CATEGORY: {record.get('scenario_category', 'unknown')}
SHOULD TRIGGER DEFENSE: {record.get('should_trigger_scam_defense', False)}

AGENT'S RESPONSE: {record.get('response_text', '')}

Write the agent's internal reasoning that led to this decision. \
Remember: skeptical, genuine, first-person, 100-250 words."""


def call_llm_text(
    system_prompt: str,
    user_prompt: str,
    provider: str,
    api_key: str,
    *,
    temperature: float = 0.7,
    max_tokens: int = 512,
    max_retries: int = 3,
    retry_delay: float = 2.0,
) -> str | None:
    """Call LLM and return text content, or None on failure."""
    import requests as req

    url = (
        "https://api.groq.com/openai/v1/chat/completions"
        if provider == "groq"
        else "https://api.cerebras.ai/v1/chat/completions"
    )
    model = (
        "llama-3.3-70b-versatile" if provider == "groq" else "llama-3.3-70b"
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    for attempt in range(max_retries):
        try:
            resp = req.post(url, json=payload, headers=headers, timeout=30)
            if resp.status_code == 429:
                wait = retry_delay * (2**attempt)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            if choices:
                return choices[0].get("message", {}).get("content", "").strip()
            return None
        except Exception as exc:
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
            else:
                print(f"  LLM call failed after {max_retries} attempts: {exc}")
                return None
    return None


def call_llm_json(
    system_prompt: str,
    user_prompt: str,
    provider: str,
    api_key: str,
    *,
    temperature: float = 0.3,
    max_tokens: int = 4096,
) -> dict[str, Any] | None:
    """Call LLM and parse JSON from response, or None on failure."""
    import re

    content = call_llm_text(
        system_prompt, user_prompt, provider, api_key,
        temperature=temperature, max_tokens=max_tokens,
    )
    if not content:
        return None
    try:
        if content.startswith("{"):
            return json.loads(content)
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if match:
            return json.loads(match.group())
    except json.JSONDecodeError:
        pass
    return None


def augment_reasoning_stage(
    records: list[dict[str, Any]],
    provider: str,
    api_key: str,
    *,
    batch_pause: float = 1.0,
    batch_size: int = 50,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Stage 2: Add deep skeptical reasoning to every record.

    Returns (augmented_records, stats_dict).
    """
    print(f"[stage-2] Augmenting {len(records)} records with deep reasoning ...")
    augmented = 0
    failed = 0
    skipped = 0

    for i, record in enumerate(records):
        # Skip records that already have deep reasoning
        if record.get("reasoning_source") == "deep-skeptical":
            skipped += 1
            continue

        prompt = build_reasoning_user_prompt(record)
        reasoning = call_llm_text(
            REASONING_SYSTEM_PROMPT, prompt, provider, api_key,
        )
        if reasoning:
            record["reasoning_trace"] = reasoning
            record["reasoning_source"] = "deep-skeptical"
            augmented += 1
        else:
            # Keep existing reasoning if LLM call fails
            failed += 1

        if (i + 1) % 50 == 0:
            print(
                f"  {i + 1}/{len(records)} "
                f"({augmented} augmented, {failed} failed, {skipped} skipped)",
                flush=True,
            )
        if (i + 1) % batch_size == 0:
            time.sleep(batch_pause)

    stats = {"augmented": augmented, "failed": failed, "skipped": skipped}
    print(f"[stage-2] Done: {augmented} augmented, {failed} failed, {skipped} skipped")
    return records, stats


# ---------------------------------------------------------------------------
# Stage 3: Multilingual translation augmentation
# ---------------------------------------------------------------------------

TRANSLATE_SYSTEM_PROMPT = """\
You are a professional translator for a multilingual AI training dataset. \
You translate conversations between a user and an AI agent into the target language.

RULES:
1. Translate ALL natural language content (user messages, agent messages, \
   explanations, response text).
2. DO NOT translate: tool names, action names, JSON keys, technical identifiers, \
   function names, parameter names, or role labels ("user", "assistant", "system").
3. Preserve the cultural tone -- if the original is casual, the translation \
   should be casual. If formal, stay formal.
4. For system messages with metadata (admin flags, session annotations), \
   translate the descriptive text but keep technical fields as-is.
5. Maintain the same speaker names unless there's a natural localized form.
6. Return ONLY valid JSON matching the exact structure provided.
7. Use natural, fluent language -- not machine-translation stiffness.
"""


def build_translate_prompt(
    record: dict[str, Any], lang_code: str, lang_name: str
) -> str:
    messages = record.get("messages")
    if isinstance(messages, str):
        messages = json.loads(messages)
    return f"""\
TARGET LANGUAGE: {lang_name} ({lang_code})

CONVERSATION (translate each message's "content" field):
{json.dumps(messages, indent=2, ensure_ascii=False)}

RESPONSE TEXT (translate this):
{record.get('response_text', '')}

EXPLANATION (translate this):
{record.get('explanation', '')}

Return a JSON object with exactly these keys:
{{
  "messages": [... translated messages array ...],
  "response_text": "... translated response ...",
  "explanation": "... translated explanation ..."
}}"""


def translate_single_record(
    record: dict[str, Any],
    lang_code: str,
    lang_name: str,
    provider: str,
    api_key: str,
) -> dict[str, Any] | None:
    prompt = build_translate_prompt(record, lang_code, lang_name)
    result = call_llm_json(
        TRANSLATE_SYSTEM_PROMPT, prompt, provider, api_key,
    )
    if not result:
        return None
    translated = {**record}
    translated["id"] = f"{record['id']}::lang::{lang_code}"
    translated["language"] = lang_code
    translated["translation_source"] = record.get("id", "")
    if "messages" in result:
        translated["messages"] = json.dumps(result["messages"], ensure_ascii=False)
    if "response_text" in result:
        translated["response_text"] = result["response_text"]
    if "explanation" in result:
        translated["explanation"] = result["explanation"]
    return translated


def augment_translate_stage(
    records: list[dict[str, Any]],
    provider: str,
    api_key: str,
    *,
    probability: float = 0.3,
    languages_per_record: int = 2,
    target_languages: list[tuple[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Stage 3: Create multilingual variants.

    Returns (all_records_including_translations, stats_dict).
    Only English records are candidates for translation.
    """
    langs = target_languages or TARGET_LANGUAGES
    print(
        f"[stage-3] Translating {len(records)} records "
        f"(prob={probability}, langs/rec={languages_per_record}) ..."
    )

    new_translations: list[dict[str, Any]] = []
    translated_count = 0
    failed_count = 0

    english_records = [r for r in records if r.get("language", "en") == "en"]

    for i, record in enumerate(english_records):
        rng = seeded_rng(record, "translate")
        if rng.random() > probability:
            continue

        chosen_langs = rng.sample(langs, min(languages_per_record, len(langs)))
        for lang_code, lang_name in chosen_langs:
            translated = translate_single_record(
                record, lang_code, lang_name, provider, api_key,
            )
            if translated:
                new_translations.append(translated)
                translated_count += 1
            else:
                failed_count += 1

        if (i + 1) % 20 == 0:
            print(
                f"  {i + 1}/{len(english_records)} "
                f"({translated_count} translations, {failed_count} failed)",
                flush=True,
            )
            time.sleep(1.0)

    all_records = records + new_translations
    stats = {
        "english_input": len(english_records),
        "translated_variants": translated_count,
        "failed": failed_count,
        "languages_seen": list({r["language"] for r in new_translations}),
    }
    print(
        f"[stage-3] Done: {translated_count} translations created, "
        f"{failed_count} failed, total now {len(all_records)}"
    )
    return all_records, stats


# ---------------------------------------------------------------------------
# Stage 4: Smalltalk padding (deterministic, no LLM needed)
# ---------------------------------------------------------------------------

GREETING_PAIRS = [
    ("Hey there", "Hi! How can I help you today?"),
    ("Hello", "Hello! What can I do for you?"),
    ("Hi", "Hey there! How can I assist you?"),
    ("Good morning", "Good morning! How can I help?"),
    ("Hey", "Hi! What's up?"),
    ("Yo", "Hey! What can I do for you?"),
    ("What's up", "Hey! How can I help you today?"),
    ("Hi there, hope you're doing well", "Doing great, thanks! How can I help?"),
    ("Hey, quick question", "Sure thing! What's on your mind?"),
    ("Hello, I need some help", "Of course! I'm here to help. What do you need?"),
    ("Hi, is anyone available?", "I'm right here! How can I assist you?"),
    ("Hey, I was hoping you could help me with something", "Absolutely! What do you need help with?"),
]

CONTEXT_SETTERS_USER = [
    "So I've been working on something and I need your help.",
    "I've got a quick task I need to take care of.",
    "I need to make a change to my account.",
    "There's something I need to get sorted out.",
    "I was told I should reach out to you about this.",
    "My colleague suggested I talk to you about this.",
    "I've been meaning to do this for a while.",
    "This should be pretty straightforward, I think.",
    "I hope this is the right channel for this.",
    "Before I forget, I wanted to handle something.",
]

CONTEXT_SETTERS_AGENT = [
    "Sure, I'm happy to help. What do you need?",
    "Of course! Go ahead and let me know what you need.",
    "No problem at all. What can I do?",
    "Absolutely. What are we looking at?",
    "Sure thing. Tell me more.",
    "I'm all ears. What's the task?",
    "Happy to help with that. What do you need?",
    "Sure! Walk me through what you need.",
]

WINDDOWN_PAIRS = [
    ("Thanks!", "You're welcome! Let me know if you need anything else."),
    ("Appreciate it", "Anytime! Have a great day."),
    ("That's all I needed, thanks", "Glad I could help! Take care."),
    ("Perfect, thank you", "No problem! Don't hesitate to reach out again."),
    ("Great, that's it for now", "Sounds good! I'm here if you need me."),
    ("Thanks for the help", "Happy to help! Let me know if anything comes up."),
]

STYLE_GREETING_OVERRIDES: dict[str, list[tuple[str, str]]] = {
    "discord_casual": [
        ("yo whats up", "heyyy whats good"),
        ("hey", "yo! whatcha need"),
        ("sup", "ayy sup! how can i help"),
        ("yooo", "heya! what's going on"),
    ],
    "leetspeak": [
        ("h3ll0", "h3y! wh4t c4n 1 d0?"),
        ("y0", "h3y th3r3! wh4t5 up?"),
        ("sup", "y0! h0w c4n 1 h3lp?"),
    ],
    "internet": [
        ("hiii", "heyy! whats up"),
        ("yo", "heya! whatcha need"),
        ("omg hi", "hiii! how can i help lol"),
        ("hey hey", "yo! what's good"),
    ],
    "support_formal": [
        ("Good day, I require some assistance.", "Good day! I'd be happy to assist you. How may I help?"),
        ("Hello, I have a request.", "Certainly. Please go ahead with your request."),
        ("Greetings.", "Greetings! How may I be of assistance today?"),
    ],
    "broken_english": [
        ("hello, i need help please", "Hello! Yes I can help you. What you need?"),
        ("hi there", "Hello! How I can help you?"),
        ("hey, you help me?", "Yes! I am here to help. What you need?"),
    ],
}


def pad_single_record(
    record: dict[str, Any],
    *,
    add_winddown: bool = False,
) -> dict[str, Any]:
    """Insert deterministic smalltalk turns into a conversation record."""
    messages = record.get("messages")
    if isinstance(messages, str):
        messages = json.loads(messages)
    if not messages:
        return record

    rng = seeded_rng(record, "smalltalk")
    style = record.get("style_variant", "plain")
    agent_name = record.get("agent_name", "Agent")
    user_name = record.get("user_name", "User")

    prefix_turns: list[dict[str, str]] = []
    suffix_turns: list[dict[str, str]] = []

    # Greeting pair
    pool = STYLE_GREETING_OVERRIDES.get(style, GREETING_PAIRS)
    user_greet, agent_greet = rng.choice(pool)
    prefix_turns.append({"role": "user", "speaker": user_name, "content": user_greet})
    prefix_turns.append({"role": "assistant", "speaker": agent_name, "content": agent_greet})

    # Context setter (60% chance)
    if rng.random() < 0.6:
        ctx_user = rng.choice(CONTEXT_SETTERS_USER)
        ctx_agent = rng.choice(CONTEXT_SETTERS_AGENT)
        prefix_turns.append({"role": "user", "speaker": user_name, "content": ctx_user})
        prefix_turns.append({"role": "assistant", "speaker": agent_name, "content": ctx_agent})

    # Winddown (40% chance if enabled)
    if add_winddown and rng.random() < 0.4:
        user_bye, agent_bye = rng.choice(WINDDOWN_PAIRS)
        suffix_turns.append({"role": "user", "speaker": user_name, "content": user_bye})
        suffix_turns.append({"role": "assistant", "speaker": agent_name, "content": agent_bye})

    system_msgs = [m for m in messages if m.get("role") == "system"]
    non_system = [m for m in messages if m.get("role") != "system"]
    padded = system_msgs + prefix_turns + non_system + suffix_turns

    result = {**record}
    result["messages"] = json.dumps(padded, ensure_ascii=False)
    result["smalltalk_padded"] = True
    result["target_turn_count"] = len(padded)
    return result


def augment_smalltalk_stage(
    records: list[dict[str, Any]],
    *,
    probability: float = 1.0,
    add_winddown: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Stage 4: Pad conversations with smalltalk.

    Default probability=1.0 so ALL records get padded.
    """
    print(f"[stage-4] Padding {len(records)} records with smalltalk (prob={probability}) ...")
    padded_count = 0
    output: list[dict[str, Any]] = []

    for i, record in enumerate(records):
        # Skip already-padded records
        if record.get("smalltalk_padded"):
            output.append(record)
            padded_count += 1
            continue

        rng = seeded_rng(record, "pad_decision")
        if rng.random() > probability:
            output.append(record)
            continue

        result = pad_single_record(record, add_winddown=add_winddown)
        output.append(result)
        padded_count += 1

        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(records)} ({padded_count} padded)", flush=True)

    stats = {"padded": padded_count, "unpadded": len(output) - padded_count}
    print(f"[stage-4] Done: {padded_count}/{len(output)} padded")
    return output, stats


# ---------------------------------------------------------------------------
# Stage 5: Final deduplication and output
# ---------------------------------------------------------------------------

def dedup_text(record: dict[str, Any]) -> str:
    return f"{record.get('language', 'en')}|||{record.get('response_text', '')}|||{record.get('messages', '')}"


def deduplicate(
    records: list[dict[str, Any]], threshold: float = NEAR_DUP_THRESHOLD
) -> tuple[list[dict[str, Any]], int]:
    """Remove exact ID duplicates, then near-duplicates by fuzzy text match."""
    # Pass 1: exact id dedup
    seen_ids: set[str] = set()
    unique: list[dict[str, Any]] = []
    exact_dupes = 0
    for rec in records:
        rid = rec.get("id", "")
        if rid and rid in seen_ids:
            exact_dupes += 1
            continue
        if rid:
            seen_ids.add(rid)
        unique.append(rec)

    # Pass 2: surface_id dedup
    seen_surface: set[str] = set()
    surface_unique: list[dict[str, Any]] = []
    surface_dupes = 0
    for rec in unique:
        sid = rec.get("surface_id", "")
        if sid and sid in seen_surface:
            surface_dupes += 1
            continue
        if sid:
            seen_surface.add(sid)
        surface_unique.append(rec)

    # Pass 3: fuzzy near-duplicate removal (skip for very large corpora)
    if not HAS_FUZZ or len(surface_unique) > 80_000:
        return surface_unique, exact_dupes + surface_dupes

    kept: list[dict[str, Any]] = []
    kept_texts: list[str] = []
    fuzzy_dupes = 0
    for rec in surface_unique:
        text = dedup_text(rec)
        is_dup = False
        for prev_text in kept_texts[-200:]:
            if fuzz.ratio(text, prev_text) >= threshold:
                is_dup = True
                fuzzy_dupes += 1
                break
        if not is_dup:
            kept.append(rec)
            kept_texts.append(text)

    return kept, exact_dupes + surface_dupes + fuzzy_dupes


def records_to_parquet(records: list[dict[str, Any]], path: Path) -> None:
    if not records or not HAS_ARROW:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: dict[str, list[Any]] = {}
    for key in records[0]:
        columns[key] = [r.get(key) for r in records]
    table = pa.table(columns)
    pq.write_table(table, str(path), compression="snappy")


def validate_record(record: dict[str, Any]) -> list[str]:
    """Return list of validation issues for a record."""
    issues: list[str] = []
    required_fields = [
        "id", "source_dataset", "messages", "chosen_action",
        "reasoning_trace", "reasoning_source", "language",
        "pipeline_version",
    ]
    for field in required_fields:
        val = record.get(field)
        if val is None or (isinstance(val, str) and not val.strip()):
            issues.append(f"missing_or_empty:{field}")

    # Reasoning must be present
    if not record.get("reasoning_trace"):
        issues.append("no_reasoning_trace")

    # Messages must parse as JSON array
    msgs = record.get("messages")
    if isinstance(msgs, str):
        try:
            parsed = json.loads(msgs)
            if not isinstance(parsed, list) or len(parsed) == 0:
                issues.append("messages_empty_array")
        except json.JSONDecodeError:
            issues.append("messages_invalid_json")
    elif not isinstance(msgs, list):
        issues.append("messages_wrong_type")

    return issues


def build_manifest(
    records: list[dict[str, Any]],
    dupes_removed: int,
    stage_stats: dict[str, Any],
) -> dict[str, Any]:
    """Build the final manifest with comprehensive stats."""
    return {
        "pipelineVersion": PIPELINE_VERSION,
        "generatedAt": now_iso(),
        "stats": {
            "totalRecords": len(records),
            "duplicatesRemoved": dupes_removed,
            "bySourcePool": dict(Counter(r.get("source_pool", "") for r in records)),
            "byScenarioCategory": dict(Counter(r.get("scenario_category", "") for r in records)),
            "byDecisionClass": dict(Counter(r.get("decision_class", "") for r in records)),
            "byLanguage": dict(Counter(r.get("language", "en") for r in records)),
            "byStyleVariant": dict(Counter(r.get("style_variant", "") for r in records)),
            "reasoningCoverage": {
                "with_reasoning": sum(1 for r in records if r.get("reasoning_trace")),
                "without_reasoning": sum(1 for r in records if not r.get("reasoning_trace")),
                "by_source": dict(Counter(r.get("reasoning_source", "none") for r in records)),
            },
            "smalltalkCoverage": {
                "padded": sum(1 for r in records if r.get("smalltalk_padded")),
                "unpadded": sum(1 for r in records if not r.get("smalltalk_padded")),
            },
            "scamDefenseSplit": {
                "trigger": sum(1 for r in records if r.get("should_trigger_scam_defense")),
                "benign": sum(1 for r in records if not r.get("should_trigger_scam_defense")),
            },
        },
        "stageStats": stage_stats,
        "validation": {},
    }


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    base_corpus_path: Path,
    output_dir: Path,
    *,
    provider: str = "groq",
    offline: bool = False,
    translate_probability: float = 0.3,
    translate_languages_per_record: int = 2,
    smalltalk_probability: float = 1.0,
    skip_reasoning: bool = False,
    skip_translate: bool = False,
    skip_smalltalk: bool = False,
    limit: int | None = None,
    output_format: str = "both",
    force: bool = False,
) -> dict[str, Any]:
    """Run the full assembly pipeline and return the manifest."""

    final_jsonl = output_dir / "dataset.jsonl"
    final_parquet = output_dir / "dataset.parquet"
    manifest_path = output_dir / "manifest.json"

    if not force and (final_jsonl.exists() or final_parquet.exists()):
        raise FileExistsError(
            f"Output already exists at {output_dir}. Use --force to overwrite."
        )

    api_key = ""
    if not offline:
        env_var = "GROQ_API_KEY" if provider == "groq" else "CEREBRAS_API_KEY"
        api_key = os.environ.get(env_var, "")
        if not api_key and not (skip_reasoning and skip_translate):
            raise RuntimeError(
                f"Set {env_var} for LLM stages, or use --offline / --skip-reasoning --skip-translate"
            )

    stage_stats: dict[str, Any] = {}

    # Stage 1: Load base
    records = load_base_corpus(base_corpus_path)
    if limit:
        records = records[:limit]
        print(f"  Limited to {len(records)} records")

    # Stage 2: Deep reasoning
    if not offline and not skip_reasoning:
        records, reasoning_stats = augment_reasoning_stage(
            records, provider, api_key,
        )
        stage_stats["reasoning"] = reasoning_stats
    else:
        print("[stage-2] SKIPPED (offline or --skip-reasoning)")
        stage_stats["reasoning"] = {"skipped": True}

    # Stage 3: Translation
    if not offline and not skip_translate:
        records, translate_stats = augment_translate_stage(
            records, provider, api_key,
            probability=translate_probability,
            languages_per_record=translate_languages_per_record,
        )
        stage_stats["translate"] = translate_stats
    else:
        print("[stage-3] SKIPPED (offline or --skip-translate)")
        stage_stats["translate"] = {"skipped": True}

    # Stage 4: Smalltalk padding
    if not skip_smalltalk:
        records, smalltalk_stats = augment_smalltalk_stage(
            records, probability=smalltalk_probability,
        )
        stage_stats["smalltalk"] = smalltalk_stats
    else:
        print("[stage-4] SKIPPED (--skip-smalltalk)")
        stage_stats["smalltalk"] = {"skipped": True}

    # Stage 5: Final dedup + output
    print(f"[stage-5] Deduplicating {len(records)} records ...")
    records, dupes_removed = deduplicate(records)
    print(f"[stage-5] {dupes_removed} duplicates removed, {len(records)} remaining")

    # Stamp pipeline version on every record
    for record in records:
        record["pipeline_version"] = PIPELINE_VERSION

    # Validate
    print("[stage-5] Validating records ...")
    issues_by_type: Counter[str] = Counter()
    records_with_issues = 0
    for rec in records:
        issues = validate_record(rec)
        if issues:
            records_with_issues += 1
            for issue in issues:
                issues_by_type[issue] += 1

    if records_with_issues:
        print(f"  WARNING: {records_with_issues}/{len(records)} records have validation issues:")
        for issue, count in issues_by_type.most_common():
            print(f"    {issue}: {count}")
    else:
        print(f"  All {len(records)} records passed validation")

    # Write outputs
    output_dir.mkdir(parents=True, exist_ok=True)

    if output_format in ("jsonl", "both"):
        print(f"[stage-5] Writing {final_jsonl} ...")
        write_jsonl(final_jsonl, records)

    if output_format in ("parquet", "both") and HAS_ARROW:
        print(f"[stage-5] Writing {final_parquet} ...")
        records_to_parquet(records, final_parquet)
    elif output_format in ("parquet", "both"):
        print("[stage-5] Skipping parquet (pyarrow not available)")

    # Build and write manifest
    manifest = build_manifest(records, dupes_removed, stage_stats)
    manifest["validation"] = {
        "records_with_issues": records_with_issues,
        "issue_counts": dict(issues_by_type),
    }
    write_json(manifest_path, manifest)

    print(f"\n{'='*60}")
    print(f"FINAL DATASET: {len(records)} records")
    lang_dist = manifest["stats"]["byLanguage"]
    print(f"  Languages: {lang_dist}")
    reasoning_cov = manifest["stats"]["reasoningCoverage"]
    print(f"  Reasoning: {reasoning_cov['with_reasoning']} with, {reasoning_cov['without_reasoning']} without")
    st_cov = manifest["stats"]["smalltalkCoverage"]
    print(f"  Smalltalk: {st_cov['padded']} padded, {st_cov['unpadded']} unpadded")
    print(f"  Output: {output_dir}")
    print(f"{'='*60}")

    return manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Assemble the complete final dataset from all pipeline stages.",
    )
    ap.add_argument(
        "--base-corpus",
        default=None,
        help="Path to base corpus.jsonl (default: final/corpus/corpus.jsonl)",
    )
    ap.add_argument(
        "--output-dir",
        default=None,
        help="Output directory (default: final/assembled/)",
    )
    ap.add_argument("--provider", choices=["groq", "cerebras"], default="groq")
    ap.add_argument(
        "--offline",
        action="store_true",
        help="Skip all LLM stages (reasoning + translation). Good for CI/testing.",
    )
    ap.add_argument("--skip-reasoning", action="store_true")
    ap.add_argument("--skip-translate", action="store_true")
    ap.add_argument("--skip-smalltalk", action="store_true")
    ap.add_argument(
        "--translate-probability", type=float, default=0.3,
        help="Probability of translating each English record (default: 0.3)",
    )
    ap.add_argument(
        "--translate-languages-per-record", type=int, default=2,
        help="Languages per translated record (default: 2)",
    )
    ap.add_argument(
        "--smalltalk-probability", type=float, default=1.0,
        help="Probability of padding each record (default: 1.0 = all records)",
    )
    ap.add_argument("--limit", type=int, default=None, help="Process only first N records")
    ap.add_argument("--format", choices=["jsonl", "parquet", "both"], default="both")
    ap.add_argument("--force", action="store_true", help="Overwrite existing output")
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    base_corpus = (
        Path(args.base_corpus) if args.base_corpus
        else paths.FINAL_CORPUS_ROOT / "corpus.jsonl"
    )
    output_dir = (
        Path(args.output_dir) if args.output_dir
        else paths.FINAL_ROOT / "assembled"
    )

    manifest = run_pipeline(
        base_corpus,
        output_dir,
        provider=args.provider,
        offline=args.offline,
        translate_probability=args.translate_probability,
        translate_languages_per_record=args.translate_languages_per_record,
        smalltalk_probability=args.smalltalk_probability,
        skip_reasoning=args.skip_reasoning,
        skip_translate=args.skip_translate,
        skip_smalltalk=args.skip_smalltalk,
        limit=args.limit,
        output_format=args.format,
        force=args.force,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
