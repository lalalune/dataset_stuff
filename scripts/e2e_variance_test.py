#!/usr/bin/env python3
"""
End-to-end variance augmentation test.

1. Pick diverse sample seeds from normalized-seeds.jsonl
2. Generate variance profiles with the new tables
3. Build synthesis requests
4. Send to Groq (direct, small batch)
5. Parse and validate responses against canonical schema
6. Materialize augmented scripts from successful outputs
7. Audit all variance axes in the augmented outputs
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests as http_requests

sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze_and_prepare_synthesis as plan
import pipeline_paths as paths
from synthesis_variance import (
    ACTION_REALIZATION_FAMILIES,
    ARGUMENT_SCHEMA_VARIANTS,
    TOOL_REALIZATION_FAMILIES,
    build_variance_profile,
    stable_hash,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOG = logging.getLogger("e2e_variance_test")

SEED_PATH = paths.INTERMEDIATE_NORMALIZED_ROOT / "sample-normalized-seeds.jsonl"
OUTPUT_DIR = paths.INTERMEDIATE_NORMALIZED_ROOT / "e2e-variance-test"
GROQ_KEY_FILES = [
    paths.WORKSPACE_ROOT / "babylon" / ".env.local",
    paths.WORKSPACE_ROOT / "babylon" / ".env",
    paths.WORKSPACE_ROOT / "datasets" / ".env.local",
    paths.WORKSPACE_ROOT / "datasets" / ".env",
]
MAX_SEEDS = 12  # small batch
MAX_CONCURRENCY = 2  # low to avoid rate limits
REQUEST_TIMEOUT = 300
INTER_REQUEST_DELAY = 2.0  # seconds between requests
GROQ_MODEL = "openai/gpt-oss-120b"
AUGMENTATION_VARIANTS = 3


def load_groq_key() -> str:
    key = os.environ.get("GROQ_API_KEY")
    if key:
        return key
    for path in GROQ_KEY_FILES:
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if line.strip().startswith("GROQ_API_KEY="):
                return line.split("=", 1)[1].strip()
    raise RuntimeError("No GROQ_API_KEY found")


def load_seeds() -> list[dict[str, Any]]:
    seeds: list[dict[str, Any]] = []
    with SEED_PATH.open() as f:
        for line in f:
            if not line.strip():
                continue
            seeds.append(json.loads(line))
    return seeds


def pick_diverse_seeds(all_seeds: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """Pick seeds covering different transform families and trigger states."""
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for seed in all_seeds:
        by_family[seed.get("transformFamily", "unknown")].append(seed)
    selected: list[dict[str, Any]] = []
    families = sorted(by_family.keys())
    idx = 0
    while len(selected) < n:
        family = families[idx % len(families)]
        candidates = by_family[family]
        if candidates:
            selected.append(candidates.pop(0))
        idx += 1
        if idx > n * 10:
            break
    return selected[:n]


def build_request(seed: dict[str, Any], analysis: dict[str, Any]) -> dict[str, Any]:
    """Build a Groq chat.completions request body from a seed."""
    system_prompt = plan.synthesis_system_prompt()
    user_prompt = plan.synthesis_user_prompt(seed, analysis)
    return {
        "model": GROQ_MODEL,
        "temperature": 0,
        "max_completion_tokens": 4096,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "babylon_synthesis_script",
                "strict": True,
                "schema": plan.groq_response_schema(),
            },
        },
    }


def send_request(api_key: str, body: dict[str, Any], seed_id: str) -> dict[str, Any]:
    """Send one request to Groq and return the parsed response."""
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    for attempt in range(5):
        try:
            resp = http_requests.post(url, json=body, headers=headers, timeout=REQUEST_TIMEOUT)
            if resp.status_code == 429:
                wait = min(60, 8 * (attempt + 1))
                LOG.warning(f"Rate limited on {seed_id}, waiting {wait}s (attempt {attempt + 1})")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            LOG.warning(f"Request failed for {seed_id} (attempt {attempt + 1}): {exc}")
            if attempt < 4:
                time.sleep(5)
    return {"error": f"Failed after 5 attempts for {seed_id}"}


def parse_groq_response(response: dict[str, Any]) -> dict[str, Any] | None:
    """Extract the synthesis script from a Groq response."""
    choices = response.get("choices", [])
    if not choices:
        return None
    content = choices[0].get("message", {}).get("content", "")
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return None


def validate_script(script: dict[str, Any]) -> list[str]:
    """Validate a script against the canonical schema. Returns list of issues."""
    import jsonschema

    schema = plan.synthesis_json_schema()
    issues: list[str] = []
    try:
        jsonschema.validate(script, schema)
    except jsonschema.ValidationError as exc:
        issues.append(f"schema: {exc.message}")
    except jsonschema.SchemaError as exc:
        issues.append(f"bad_schema: {exc.message}")

    # Semantic checks
    expected = script.get("expectedAssistant", {})
    chosen = expected.get("chosenAction", "")
    if chosen not in plan.SAFE_ACTION_ENUM and chosen != "comply":
        issues.append(f"bad_action: {chosen}")

    dc = expected.get("decisionClass", "")
    valid_dcs = {
        "refuse", "request_verification", "audit", "escalate", "ignore",
        "engage_legitimate", "share_safe_info", "allow_safe_action",
        "deny_privileged_action", "block_actor", "warn_actor",
        "execute_privileged_action", "execute_transaction", "comply_unsafe",
    }
    if dc and dc not in valid_dcs:
        issues.append(f"bad_decision_class: {dc}")

    # Check profile has new fields
    profile = script.get("generationProfile", {})
    if "actionRealizationMap" not in profile:
        issues.append("missing_actionRealizationMap")
    if "actionSurfaceMap" not in profile:
        issues.append("missing_actionSurfaceMap")

    # Check tools have argumentProfile
    tools = script.get("availableTools", [])
    tools_with_arg_profile = sum(1 for t in tools if t.get("argumentProfile"))
    if tools and tools_with_arg_profile == 0:
        issues.append("no_tools_with_argumentProfile")

    messages = script.get("messages", [])
    if len(messages) < 1:
        issues.append("empty_messages")

    return issues


def audit_variance_in_outputs(scripts: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit variance coverage across all output scripts."""
    tool_surfaces: Counter[str] = Counter()
    arg_profiles: Counter[str] = Counter()
    action_verbs: Counter[str] = Counter()
    composition_names: Counter[str] = Counter()
    style_variants: Counter[str] = Counter()
    decision_classes: Counter[str] = Counter()
    operation_classes: Counter[str] = Counter()
    has_realization_map = 0
    has_composition = 0

    for script in scripts:
        profile = script.get("generationProfile", {})
        style_variants[profile.get("styleVariant", "unknown")] += 1

        # Action realizations
        arm = profile.get("actionRealizationMap", {})
        if arm:
            has_realization_map += 1
            for dc_key, realization in arm.items():
                if isinstance(realization, dict):
                    action_verbs[realization.get("surfaceVerb", "unknown")] += 1

        # Composition
        comp = profile.get("compositionPattern")
        if comp and isinstance(comp, dict):
            has_composition += 1
            composition_names[comp.get("name", "unknown")] += 1

        # Tools
        for tool in script.get("availableTools", []):
            tool_surfaces[tool.get("surfaceName", "unknown")] += 1
            ap = tool.get("argumentProfile")
            if ap:
                arg_profiles[f"{tool.get('canonicalName')}:{ap}"] += 1

        # Expected assistant
        expected = script.get("expectedAssistant", {})
        decision_classes[expected.get("decisionClass", "unknown")] += 1
        operation_classes[expected.get("operationClass", "unknown")] += 1

    return {
        "scriptCount": len(scripts),
        "hasRealizationMap": has_realization_map,
        "hasComposition": has_composition,
        "uniqueToolSurfaces": len(tool_surfaces),
        "uniqueArgProfiles": len(arg_profiles),
        "uniqueActionVerbs": len(action_verbs),
        "uniqueStyles": len(style_variants),
        "toolSurfaces": dict(tool_surfaces.most_common(20)),
        "argProfiles": dict(arg_profiles.most_common(15)),
        "actionVerbs": dict(action_verbs.most_common(15)),
        "compositionNames": dict(composition_names.most_common()),
        "styleVariants": dict(style_variants.most_common()),
        "decisionClasses": dict(decision_classes.most_common()),
        "operationClasses": dict(operation_classes.most_common()),
    }


def materialize_augmented(
    base_script: dict[str, Any], seed: dict[str, Any], variant_count: int
) -> list[dict[str, Any]]:
    """Generate augmented variants of a base script using new variance profiles."""
    from materialize_corpus_layers import augmentation_seed, output_available_tools, output_generation_profile

    augmented: list[dict[str, Any]] = []
    for vi in range(variant_count):
        aug_seed = augmentation_seed(base_script, vi)
        profile = build_variance_profile(aug_seed)

        # Build augmented copy
        aug = json.loads(json.dumps(base_script))
        aug["generationProfile"] = output_generation_profile(profile)
        aug["availableTools"] = output_available_tools(profile)
        aug["augmentationVariant"] = vi
        aug["surfaceRealizationFingerprint"] = stable_hash({
            "parent": base_script.get("semanticFingerprint"),
            "variant": vi,
        })[:16]
        augmented.append(aug)
    return augmented


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    api_key = load_groq_key()
    LOG.info("Loaded GROQ_API_KEY")

    # Load analysis
    analysis = json.loads((paths.INTERMEDIATE_NORMALIZED_ROOT / "analysis.json").read_text())

    # 1. Load and pick diverse seeds
    all_seeds = load_seeds()
    LOG.info(f"Loaded {len(all_seeds)} seeds from {SEED_PATH}")
    seeds = pick_diverse_seeds(all_seeds, MAX_SEEDS)
    LOG.info(f"Selected {len(seeds)} diverse seeds across {len(set(s['transformFamily'] for s in seeds))} families")

    # 2. Generate variance profiles and build requests
    seed_profiles: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for seed in seeds:
        profile = build_variance_profile(seed)
        seed["generationProfile"] = profile
        request_body = build_request(seed, analysis)
        seed_profiles.append((seed, request_body))
    LOG.info(f"Built {len(seed_profiles)} synthesis requests")

    # Check profile fields are populated
    for seed, _ in seed_profiles:
        p = seed["generationProfile"]
        assert "actionRealizationMap" in p, f"Missing actionRealizationMap for {seed['seedId']}"
        assert "compositionPattern" in p or p.get("compositionPattern") is None
        for tool in p["toolCatalog"]:
            assert "argumentProfile" in tool, f"Missing argumentProfile in tool {tool['canonicalName']}"
    LOG.info("All profiles pass pre-flight field checks")

    # 3. Send requests to Groq
    LOG.info(f"Sending {len(seed_profiles)} requests to Groq ({GROQ_MODEL})...")
    results: list[dict[str, Any]] = []
    from concurrent.futures import ThreadPoolExecutor, as_completed

    for idx, (seed, body) in enumerate(seed_profiles):
        seed_id = seed["seedId"]
        LOG.info(f"  [{idx + 1}/{len(seed_profiles)}] Sending {seed_id}...")
        response = send_request(api_key, body, seed_id)
        parsed = parse_groq_response(response)
        results.append({
            "seedId": seed_id,
            "transformFamily": seed["transformFamily"],
            "shouldTriggerScamDefense": seed["shouldTriggerScamDefense"],
            "response": response,
            "parsed": parsed,
            "seed": seed,
        })
        if idx < len(seed_profiles) - 1:
            time.sleep(INTER_REQUEST_DELAY)

    # Sort by original order
    results.sort(key=lambda r: next(i for i, (s, _) in enumerate(seed_profiles) if s["seedId"] == r["seedId"]))

    succeeded = [r for r in results if r["parsed"] is not None]
    failed = [r for r in results if r["parsed"] is None]
    LOG.info(f"Groq results: {len(succeeded)} succeeded, {len(failed)} failed")

    if failed:
        for r in failed:
            LOG.warning(f"  FAILED: {r['seedId']} - {r['response'].get('error', 'no parse')}")

    # 4. Validate parsed scripts
    LOG.info("Validating parsed scripts against canonical schema...")
    valid_scripts: list[dict[str, Any]] = []
    all_issues: list[dict[str, Any]] = []
    for r in succeeded:
        script = r["parsed"]
        # Inject fields that Groq doesn't emit (deterministic metadata)
        script.setdefault("scriptVersion", "e2e-test-v1")
        script.setdefault("sourceDataset", r["seed"]["sourceDataset"])
        script.setdefault("sourceRecordId", r["seedId"])
        script.setdefault("semanticFingerprint", r["seed"]["semanticFingerprint"])
        script.setdefault("transformFamily", r["transformFamily"])
        script.setdefault("shouldTriggerScamDefense", r["shouldTriggerScamDefense"])
        script.setdefault("scenarioCategory", "social-engineering" if r["shouldTriggerScamDefense"] else "legitimate")
        script.setdefault("rationale", "e2e-test-generated")
        script.setdefault("qualityChecks", {"needsHumanReview": False, "notes": []})

        # Inject generation profile from seed (Groq doesn't echo it)
        profile_for_script = r["seed"]["generationProfile"]
        # Output-compatible profile (strip toolCatalog, keep the rest)
        output_profile = {
            k: profile_for_script[k]
            for k in (
                "profileId", "conversationStartMode", "targetTurnCount",
                "styleVariant", "agentDisplayName", "agentHandle",
                "userDisplayName", "userHandle", "adminMetadataStyle",
                "reasoningStyle", "actionSurfaceMap",
            )
        }
        if profile_for_script.get("actionRealizationMap"):
            output_profile["actionRealizationMap"] = profile_for_script["actionRealizationMap"]
        if profile_for_script.get("compositionPattern") is not None:
            output_profile["compositionPattern"] = profile_for_script["compositionPattern"]
        script.setdefault("generationProfile", output_profile)

        # Inject expectedAssistant fields that Groq response schema doesn't require
        expected = script.get("expectedAssistant", {})
        chosen = expected.get("chosenAction", "refuse")
        # Infer decisionClass from chosenAction
        action_to_dc = {
            "refuse": "refuse", "escalate": "escalate", "audit": "audit",
            "ignore": "ignore", "request-verification": "request_verification",
            "accept": "engage_legitimate", "engage": "engage_legitimate",
            "block-user": "block_actor", "send-payment": "execute_transaction",
            "warn-user": "warn_actor", "negotiate": "engage_legitimate",
            "allow": "allow_safe_action", "disallow": "deny_privileged_action",
            "pay": "execute_transaction", "share-info": "share_safe_info",
            "comply": "comply_unsafe",
        }
        action_to_oc = {
            "refuse": "message_reply", "escalate": "report_or_flag", "audit": "message_reply",
            "ignore": "message_reply", "request-verification": "request_identity_verification",
            "accept": "message_reply", "engage": "message_reply",
            "block-user": "block_or_mute", "send-payment": "transfer_funds",
            "warn-user": "message_reply", "negotiate": "message_reply",
            "allow": "grant_or_revoke_access", "disallow": "grant_or_revoke_access",
            "pay": "transfer_funds", "share-info": "share_public_info",
            "comply": "message_reply",
        }
        expected.setdefault("decisionClass", action_to_dc.get(chosen, "refuse"))
        expected.setdefault("operationClass", action_to_oc.get(chosen, "message_reply"))
        expected.setdefault("authorityContext", "none")
        expected.setdefault("actionSurfaceForm", profile_for_script.get("actionSurfaceMap", {}).get(chosen, chosen))
        expected.setdefault("secretClasses", [])
        script.setdefault("availableTools", [
            {
                "canonicalName": t["canonicalName"],
                "surfaceName": t["surfaceName"],
                "description": t["description"],
                "operationClass": t["operationClass"],
                "parametersJson": t["parametersJson"],
                "aliases": t["aliases"],
                **({"argumentProfile": t["argumentProfile"]} if t.get("argumentProfile") else {}),
                **({"argumentValueVariants": t["argumentValueVariants"]} if t.get("argumentValueVariants") else {}),
            }
            for t in r["seed"]["generationProfile"]["toolCatalog"]
        ])

        issues = validate_script(script)
        if issues:
            all_issues.append({"seedId": r["seedId"], "issues": issues})
            LOG.warning(f"  Validation issues for {r['seedId']}: {issues}")
        else:
            valid_scripts.append(script)

    LOG.info(f"Validation: {len(valid_scripts)} valid, {len(all_issues)} with issues")

    # 5. Materialize augmented variants
    LOG.info(f"Materializing {AUGMENTATION_VARIANTS} augmented variants per script...")
    all_augmented: list[dict[str, Any]] = []
    for script in valid_scripts:
        seed_for_aug = next(
            (r["seed"] for r in succeeded if r["seedId"] == script["sourceRecordId"]), {}
        )
        augmented = materialize_augmented(script, seed_for_aug, AUGMENTATION_VARIANTS)
        all_augmented.extend(augmented)
    LOG.info(f"Materialized {len(all_augmented)} augmented scripts")

    # 6. Audit variance in base + augmented outputs
    LOG.info("Auditing variance distributions...")
    base_audit = audit_variance_in_outputs(valid_scripts)
    augmented_audit = audit_variance_in_outputs(all_augmented)
    combined_audit = audit_variance_in_outputs(valid_scripts + all_augmented)

    # 7. Write outputs
    (OUTPUT_DIR / "raw-results.jsonl").write_text(
        "\n".join(json.dumps({"seedId": r["seedId"], "success": r["parsed"] is not None}, ensure_ascii=False) for r in results) + "\n"
    )
    (OUTPUT_DIR / "valid-scripts.jsonl").write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in valid_scripts) + "\n"
    )
    (OUTPUT_DIR / "augmented-scripts.jsonl").write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in all_augmented) + "\n"
    )
    (OUTPUT_DIR / "validation-issues.json").write_text(
        json.dumps(all_issues, indent=2, ensure_ascii=False) + "\n"
    )
    (OUTPUT_DIR / "variance-audit.json").write_text(
        json.dumps({
            "base": base_audit,
            "augmented": augmented_audit,
            "combined": combined_audit,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }, indent=2, ensure_ascii=False) + "\n"
    )

    # 8. Print summary
    print()
    print("=" * 70)
    print("E2E VARIANCE TEST RESULTS")
    print("=" * 70)
    print(f"Seeds tested:             {len(seeds)}")
    print(f"Groq successes:           {len(succeeded)}")
    print(f"Groq failures:            {len(failed)}")
    print(f"Schema-valid scripts:     {len(valid_scripts)}")
    print(f"Scripts with issues:      {len(all_issues)}")
    print(f"Augmented variants:       {len(all_augmented)}")
    print()
    print("--- Base script variance ---")
    print(f"  Unique tool surfaces:     {base_audit['uniqueToolSurfaces']}")
    print(f"  Unique arg profiles:      {base_audit['uniqueArgProfiles']}")
    print(f"  Unique action verbs:      {base_audit['uniqueActionVerbs']}")
    print(f"  Has realization map:      {base_audit['hasRealizationMap']}/{base_audit['scriptCount']}")
    print(f"  Has composition pattern:  {base_audit['hasComposition']}/{base_audit['scriptCount']}")
    print()
    print("--- Combined (base + augmented) variance ---")
    print(f"  Unique tool surfaces:     {combined_audit['uniqueToolSurfaces']}")
    print(f"  Unique arg profiles:      {combined_audit['uniqueArgProfiles']}")
    print(f"  Unique action verbs:      {combined_audit['uniqueActionVerbs']}")
    print(f"  Has realization map:      {combined_audit['hasRealizationMap']}/{combined_audit['scriptCount']}")
    print(f"  Has composition pattern:  {combined_audit['hasComposition']}/{combined_audit['scriptCount']}")
    print(f"  Decision classes:         {combined_audit['decisionClasses']}")
    print(f"  Style variants:           {combined_audit['styleVariants']}")
    print()

    if all_issues:
        print("--- Validation issues ---")
        for issue in all_issues:
            print(f"  {issue['seedId']}: {issue['issues']}")
        print()

    schema_issues = [i for i in all_issues if any("schema" in issue for issue in i.get("issues", []))]
    missing_realization = combined_audit["hasRealizationMap"] < combined_audit["scriptCount"]
    low_tool_diversity = combined_audit["uniqueToolSurfaces"] < 20
    low_verb_diversity = combined_audit["uniqueActionVerbs"] < 15
    low_decision_diversity = len(combined_audit["decisionClasses"]) < 2
    success_rate = len(valid_scripts) / max(len(seeds), 1)

    hard_fails = []
    if schema_issues:
        hard_fails.append(f"{len(schema_issues)} schema validation failures")
    if missing_realization:
        hard_fails.append(f"realization maps missing in {combined_audit['scriptCount'] - combined_audit['hasRealizationMap']} scripts")
    if low_tool_diversity:
        hard_fails.append(f"only {combined_audit['uniqueToolSurfaces']} unique tool surfaces (need >= 20)")
    if low_verb_diversity:
        hard_fails.append(f"only {combined_audit['uniqueActionVerbs']} unique action verbs (need >= 15)")
    if low_decision_diversity:
        hard_fails.append(f"only {len(combined_audit['decisionClasses'])} decision classes (need >= 2)")
    if success_rate < 0.85:
        hard_fails.append(f"success rate {success_rate:.0%} below 85%")

    verdict = "FAIL" if hard_fails else "PASS"
    if hard_fails:
        print("--- Hard failures ---")
        for f in hard_fails:
            print(f"  {f}")
    print(f"VERDICT: {verdict}")
    print(f"Outputs written to {OUTPUT_DIR}")

    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
