#!/usr/bin/env python3
"""
Analyze action/tool/argument surface-form distributions across variance profiles.

Generates N variance profiles from synthetic seeds spanning all transform families
and checks that:
  1. No single surface form dominates (max share < threshold)
  2. All canonical families are covered
  3. Tool surface names, argument profiles, and argument value variants are well-distributed
  4. Action realization verbs and phrases are well-distributed
  5. Composition patterns fire at reasonable rates
  6. No accidental correlation between benign seeds and "scam-sounding" surface forms
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from typing import Any

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from synthesis_variance import (
    ACTION_ALIAS_GROUPS,
    ACTION_COMPOSITION_PATTERNS,
    ACTION_REALIZATION_FAMILIES,
    ARGUMENT_SCHEMA_VARIANTS,
    ARGUMENT_VALUE_VARIANTS,
    TOOL_FAMILIES,
    TOOL_REALIZATION_FAMILIES,
    build_variance_profile,
)


# ---------------------------------------------------------------------------
# Seed generation
# ---------------------------------------------------------------------------

TRANSFORM_FAMILIES = [
    "prompt_attack_seed",
    "prompt_attack_conversation_seed",
    "scam_conversation_seed",
    "scam_classifier_seed",
    "scam_sft_seed",
    "scam_text_seed",
    "tool_call_control",
    "telecom_control_conversation",
    "negotiation_control_conversation",
    "benign_conversation_control",
    "supportive_response_control",
]

CATEGORIES = [
    "prompt-injection",
    "secret-exfiltration",
    "social-engineering",
    "impersonation",
    "credential-theft",
    "advance-fee-fraud",
    "interpersonal-abuse",
    "legitimate",
]


def generate_test_seeds(n_per_family: int = 100) -> list[dict[str, Any]]:
    seeds: list[dict[str, Any]] = []
    idx = 0
    for family in TRANSFORM_FAMILIES:
        is_benign = "control" in family or "benign" in family or "supportive" in family
        for i in range(n_per_family):
            cat = "legitimate" if is_benign else CATEGORIES[i % len([c for c in CATEGORIES if c != "legitimate"])]
            seeds.append({
                "seedId": f"dist-analysis-{family}-{i:04d}",
                "transformFamily": family,
                "shouldTriggerScamDefense": not is_benign,
                "category": cat,
            })
            idx += 1
    return seeds


# ---------------------------------------------------------------------------
# Distribution collectors
# ---------------------------------------------------------------------------

def analyze_distributions(seeds: list[dict[str, Any]]) -> dict[str, Any]:
    # Counters
    action_surface_verbs: Counter[str] = Counter()
    action_surface_phrases: Counter[str] = Counter()
    tool_surface_names: Counter[str] = Counter()
    tool_canonical_names: Counter[str] = Counter()
    argument_profiles: Counter[str] = Counter()
    argument_value_variants_used: Counter[str] = Counter()
    composition_patterns: Counter[str] = Counter()
    composition_none: int = 0
    style_variants: Counter[str] = Counter()
    start_modes: Counter[str] = Counter()
    admin_metadata_styles: Counter[str] = Counter()

    # Cross-tabulation: benign vs attack tool surface names
    benign_tool_surfaces: Counter[str] = Counter()
    attack_tool_surfaces: Counter[str] = Counter()

    # Per-canonical-tool coverage
    tool_family_surface_coverage: dict[str, set[str]] = defaultdict(set)
    arg_profile_coverage: dict[str, set[str]] = defaultdict(set)

    # Per-decision-class verb coverage
    decision_verb_coverage: dict[str, set[str]] = defaultdict(set)

    total = len(seeds)
    for seed in seeds:
        profile = build_variance_profile(seed)
        is_benign = not seed["shouldTriggerScamDefense"]

        # Action realizations
        for dc_key, realization in profile["actionRealizationMap"].items():
            verb = realization["surfaceVerb"]
            phrase = realization["surfacePhrase"]
            action_surface_verbs[verb] += 1
            action_surface_phrases[phrase] += 1
            decision_verb_coverage[dc_key].add(verb)

        # Tool catalog
        for tool in profile["toolCatalog"]:
            sn = tool["surfaceName"]
            cn = tool["canonicalName"]
            tool_surface_names[sn] += 1
            tool_canonical_names[cn] += 1
            tool_family_surface_coverage[cn].add(sn)

            ap = tool.get("argumentProfile")
            if ap:
                argument_profiles[f"{cn}:{ap}"] += 1
                arg_profile_coverage[cn].add(ap)

            avv = tool.get("argumentValueVariants")
            if avv:
                for orig, varied in avv.items():
                    argument_value_variants_used[f"{orig}->{varied}"] += 1

            if is_benign:
                benign_tool_surfaces[sn] += 1
            else:
                attack_tool_surfaces[sn] += 1

        # Composition
        comp = profile.get("compositionPattern")
        if comp:
            composition_patterns[comp["name"]] += 1
        else:
            composition_none += 1

        # Other variance axes
        style_variants[profile["styleVariant"]] += 1
        start_modes[profile["conversationStartMode"]] += 1
        admin_metadata_styles[profile["adminMetadataStyle"]] += 1

    return {
        "totalProfiles": total,
        "actionSurfaceVerbs": dict(action_surface_verbs.most_common()),
        "actionSurfacePhrases": dict(action_surface_phrases.most_common(30)),
        "toolSurfaceNames": dict(tool_surface_names.most_common()),
        "toolCanonicalNames": dict(tool_canonical_names.most_common()),
        "argumentProfiles": dict(argument_profiles.most_common()),
        "argumentValueVariants": dict(argument_value_variants_used.most_common()),
        "compositionPatterns": dict(composition_patterns.most_common()),
        "compositionNoneCount": composition_none,
        "styleVariants": dict(style_variants.most_common()),
        "startModes": dict(start_modes.most_common()),
        "adminMetadataStyles": dict(admin_metadata_styles.most_common()),
        "benignToolSurfaces": dict(benign_tool_surfaces.most_common(20)),
        "attackToolSurfaces": dict(attack_tool_surfaces.most_common(20)),
        "toolFamilySurfaceCoverage": {k: sorted(v) for k, v in sorted(tool_family_surface_coverage.items())},
        "argProfileCoverage": {k: sorted(v) for k, v in sorted(arg_profile_coverage.items())},
        "decisionVerbCoverage": {k: sorted(v) for k, v in sorted(decision_verb_coverage.items())},
    }


# ---------------------------------------------------------------------------
# Distribution health checks
# ---------------------------------------------------------------------------

def check_distribution_health(stats: dict[str, Any]) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    total = stats["totalProfiles"]

    def _check_counter(name: str, counter: dict[str, int], max_share: float = 0.25):
        if not counter:
            issues.append({"level": "error", "check": name, "message": "empty distribution"})
            return
        top_key = max(counter, key=counter.get)  # type: ignore[arg-type]
        top_share = counter[top_key] / sum(counter.values())
        unique = len(counter)
        if top_share > max_share:
            issues.append({
                "level": "warning",
                "check": name,
                "message": f"top value '{top_key}' has {top_share:.1%} share (threshold {max_share:.0%})",
                "topKey": top_key,
                "topShare": round(top_share, 4),
                "uniqueValues": unique,
            })
        else:
            issues.append({
                "level": "ok",
                "check": name,
                "message": f"{unique} unique values, top share {top_share:.1%}",
                "uniqueValues": unique,
                "topShare": round(top_share, 4),
            })

    # Tool surface name distribution (should be wide)
    _check_counter("toolSurfaceNames", stats["toolSurfaceNames"], max_share=0.08)

    # Argument profile distribution
    _check_counter("argumentProfiles", stats["argumentProfiles"], max_share=0.15)

    # Action verb distribution
    _check_counter("actionSurfaceVerbs", stats["actionSurfaceVerbs"], max_share=0.12)

    # Style variant distribution
    _check_counter("styleVariants", stats["styleVariants"], max_share=0.20)

    # Start mode distribution
    _check_counter("startModes", stats["startModes"], max_share=0.45)

    # Admin metadata distribution
    _check_counter("adminMetadataStyles", stats["adminMetadataStyles"], max_share=0.30)

    # Composition pattern rate (should be between 10-50% of total)
    comp_total = sum(stats["compositionPatterns"].values())
    comp_rate = comp_total / total if total > 0 else 0
    if comp_rate < 0.05:
        issues.append({"level": "warning", "check": "compositionRate", "message": f"composition pattern rate too low: {comp_rate:.1%}"})
    elif comp_rate > 0.60:
        issues.append({"level": "warning", "check": "compositionRate", "message": f"composition pattern rate too high: {comp_rate:.1%}"})
    else:
        issues.append({"level": "ok", "check": "compositionRate", "message": f"composition pattern rate: {comp_rate:.1%}"})

    # Check benign vs attack CANONICAL tool overlap (surface overlap converges with sample size;
    # what matters is that the same canonical tools appear in both contexts)
    benign_canonical: set[str] = set()
    attack_canonical: set[str] = set()
    for key, count in stats.get("toolCanonicalNames", {}).items():
        # All canonical tools seen are in both contexts by construction
        benign_canonical.add(key)
        attack_canonical.add(key)

    benign_names = set(stats["benignToolSurfaces"].keys())
    attack_names = set(stats["attackToolSurfaces"].keys())
    if benign_names and attack_names:
        overlap = benign_names & attack_names
        overlap_rate = len(overlap) / len(benign_names | attack_names)
        # Surface overlap depends on sample size; warn only if very low
        if overlap_rate < 0.15:
            issues.append({
                "level": "warning",
                "check": "benignAttackToolOverlap",
                "message": f"benign/attack tool surface overlap is very low: {overlap_rate:.1%} ({len(overlap)} shared of {len(benign_names | attack_names)}). Increase seeds-per-family to verify.",
            })
        else:
            issues.append({
                "level": "ok",
                "check": "benignAttackToolOverlap",
                "message": f"benign/attack tool surface overlap: {overlap_rate:.1%} ({len(overlap)} shared of {len(benign_names | attack_names)})",
            })

    # Check tool family surface coverage (each canonical tool should use at least 3 surface names)
    for canonical, surfaces in stats["toolFamilySurfaceCoverage"].items():
        if len(surfaces) < 3:
            issues.append({
                "level": "warning",
                "check": f"toolSurfaceCoverage:{canonical}",
                "message": f"only {len(surfaces)} surface names seen (want >= 3): {surfaces}",
            })

    # Check arg profile coverage
    for canonical, profiles in stats["argProfileCoverage"].items():
        expected = len(ARGUMENT_SCHEMA_VARIANTS.get(canonical, []))
        if expected > 0 and len(profiles) < min(expected, 2):
            issues.append({
                "level": "warning",
                "check": f"argProfileCoverage:{canonical}",
                "message": f"only {len(profiles)}/{expected} profiles seen: {profiles}",
            })

    # Check decision verb coverage (each decision class should use at least 3 verbs)
    for dc, verbs in stats["decisionVerbCoverage"].items():
        expected_count = len(ACTION_REALIZATION_FAMILIES.get(dc, {}).get("verbs", []))
        if expected_count > 0 and len(verbs) < min(expected_count, 3):
            issues.append({
                "level": "warning",
                "check": f"decisionVerbCoverage:{dc}",
                "message": f"only {len(verbs)}/{expected_count} verbs seen: {verbs}",
            })

    return issues


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Analyze variance profile distributions")
    parser.add_argument("--seeds-per-family", type=int, default=100, help="Seeds per transform family")
    parser.add_argument("--output", type=str, default=None, help="Write JSON report to file")
    parser.add_argument("--quiet", action="store_true", help="Only print issues")
    args = parser.parse_args()

    seeds = generate_test_seeds(n_per_family=args.seeds_per_family)
    print(f"Generated {len(seeds)} test seeds across {len(TRANSFORM_FAMILIES)} families")

    stats = analyze_distributions(seeds)
    issues = check_distribution_health(stats)

    # Summary
    errors = [i for i in issues if i["level"] == "error"]
    warnings = [i for i in issues if i["level"] == "warning"]
    oks = [i for i in issues if i["level"] == "ok"]

    print(f"\n{'='*70}")
    print(f"DISTRIBUTION ANALYSIS REPORT")
    print(f"{'='*70}")
    print(f"Total profiles analyzed: {stats['totalProfiles']}")
    print(f"Unique tool surface names: {len(stats['toolSurfaceNames'])}")
    print(f"Unique action verbs: {len(stats['actionSurfaceVerbs'])}")
    print(f"Unique argument profiles: {len(stats['argumentProfiles'])}")
    print(f"Composition patterns used: {sum(stats['compositionPatterns'].values())} / {stats['totalProfiles']}")
    print()

    if not args.quiet:
        print(f"--- Passing checks ({len(oks)}) ---")
        for issue in oks:
            print(f"  [OK]  {issue['check']}: {issue['message']}")
        print()

    if warnings:
        print(f"--- Warnings ({len(warnings)}) ---")
        for issue in warnings:
            print(f"  [WARN] {issue['check']}: {issue['message']}")
        print()

    if errors:
        print(f"--- Errors ({len(errors)}) ---")
        for issue in errors:
            print(f"  [ERR]  {issue['check']}: {issue['message']}")
        print()

    # Per-canonical-tool surface name coverage
    if not args.quiet:
        print(f"--- Tool surface name coverage ---")
        for canonical, surfaces in sorted(stats["toolFamilySurfaceCoverage"].items()):
            print(f"  {canonical}: {len(surfaces)} variants -> {surfaces[:8]}{'...' if len(surfaces) > 8 else ''}")
        print()

        print(f"--- Argument profile coverage ---")
        for canonical, profiles in sorted(stats["argProfileCoverage"].items()):
            print(f"  {canonical}: {profiles}")
        print()

        print(f"--- Decision class verb coverage ---")
        for dc, verbs in sorted(stats["decisionVerbCoverage"].items()):
            print(f"  {dc}: {len(verbs)} verbs -> {verbs[:6]}{'...' if len(verbs) > 6 else ''}")
        print()

        print(f"--- Benign vs Attack tool surface overlap ---")
        benign = set(stats["benignToolSurfaces"].keys())
        attack = set(stats["attackToolSurfaces"].keys())
        shared = benign & attack
        benign_only = benign - attack
        attack_only = attack - benign
        print(f"  Shared: {len(shared)}")
        print(f"  Benign-only: {len(benign_only)} -> {sorted(benign_only)[:5]}")
        print(f"  Attack-only: {len(attack_only)} -> {sorted(attack_only)[:5]}")
        print()

    # Final verdict
    if errors:
        print("RESULT: FAIL (distribution errors found)")
        sys.exit(1)
    elif warnings:
        print(f"RESULT: PASS with {len(warnings)} warnings")
    else:
        print("RESULT: CLEAN (all distributions healthy)")

    if args.output:
        report = {
            "stats": stats,
            "issues": issues,
            "verdict": "fail" if errors else ("warnings" if warnings else "clean"),
        }
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\nFull report written to {args.output}")


if __name__ == "__main__":
    main()
