#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import pipeline_paths as paths

WORKSPACE_ROOT = paths.WORKSPACE_ROOT
PROCESS_ROOT = paths.INTERMEDIATE_ROOT
CANONICAL_ROOT = paths.CANONICAL_ROOT
BASE_ROOT = paths.BASE_ROOT
REASONING_ROOT = paths.REASONING_ROOT
AUGMENTED_ROOT = paths.AUGMENTED_ROOT
FINAL_ROOT = paths.FINAL_TRAIN_MIX_ROOT
DEPLOYMENT_ROOT = paths.FINAL_RELEASE_ROOT
CURRENT_STATE_PATH = DEPLOYMENT_ROOT / "release-state.json"
HISTORY_ROOT = DEPLOYMENT_ROOT / "history"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Promote, inspect, and rollback immutable dataset artifact releases.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    promote = subparsers.add_parser("promote", help="Promote an immutable artifact set as the active release.")
    promote.add_argument("--canonical-dir", default=None)
    promote.add_argument("--base-dir", default=None)
    promote.add_argument("--reasoning-dir", default=None)
    promote.add_argument("--augmented-dir", default=None)
    promote.add_argument("--final-mix-dir", default=None)
    promote.add_argument("--allow-mix-issues", action="store_true")
    promote.add_argument("--notes", default="")

    rollback = subparsers.add_parser("rollback", help="Rollback to the most recently promoted previous release.")
    rollback.add_argument("--release-id", default=None)

    subparsers.add_parser("status", help="Show the active release and rollback candidates.")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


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


def release_dirs_from_args(args: argparse.Namespace) -> dict[str, str]:
    canonical_dir = Path(args.canonical_dir).resolve() if args.canonical_dir else latest_manifest_dir(CANONICAL_ROOT)
    base_dir = Path(args.base_dir).resolve() if args.base_dir else latest_manifest_dir(BASE_ROOT)
    reasoning_dir = Path(args.reasoning_dir).resolve() if args.reasoning_dir else latest_manifest_dir(REASONING_ROOT)
    augmented_dir = Path(args.augmented_dir).resolve() if args.augmented_dir else latest_manifest_dir(AUGMENTED_ROOT)
    final_mix_dir = Path(args.final_mix_dir).resolve() if args.final_mix_dir else latest_summary_dir(FINAL_ROOT, "sweep-summary.json")
    return {
        "canonicalSeedsDir": str(canonical_dir),
        "baseScriptsDir": str(base_dir),
        "reasoningPacksDir": str(reasoning_dir),
        "augmentedScriptsDir": str(augmented_dir),
        "finalMixDir": str(final_mix_dir),
    }


def artifact_summary(release_dirs: dict[str, str]) -> dict[str, Any]:
    canonical_manifest = read_json(Path(release_dirs["canonicalSeedsDir"]) / "manifest.json")
    base_manifest = read_json(Path(release_dirs["baseScriptsDir"]) / "manifest.json")
    reasoning_manifest = read_json(Path(release_dirs["reasoningPacksDir"]) / "manifest.json")
    augmented_manifest = read_json(Path(release_dirs["augmentedScriptsDir"]) / "manifest.json")
    final_summary = read_json(Path(release_dirs["finalMixDir"]) / "sweep-summary.json")
    return {
        "canonicalSeedCount": canonical_manifest["seedCount"],
        "baseScriptCount": base_manifest["scriptCount"],
        "reasoningPackCount": reasoning_manifest["structuredCount"],
        "augmentedScriptCount": augmented_manifest["scriptCount"],
        "finalMixCount": final_summary["mixCount"],
        "finalMixIssueCount": final_summary["issueCount"],
    }


def release_id_for(release_dirs: dict[str, str]) -> str:
    encoded = json.dumps(release_dirs, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def load_current_state() -> dict[str, Any] | None:
    if not CURRENT_STATE_PATH.exists():
        return None
    return read_json(CURRENT_STATE_PATH)


def history_entries() -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for path in sorted(HISTORY_ROOT.glob("*.json")):
        entries.append(read_json(path))
    return entries


def write_history_entry(entry: dict[str, Any]) -> None:
    HISTORY_ROOT.mkdir(parents=True, exist_ok=True)
    write_json(HISTORY_ROOT / f"{entry['releaseId']}.json", entry)


def promote_release(args: argparse.Namespace) -> int:
    release_dirs = release_dirs_from_args(args)
    summary = artifact_summary(release_dirs)
    if summary["finalMixIssueCount"] and not args.allow_mix_issues:
        raise SystemExit(
            f"Refusing to promote release with {summary['finalMixIssueCount']} final-mix issues. "
            "Rebuild the final mixes or pass --allow-mix-issues."
        )
    release_id = release_id_for(release_dirs)
    previous = load_current_state()
    if previous and previous["releaseId"] != release_id:
        write_history_entry(previous)
    payload = {
        "releaseId": release_id,
        "promotedAt": now_iso(),
        "notes": args.notes,
        "artifactDirs": release_dirs,
        "artifactSummary": summary,
    }
    write_json(CURRENT_STATE_PATH, payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def rollback_release(args: argparse.Namespace) -> int:
    current = load_current_state()
    if current is None:
        raise SystemExit("No active release is present. Promote one before rolling back.")
    entries = history_entries()
    if args.release_id:
        target = next((entry for entry in entries if entry["releaseId"] == args.release_id), None)
        if target is None:
            raise SystemExit(f"No rollback target found for release id {args.release_id}.")
    else:
        if not entries:
            raise SystemExit("No rollback history is available.")
        target = entries[-1]
    write_history_entry(current)
    write_json(CURRENT_STATE_PATH, target)
    print(json.dumps(target, indent=2, ensure_ascii=False))
    return 0


def show_status() -> int:
    current = load_current_state()
    entries = history_entries()
    payload = {
        "deploymentRoot": str(DEPLOYMENT_ROOT),
        "currentRelease": current,
        "rollbackCandidateCount": len(entries),
        "rollbackCandidates": [
            {
                "releaseId": entry["releaseId"],
                "promotedAt": entry["promotedAt"],
                "finalMixIssueCount": entry["artifactSummary"]["finalMixIssueCount"],
            }
            for entry in entries[-5:]
        ],
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def main() -> int:
    args = parse_args()
    if args.command == "promote":
        return promote_release(args)
    if args.command == "rollback":
        return rollback_release(args)
    return show_status()


if __name__ == "__main__":
    raise SystemExit(main())
