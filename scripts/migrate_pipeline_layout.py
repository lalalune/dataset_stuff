#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any

import pipeline_paths as paths


LEGACY_PROCESS_ROOT = paths.DATASETS_ROOT / "process"
ACTIVE_MOVE_MAP = {
    LEGACY_PROCESS_ROOT / "normalization-plan": paths.INTERMEDIATE_NORMALIZED_ROOT,
    LEGACY_PROCESS_ROOT / "synthesis-batches": paths.INTERMEDIATE_SYNTHESIS_BATCH_ROOT,
    LEGACY_PROCESS_ROOT / "direct-smoke": paths.INTERMEDIATE_SYNTHESIS_SMOKE_ROOT,
    LEGACY_PROCESS_ROOT / "full-synthesis-preflight": paths.INTERMEDIATE_SYNTHESIS_PREFLIGHT_ROOT,
    LEGACY_PROCESS_ROOT / "source-ingestion-validation": paths.SOURCE_INGESTION_VALIDATION_ROOT,
    LEGACY_PROCESS_ROOT / "canonical-seeds": paths.CANONICAL_ROOT,
    LEGACY_PROCESS_ROOT / "base-scripts": paths.BASE_ROOT,
    LEGACY_PROCESS_ROOT / "reasoning-packs": paths.REASONING_ROOT,
    LEGACY_PROCESS_ROOT / "augmented-scripts": paths.AUGMENTED_ROOT,
    LEGACY_PROCESS_ROOT / "monitoring": paths.MONITORING_ROOT,
    LEGACY_PROCESS_ROOT / "production-readiness": paths.READINESS_ROOT,
    LEGACY_PROCESS_ROOT / "maintenance": paths.INTERMEDIATE_MAINTENANCE_ROOT,
    LEGACY_PROCESS_ROOT / "final-train-mixes": paths.FINAL_TRAIN_MIX_ROOT,
    LEGACY_PROCESS_ROOT / "deployment": paths.FINAL_RELEASE_ROOT,
    LEGACY_PROCESS_ROOT / "live-dataset-runs-groq-primary-test-v2": paths.LIVE_SWEEP_ROOT,
}

TEXT_SUFFIXES = {
    ".json",
    ".jsonl",
    ".md",
    ".txt",
    ".toml",
    ".yaml",
    ".yml",
    ".log",
}


def now_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Migrate legacy datasets/process outputs into the canonical source/intermediate/final/archive layout.")
    parser.add_argument("--archive-stamp", default=now_stamp())
    parser.add_argument("--write-report", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def merge_move(src: Path, dest: Path) -> None:
    if not src.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        for child in src.iterdir():
            target = dest / child.name
            if target.exists() and child.is_dir():
                merge_move(child, target)
            elif target.exists():
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink()
                shutil.move(str(child), str(target))
            else:
                shutil.move(str(child), str(target))
        src.rmdir()
        return
    shutil.move(str(src), str(dest))


def archive_move(src: Path, archive_root: Path) -> Path | None:
    if not src.exists():
        return None
    target = archive_root / src.name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(target))
    return target


def rewrite_text_paths(root: Path, replacements: list[tuple[str, str]]) -> int:
    changed = 0
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8")
        updated = text
        for old, new in replacements:
            updated = updated.replace(old, new)
        if updated != text:
            path.write_text(updated, encoding="utf-8")
            changed += 1
    return changed


def remove_empty_dirs(root: Path) -> None:
    if not root.exists():
        return
    for path in sorted(root.rglob("*"), reverse=True):
        if path.is_dir():
            try:
                next(path.iterdir())
            except StopIteration:
                path.rmdir()
    try:
        next(root.iterdir())
    except StopIteration:
        root.rmdir()


def main() -> int:
    args = parse_args()
    paths.ensure_pipeline_dirs()
    archive_root = paths.LEGACY_PROCESS_ARCHIVE_ROOT / args.archive_stamp

    moved: list[dict[str, str]] = []
    archived: list[dict[str, str]] = []

    for legacy_path, target_path in ACTIVE_MOVE_MAP.items():
        if not legacy_path.exists():
            continue
        merge_move(legacy_path, target_path)
        moved.append({"from": str(legacy_path), "to": str(target_path)})

    if LEGACY_PROCESS_ROOT.exists():
        for child in sorted(LEGACY_PROCESS_ROOT.iterdir()):
            archived_path = archive_move(child, archive_root)
            if archived_path is not None:
                archived.append({"from": str(child), "to": str(archived_path)})
        remove_empty_dirs(LEGACY_PROCESS_ROOT)

    replacement_pairs = sorted(
        ((str(old), str(new)) for old, new in ACTIVE_MOVE_MAP.items()),
        key=lambda item: len(item[0]),
        reverse=True,
    )
    rewritten_files = 0
    for root in (
        paths.INTERMEDIATE_ROOT,
        paths.FINAL_ROOT,
        paths.MANIFESTS_ROOT,
    ):
        rewritten_files += rewrite_text_paths(root, replacement_pairs)

    report = {
        "migratedAt": datetime.now(timezone.utc).isoformat(),
        "archiveRoot": str(archive_root),
        "moved": moved,
        "archived": archived,
        "rewrittenFileCount": rewritten_files,
        "activeRoots": {
            "source": str(paths.SOURCE_ROOT),
            "intermediate": str(paths.INTERMEDIATE_ROOT),
            "final": str(paths.FINAL_ROOT),
            "archive": str(paths.ARCHIVE_ROOT),
        },
    }
    report_path = paths.INTERMEDIATE_MAINTENANCE_ROOT / "layout-migration-report.json"
    if args.write_report:
        write_json(report_path, report)
    print(str(report_path if args.write_report else paths.INTERMEDIATE_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
