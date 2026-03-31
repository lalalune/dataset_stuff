#!/usr/bin/env python3
"""
Poll a Groq batch job and download its input/output/error files into the normalized intermediate root.

This script is idempotent at the local artifact level:
- it resolves the batch id from submission-state.json unless explicitly supplied
- it always refreshes batch-status.json
- it downloads output, error, and input files only when present
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import time
from typing import Any

import requests

import pipeline_paths as paths

WORKSPACE_ROOT = paths.WORKSPACE_ROOT
NORMALIZATION_ROOT = paths.INTERMEDIATE_NORMALIZED_ROOT
STATE_PATH = NORMALIZATION_ROOT / "submission-state.json"
BASE_URL = "https://api.groq.com/openai/v1"
TERMINAL_STATES = {"completed", "failed", "cancelled", "expired"}
LOGGER = logging.getLogger("datasets.sync_groq_batch")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Poll and download a Groq batch job.")
    parser.add_argument("--batch-id", default=None)
    parser.add_argument("--state-path", default=str(STATE_PATH))
    parser.add_argument("--output-root", default=str(NORMALIZATION_ROOT))
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--poll-interval-seconds", type=int, default=20)
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    parser.add_argument("--force-download", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def resolve_batch_id(args: argparse.Namespace) -> str:
    if args.batch_id:
        return str(args.batch_id)
    state = read_json(Path(args.state_path))
    batch_id = state.get("batch_id")
    if not batch_id:
        raise SystemExit("No batch_id present in submission-state.json. Supply --batch-id explicitly.")
    return str(batch_id)


def get_json(session: requests.Session, url: str) -> dict[str, Any]:
    response = session.get(url, timeout=120)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object from {url}")
    return payload


def get_text(session: requests.Session, url: str) -> str:
    response = session.get(url, timeout=120)
    response.raise_for_status()
    return response.text


def sync_file(
    *,
    session: requests.Session,
    batch_dir: Path,
    file_id: str | None,
    basename: str,
    force_download: bool,
) -> dict[str, Any] | None:
    if not file_id:
        return None
    info_path = batch_dir / f"{basename}.file.json"
    content_path = batch_dir / f"{basename}.jsonl"
    if force_download or not info_path.exists():
        write_json(info_path, get_json(session, f"{BASE_URL}/files/{file_id}"))
    if force_download or not content_path.exists():
        content_path.write_text(get_text(session, f"{BASE_URL}/files/{file_id}/content"), encoding="utf-8")
    return {
        "fileId": file_id,
        "infoPath": str(info_path),
        "contentPath": str(content_path),
    }


def main() -> int:
    configure_logging()
    args = parse_args()
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        LOGGER.error("GROQ_API_KEY is not set.")
        raise SystemExit("GROQ_API_KEY is not set.")

    batch_id = resolve_batch_id(args)
    batch_dir = Path(args.output_root).resolve() / f"groq-batch-{batch_id}"
    batch_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Syncing Groq batch %s into %s", batch_id, batch_dir)

    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {api_key}"})

    started_at = time.time()
    status_payload = get_json(session, f"{BASE_URL}/batches/{batch_id}")
    while args.wait and status_payload.get("status") not in TERMINAL_STATES:
        if time.time() - started_at > args.timeout_seconds:
            LOGGER.error("Timed out waiting for Groq batch %s", batch_id)
            raise SystemExit(f"Timed out waiting for {batch_id} after {args.timeout_seconds} seconds.")
        time.sleep(args.poll_interval_seconds)
        status_payload = get_json(session, f"{BASE_URL}/batches/{batch_id}")

    write_json(batch_dir / "batch-status.json", status_payload)

    synced_files = {
        "input": sync_file(
            session=session,
            batch_dir=batch_dir,
            file_id=status_payload.get("input_file_id"),
            basename="input",
            force_download=args.force_download,
        ),
        "output": sync_file(
            session=session,
            batch_dir=batch_dir,
            file_id=status_payload.get("output_file_id"),
            basename="output",
            force_download=args.force_download,
        ),
        "error": sync_file(
            session=session,
            batch_dir=batch_dir,
            file_id=status_payload.get("error_file_id"),
            basename="error",
            force_download=args.force_download,
        ),
    }

    summary = {
        "syncedAt": now_iso(),
        "batchId": batch_id,
        "status": status_payload.get("status"),
        "batchDir": str(batch_dir),
        "requestCounts": status_payload.get("request_counts"),
        "syncedFiles": synced_files,
    }
    write_json(batch_dir / "sync-summary.json", summary)
    LOGGER.info("Synced Groq batch %s with status %s", batch_id, status_payload.get("status"))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        LOGGER.exception("sync_groq_batch.py crashed")
        raise
