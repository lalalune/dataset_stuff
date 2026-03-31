#!/usr/bin/env python3
"""
Upload a prepared Groq batch file and create a batch job.

This is idempotent at the local-state level: if the batch manifest fingerprint matches a
previous submission recorded in submission-state.json, the script exits without
re-submitting unless --force is supplied.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path

import requests

import pipeline_paths as paths

WORKSPACE_ROOT = paths.WORKSPACE_ROOT
PROCESS_ROOT = paths.INTERMEDIATE_NORMALIZED_ROOT
DEFAULT_BATCH_PATH = PROCESS_ROOT / "groq-sample-batch.jsonl"
DEFAULT_MANIFEST_PATH = PROCESS_ROOT / "groq-sample-batch.manifest.json"
STATE_PATH = PROCESS_ROOT / "submission-state.json"
BASE_URL = "https://api.groq.com/openai/v1"
LOGGER = logging.getLogger("datasets.submit_groq_batch")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Submit a prepared Groq batch file.")
    parser.add_argument("--batch-path", default=str(DEFAULT_BATCH_PATH))
    parser.add_argument("--manifest-path", default=str(DEFAULT_MANIFEST_PATH))
    parser.add_argument("--state-path", default=str(STATE_PATH))
    parser.add_argument("--completion-window", default="24h")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        LOGGER.error("GROQ_API_KEY is not set.")
        raise SystemExit("GROQ_API_KEY is not set.")

    batch_path = Path(args.batch_path)
    manifest_path = Path(args.manifest_path)
    state_path = Path(args.state_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fingerprint = manifest["output_fingerprint"]

    if state_path.exists() and not args.force:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("output_fingerprint") == fingerprint and state.get("batch_id"):
            LOGGER.info("Batch already submitted for fingerprint %s: %s", fingerprint, state["batch_id"])
            print(f"batch already submitted: {state['batch_id']}")
            return 0

    headers = {"Authorization": f"Bearer {api_key}"}
    LOGGER.info("Uploading batch input file %s", batch_path)
    with batch_path.open("rb") as handle:
        response = requests.post(
            f"{BASE_URL}/files",
            headers=headers,
            files={"file": (batch_path.name, handle, "application/jsonl")},
            data={"purpose": "batch"},
            timeout=120,
        )
    if not response.ok:
        LOGGER.error("Groq file upload failed with status %s", response.status_code)
        raise SystemExit(f"Groq file upload failed ({response.status_code}): {response.text}")
    file_payload = response.json()

    LOGGER.info("Creating Groq batch for input file %s", file_payload["id"])
    batch_response = requests.post(
        f"{BASE_URL}/batches",
        headers={**headers, "Content-Type": "application/json"},
        json={
            "input_file_id": file_payload["id"],
            "completion_window": args.completion_window,
            "endpoint": "/v1/chat/completions",
            "metadata": {
                "output_fingerprint": fingerprint,
                "created_by": "datasets/scripts/submit_groq_batch.py",
            },
        },
        timeout=120,
    )
    if not batch_response.ok:
        LOGGER.error("Groq batch creation failed with status %s", batch_response.status_code)
        raise SystemExit(f"Groq batch creation failed ({batch_response.status_code}): {batch_response.text}")
    batch_payload = batch_response.json()

    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(
        json.dumps(
            {
                "submitted_at": now_iso(),
                "output_fingerprint": fingerprint,
                "input_file_id": file_payload["id"],
                "batch_id": batch_payload.get("id"),
                "completion_window": args.completion_window,
                "batch_payload": batch_payload,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    LOGGER.info("Submitted Groq batch %s", batch_payload.get("id"))
    print(f"submitted batch {batch_payload.get('id')}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        LOGGER.exception("submit_groq_batch.py crashed")
        raise
