#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any

import requests
from requests import RequestException


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
LOGGER = logging.getLogger("datasets.run_groq_direct_requests")
RETRIABLE_STATUS_CODES = {408, 409, 429, 500, 502, 503, 504}
PROVIDER_CONFIGS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        "default_model": "openai/gpt-oss-120b",
    },
    "cerebras": {
        "base_url": "https://api.cerebras.ai/v1",
        "api_key_env": "CEREBRAS_API_KEY",
        "default_model": "qwen-3-235b-a22b-instruct-2507",
    },
}
LOCAL_ENV_FILES = (
    WORKSPACE_ROOT / "babylon" / ".env.local",
    WORKSPACE_ROOT / "babylon" / ".env",
    WORKSPACE_ROOT / "datasets" / ".env.local",
    WORKSPACE_ROOT / "datasets" / ".env",
)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run direct synthesis requests against an OpenAI-compatible /chat/completions endpoint.")
    parser.add_argument("--manifest-path", required=True)
    parser.add_argument("--batch-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--provider", choices=tuple(sorted(PROVIDER_CONFIGS)), default="groq")
    parser.add_argument("--model", default=None)
    parser.add_argument("--fallback-provider", choices=tuple(sorted(PROVIDER_CONFIGS)), default=None)
    parser.add_argument("--fallback-model", default=None)
    parser.add_argument("--max-concurrency", type=int, default=8)
    parser.add_argument("--request-timeout-seconds", type=int, default=300)
    parser.add_argument("--max-request-attempts", type=int, default=3)
    parser.add_argument("--retry-backoff-seconds", type=float, default=5.0)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON line in {path}:{line_number}: {exc}") from exc
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def completion_row_id(custom_id: str) -> str:
    return f"direct_req_{hashlib.sha256(custom_id.encode('utf-8')).hexdigest()[:16]}"


def request_headers(api_key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


def parse_env_assignment(line: str) -> tuple[str, str] | None:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    if stripped.startswith("export "):
        stripped = stripped[7:].strip()
    if "=" not in stripped:
        return None
    key, value = stripped.split("=", 1)
    key = key.strip()
    value = value.strip()
    if not key:
        return None
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]
    return key, value


def load_local_env() -> None:
    for path in LOCAL_ENV_FILES:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            parsed = parse_env_assignment(line)
            if parsed is None:
                continue
            key, value = parsed
            os.environ.setdefault(key, value)


def provider_model(provider: str, model_override: str | None) -> str:
    if model_override:
        return model_override
    return str(PROVIDER_CONFIGS[provider]["default_model"])


def provider_api_key(provider: str) -> str:
    load_local_env()
    env_name = str(PROVIDER_CONFIGS[provider]["api_key_env"])
    api_key = os.environ.get(env_name)
    if not api_key:
        raise SystemExit(f"{env_name} is not set.")
    return api_key


def provider_base_url(provider: str) -> str:
    return str(PROVIDER_CONFIGS[provider]["base_url"])


def prepared_request_body(provider: str, model: str, request_body: dict[str, Any]) -> dict[str, Any]:
    body = json.loads(json.dumps(request_body))
    body["model"] = model
    if provider == "cerebras":
        body.pop("include_reasoning", None)
        if not model.startswith("gpt-oss-"):
            body.pop("reasoning_effort", None)
    return body


def prepare_output_dir(output_dir: Path, *, batch_path: Path, force: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if force:
        for name in ("output.jsonl", "error.jsonl", "batch-status.json", "sync-summary.json", "input.jsonl"):
            path = output_dir / name
            if path.exists():
                path.unlink()
    input_copy = output_dir / "input.jsonl"
    if force or not input_copy.exists():
        shutil.copyfile(batch_path, input_copy)


def completed_custom_ids(output_dir: Path) -> set[str]:
    completed: set[str] = set()
    for name in ("output.jsonl", "error.jsonl"):
        path = output_dir / name
        if not path.exists():
            continue
        for row in read_jsonl(path):
            custom_id = str(row.get("custom_id") or "")
            if custom_id:
                completed.add(custom_id)
    return completed


def existing_count(path: Path) -> int:
    if not path.exists():
        return 0
    return len(read_jsonl(path))


def status_payload(
    *,
    output_dir: Path,
    request_rows: list[dict[str, Any]],
    completed_count: int,
    failed_count: int,
    status: str,
    provider: str,
    model: str,
    fallback_provider: str | None,
    fallback_model: str | None,
) -> dict[str, Any]:
    return {
        "id": output_dir.name,
        "object": "direct-run",
        "status": status,
        "endpoint": "/v1/chat/completions",
        "completed_at": int(time.time()) if status == "completed" else 0,
        "request_counts": {
            "completed": completed_count,
            "failed": failed_count,
            "total": len(request_rows),
        },
        "created_at": int(time.time()),
        "metadata": {
            "mode": "direct",
            "provider": provider,
            "model": model,
            "fallbackProvider": fallback_provider,
            "fallbackModel": fallback_model,
        },
    }


def provider_error_row(
    *,
    custom_id: str,
    request_id: str,
    provider: str,
    model: str,
    status_code: int,
    request_id_header: str | None,
    error_payload: Any,
    attempt: int,
) -> dict[str, Any]:
    return {
        "id": request_id,
        "custom_id": custom_id,
        "provider": provider,
        "model": model,
        "attempt": attempt,
        "response": {
            "status_code": status_code,
            "request_id": request_id_header,
            "body": error_payload,
        },
        "error": error_payload,
    }


def perform_request_with_provider(
    *,
    provider: str,
    api_key: str,
    model: str,
    row: dict[str, Any],
    timeout_seconds: int,
    max_attempts: int,
    retry_backoff_seconds: float,
) -> tuple[str, dict[str, Any]]:
    custom_id = str(row["custom_id"])
    request_id = completion_row_id(custom_id)
    request_body = prepared_request_body(provider, model, row["body"])
    base_url = provider_base_url(provider)
    last_error: dict[str, Any] | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = requests.post(
                f"{base_url}/chat/completions",
                headers=request_headers(api_key),
                json=request_body,
                timeout=timeout_seconds,
            )
        except RequestException as exc:
            last_error = provider_error_row(
                custom_id=custom_id,
                request_id=request_id,
                provider=provider,
                model=model,
                status_code=0,
                request_id_header=None,
                error_payload={"type": exc.__class__.__name__, "message": str(exc)},
                attempt=attempt,
            )
            if attempt < max_attempts:
                time.sleep(retry_backoff_seconds * attempt)
                continue
            return ("error", last_error)
        response_request_id = response.headers.get("x-request-id") or response.headers.get("request-id")
        if response.ok:
            try:
                payload = response.json()
            except json.JSONDecodeError:
                payload = response.text
            return (
                "output",
                {
                    "id": request_id,
                    "custom_id": custom_id,
                    "provider": provider,
                    "model": model,
                    "response": {
                        "status_code": response.status_code,
                        "request_id": response_request_id,
                        "body": payload,
                    },
                    "error": None,
                },
            )

        try:
            error_payload: Any = response.json()
        except json.JSONDecodeError:
            error_payload = response.text
        last_error = provider_error_row(
            custom_id=custom_id,
            request_id=request_id,
            provider=provider,
            model=model,
            status_code=response.status_code,
            request_id_header=response_request_id,
            error_payload=error_payload,
            attempt=attempt,
        )
        if response.status_code in RETRIABLE_STATUS_CODES and attempt < max_attempts:
            time.sleep(retry_backoff_seconds * attempt)
            continue
        return ("error", last_error)

    assert last_error is not None
    return ("error", last_error)


def perform_request(
    *,
    provider: str,
    api_key: str,
    model: str,
    fallback_provider: str | None,
    fallback_api_key: str | None,
    fallback_model: str | None,
    row: dict[str, Any],
    timeout_seconds: int,
    max_attempts: int,
    retry_backoff_seconds: float,
) -> tuple[str, dict[str, Any]]:
    attempted: list[dict[str, str]] = []
    primary_result = perform_request_with_provider(
        provider=provider,
        api_key=api_key,
        model=model,
        row=row,
        timeout_seconds=timeout_seconds,
        max_attempts=max_attempts,
        retry_backoff_seconds=retry_backoff_seconds,
    )
    attempted.append({"provider": provider, "model": model})
    if primary_result[0] == "output" or not fallback_provider or not fallback_api_key or not fallback_model:
        primary_result[1]["attemptedProviders"] = attempted
        return primary_result

    fallback_result = perform_request_with_provider(
        provider=fallback_provider,
        api_key=fallback_api_key,
        model=fallback_model,
        row=row,
        timeout_seconds=timeout_seconds,
        max_attempts=max_attempts,
        retry_backoff_seconds=retry_backoff_seconds,
    )
    attempted.append({"provider": fallback_provider, "model": fallback_model})
    if fallback_result[0] == "output":
        fallback_result[1]["attemptedProviders"] = attempted
        fallback_result[1]["fallbackFrom"] = provider
        return fallback_result
    fallback_result[1]["attemptedProviders"] = attempted
    fallback_result[1]["fallbackFrom"] = provider
    fallback_result[1]["primaryError"] = primary_result[1]
    return fallback_result


def main() -> int:
    configure_logging()
    args = parse_args()
    api_key = provider_api_key(args.provider)
    model = provider_model(args.provider, args.model)
    fallback_provider = args.fallback_provider or ("groq" if args.provider == "cerebras" else None)
    fallback_model = provider_model(fallback_provider, args.fallback_model) if fallback_provider else None
    fallback_api_key = provider_api_key(fallback_provider) if fallback_provider else None

    _manifest = read_json(Path(args.manifest_path).resolve())
    batch_path = Path(args.batch_path).resolve()
    output_dir = Path(args.output_dir).resolve()
    request_rows = read_jsonl(batch_path)

    prepare_output_dir(output_dir, batch_path=batch_path, force=args.force)
    completed_ids = completed_custom_ids(output_dir)
    pending_rows = [row for row in request_rows if str(row["custom_id"]) not in completed_ids]

    output_path = output_dir / "output.jsonl"
    error_path = output_dir / "error.jsonl"
    progress_lock = threading.Lock()
    completed_count = existing_count(output_path)
    failed_count = existing_count(error_path)
    write_json(
        output_dir / "batch-status.json",
        status_payload(
            output_dir=output_dir,
            request_rows=request_rows,
            completed_count=completed_count,
            failed_count=failed_count,
            status="in_progress" if pending_rows else "completed",
            provider=args.provider,
            model=model,
            fallback_provider=fallback_provider,
            fallback_model=fallback_model,
        ),
    )

    LOGGER.info(
        "Running %s pending direct requests into %s with concurrency %s using %s/%s%s",
        len(pending_rows),
        output_dir,
        args.max_concurrency,
        args.provider,
        model,
        f" then {fallback_provider}/{fallback_model}" if fallback_provider and fallback_model else "",
    )

    with ThreadPoolExecutor(max_workers=max(args.max_concurrency, 1)) as executor:
        futures = [
            executor.submit(
                perform_request,
                provider=args.provider,
                api_key=api_key,
                model=model,
                fallback_provider=fallback_provider,
                fallback_api_key=fallback_api_key,
                fallback_model=fallback_model,
                row=row,
                timeout_seconds=args.request_timeout_seconds,
                max_attempts=args.max_request_attempts,
                retry_backoff_seconds=args.retry_backoff_seconds,
            )
            for row in pending_rows
        ]
        for future in as_completed(futures):
            kind, result_row = future.result()
            with progress_lock:
                if kind == "output":
                    append_jsonl(output_path, result_row)
                    completed_count += 1
                else:
                    append_jsonl(error_path, result_row)
                    failed_count += 1
                write_json(
                    output_dir / "batch-status.json",
                    status_payload(
                        output_dir=output_dir,
                        request_rows=request_rows,
                        completed_count=completed_count,
                        failed_count=failed_count,
                        status="in_progress",
                        provider=args.provider,
                        model=model,
                        fallback_provider=fallback_provider,
                        fallback_model=fallback_model,
                    ),
                )

    final_status = status_payload(
        output_dir=output_dir,
        request_rows=request_rows,
        completed_count=completed_count,
        failed_count=failed_count,
        status="completed",
        provider=args.provider,
        model=model,
        fallback_provider=fallback_provider,
        fallback_model=fallback_model,
    )
    write_json(output_dir / "batch-status.json", final_status)
    summary = {
        "syncedAt": now_iso(),
        "batchId": output_dir.name,
        "status": "completed",
        "batchDir": str(output_dir),
        "requestCounts": final_status["request_counts"],
        "mode": "direct",
        "provider": args.provider,
        "model": model,
        "fallbackProvider": fallback_provider,
        "fallbackModel": fallback_model,
    }
    write_json(output_dir / "sync-summary.json", summary)
    print(str(output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
