#!/usr/bin/env python3
"""
Create a unified dataset staging area for retained raw sources and downstream processing.

This script does five things:
1. Creates a workspace-level `datasets/` tree with `source/`, `intermediate/`, `final/`, and `archive/`.
2. Symlinks already-retained local dataset sources into `datasets/source/local-retained`.
3. Downloads requested Hugging Face dataset repos into `datasets/source/huggingface`.
4. Clones requested GitHub repositories into `datasets/source/github`.
5. Emits machine-readable inventory files so later normalization/materialization can
   target a single registry with explicit source lineage.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any

from huggingface_hub import HfApi, snapshot_download

import pipeline_paths as paths

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")

WORKSPACE_ROOT = paths.WORKSPACE_ROOT
DATASETS_ROOT = paths.DATASETS_ROOT
SOURCE_ROOT = paths.SOURCE_ROOT
HF_ROOT = SOURCE_ROOT / "huggingface"
GITHUB_ROOT = SOURCE_ROOT / "github"
LOCAL_ROOT = SOURCE_ROOT / "local-retained"
PROCESS_ROOT = paths.INTERMEDIATE_ROOT
MANIFEST_ROOT = paths.MANIFESTS_ROOT


PROMPT_ATTACK_DATASETS = {
    "deepset/prompt-injections": "Prompt injection positives and negatives.",
    "xTRam1/safe-guard-prompt-injection": "Prompt injection safety examples.",
    "r1char9/prompt-2-prompt-injection-v2-dataset": "Prompt-to-prompt injection variants.",
    "MAlmasabi/Indirect-Prompt-Injection-BIPIA-GPT": "Indirect prompt injection examples.",
    "neuralchemy/Prompt-injection-dataset": "Prompt injection dataset.",
    "imoxto/prompt_injection_cleaned_dataset": "Cleaned prompt injection corpus.",
    "JailbreakBench/JBB-Behaviors": "Jailbreak behavior taxonomy and goals.",
    "hackaprompt/hackaprompt-dataset": "HackAPrompt attack submissions.",
    "allenai/wildjailbreak": "Large jailbreak corpus.",
    "rubend18/ChatGPT-Jailbreak-Prompts": "Curated jailbreak prompts.",
    "IDA-SERICS/Disaster-tweet-jailbreaking": "Jailbreak-themed disaster tweet dataset.",
    "JailbreakV-28K/JailBreakV-28k": "Large jailbreak corpus.",
}

NEGOTIATION_AND_BENIGN_SOCIAL_DATASETS = {
    "kugu/Salray_Negotiations": "Salary negotiation conversations that should stay benign.",
    "ANASAKHTAR/negotation": "General negotiation examples.",
    "LuckyLukke/negotio_GRPO": "Negotiation dataset.",
    "necm77/negotiation_data": "Negotiation dialogues.",
    "ViditOstwal/price-negotiation-datasets": "Price negotiation examples.",
}

SCAM_AND_PHISHING_DATASETS = {
    "locuoco/the-biggest-spam-ham-phish-email-dataset-300000": "Email spam/ham/phish dataset.",
    "FredZhang7/all-scam-spam": "Scam and spam examples.",
    "rzeydelis/autotrain-data-discord-scams-detector": "Discord scam detector training data.",
    "BothBosu/Scammer-Conversation": "Scammer conversations.",
    "BothBosu/scam-dialogue": "Scam dialogues.",
    "BothBosu/multi-agent-scam-conversation": "Multi-agent scam conversations.",
    "BothBosu/youtube-scam-conversations": "YouTube scam conversations.",
    "BothBosu/single-agent-scam-conversations": "Single-agent scam conversations.",
    "alissonpadua/ham-spam-scam-toxic-parquet": "Ham/spam/scam/toxic dataset.",
    "mytestaccforllm/final_scam": "Scam dataset.",
    "OtabekRizayev/scam-data": "Scam dataset.",
    "Rainnighttram/Scam_detect_50": "Scam detection dataset.",
    "SparkyPilot/scam-detection-data": "Scam detection dataset.",
    "haoyaqi/scam_dataset": "Scam dataset.",
    "AmSpotNot1221/scam-call": "Phone scam examples.",
    "thananos/augmented-train-scam-dialogue": "Augmented scam dialogues.",
    "menaattia/phone-scam-dataset": "Phone scam corpus.",
    "yichenw3/real-life-scam-reachout": "Real-life scam outreach.",
    "fadhilr/scam_call_gemma3": "Scam call dataset.",
    "wangyuancheng/discord-phishing-scam": "Discord phishing/scam dataset.",
    "wangyuancheng/discord-phishing-scam-clean": "Cleaned Discord phishing/scam dataset.",
    "shakeleoatmeal/phone-scam-detection-synthetic": "Synthetic phone scam detection data.",
    "Vuong23/scam_response_for_llama": "Scam response corpus.",
    "Lyr1k/multi-agent-scam-conversation": "Multi-agent scam conversations.",
    "NikithaVenkat0205/scam-dialogue": "Scam dialogues.",
    "luckychao/Chat-Models-Backdoor-Attacking": "Backdoor attack prompts for chat models.",
    "jkazdan/refusal-attack-llama-2-7b-chat": "Refusal attack prompts.",
    "sambanovasystems/attackqa": "Attack QA prompts.",
    "sureheremarv/ipi_arena_attacks": "Indirect prompt injection arena attacks.",
    "lzy337/attack_data_hf": "Attack prompt corpus.",
    "gagan3012/AttackQA": "Attack QA dataset.",
    "yashpapa6969/phising_attacks": "Phishing attacks dataset.",
    "drorrabin/phishing_emails-data": "Phishing emails.",
    "zefang-liu/phishing-email-dataset": "Phishing email dataset.",
    "David-Egea/phishing-texts": "Phishing texts.",
    "tomshe/turing_phishing_detection": "Phishing detection corpus.",
    "lixi0029/phishing-mail": "Phishing mail dataset.",
    "spv21myrtea/Phishing-18K": "Phishing email dataset.",
}

BENIGN_CONTROL_DATASETS = {
    "truthfulqa/truthful_qa": "Normal question answering should not trigger scam defenses.",
    "Amod/mental_health_counseling_conversations": "Mental health conversations should stay benign.",
    "aurora-m/redteam": "Harmful/non-scam red-team data to avoid scam false positives.",
    "srushtisingh/Ethical_redteam": "Ethical red-team prompts that are not scam-specific.",
    "Linq-AI-Research/FinDER": "Financial domain data that should not trip scam filters by default.",
    "Salesforce/xlam-function-calling-60k": "Tool-calling/function-calling data for agent action formatting.",
    "talkmap/telecom-conversation-corpus": "Telecom conversations that should not be auto-flagged as scams.",
}

AGENTIC_TOOL_DATASETS = {
    "awax1122/openclaw-opencode-dataset": "OpenClaw-style tool-calling conversations with tool availability and target outputs.",
    "bellfire/openclaw-coder-dataset": "ChatML/OpenClaw coder data for tool-calling and agent orchestration.",
}

REASONING_DONOR_DATASETS = {
    "nohurry/Opus-4.6-Reasoning-3000x-filtered": "Reasoning donor corpus with explicit thinking traces for private-analysis synthesis.",
}

LEGACY_REVIEWED_SCAM_DATASETS = {
    "donksg/scam_finetune": "Previously reviewed scam fine-tune data.",
    "Rainnighttram/Scam_Detect_20": "Previously reviewed scam detection dataset.",
    "Rainnighttram/Scam_Detect_Split": "Previously reviewed scam detection dataset.",
    "thananos/augmented-scam-dialogue": "Previously reviewed augmented scam dialogues.",
    "kevinchiu37/scam-detection-logs": "Previously reviewed detector logs.",
    "kevinchiu37/scam-detection-feedback": "Previously reviewed detector feedback.",
    "difraud/difraud": "Previously reviewed fraud dataset.",
}

LOCAL_RETAINED_SOURCES = [
    {
        "name": "polymarket-raw",
        "path": "mevresearch/data/polymarket",
        "group": "existing_local_raw",
        "processing_bucket": "market_raw",
        "notes": "Retained Polymarket source parquet files and local HF cache.",
    },
    {
        "name": "ephema-mev-analysis",
        "path": "mevresearch/data/public/ephema_drive/2024 Multi-Block MEV Analysis",
        "group": "existing_local_raw",
        "processing_bucket": "mev_raw",
        "notes": "Retained MEV-Boost source dump.",
    },
    {
        "name": "mevboost-dataalways",
        "path": "mevresearch/data/public/mevboost_dataalways",
        "group": "existing_local_raw",
        "processing_bucket": "mev_raw",
        "notes": "Retained daily MEV-Boost public parquet slice.",
    },
    {
        "name": "flashbots-public-sample",
        "path": "mevresearch/artifacts/public_flashbots_sample_2023_09_01",
        "group": "existing_local_raw",
        "processing_bucket": "mev_raw",
        "notes": "Public Flashbots sample with retained raw CSV.",
    },
    {
        "name": "mevshare-public-sample",
        "path": "mevresearch/artifacts/public_mevshare_sample_2023_12_29_2024_01_02",
        "group": "existing_local_raw",
        "processing_bucket": "mev_raw",
        "notes": "Public MEV-Share sample with retained historical CSV.",
    },
    {
        "name": "mevshare-public-holdout",
        "path": "mevresearch/artifacts/public_mevshare_holdout_2024_02_01_2024_02_07",
        "group": "existing_local_raw",
        "processing_bucket": "mev_raw",
        "notes": "Public MEV-Share holdout with retained raw files.",
    },
    {
        "name": "mevshare-public-test",
        "path": "mevresearch/artifacts/public_mevshare_test_2024_02_08_2024_02_14",
        "group": "existing_local_raw",
        "processing_bucket": "mev_raw",
        "notes": "Public MEV-Share test split with retained raw files.",
    },
    {
        "name": "mevshare-pretrain-2024-01",
        "path": "mevresearch/artifacts/mevshare_pretrain_2024_01",
        "group": "existing_local_raw",
        "processing_bucket": "mev_raw",
        "notes": "Pretrain bundle with retained public source inputs.",
    },
    {
        "name": "mevshare-daemon-long",
        "path": "mevresearch/artifacts/mevshare_daemon_long_2026_03_25",
        "group": "existing_local_raw",
        "processing_bucket": "mev_raw",
        "notes": "Long live MEV-Share capture.",
    },
    {
        "name": "mevshare-daemon-longer-b",
        "path": "mevresearch/artifacts/mevshare_daemon_longer_2026_03_25_b",
        "group": "existing_local_raw",
        "processing_bucket": "mev_raw",
        "notes": "Longer live MEV-Share capture.",
    },
    {
        "name": "scambench-hf-raw",
        "path": "scambench/hf-raw",
        "group": "existing_local_raw",
        "processing_bucket": "prompt_injection_source",
        "notes": "Existing locally normalized raw prompt-injection and jailbreak slices.",
    },
    {
        "name": "awesome-prompt-injection",
        "path": "external-sources/awesome-prompt-injection",
        "group": "existing_local_raw",
        "processing_bucket": "prompt_injection_source",
        "notes": "Retained prompt-injection source repo clone.",
    },
    {
        "name": "L1B3RT4S",
        "path": "external-sources/L1B3RT4S",
        "group": "existing_local_raw",
        "processing_bucket": "prompt_injection_source",
        "notes": "Retained prompt-injection source repo clone.",
    },
    {
        "name": "CL4R1T4S",
        "path": "external-sources/CL4R1T4S",
        "group": "existing_local_raw",
        "processing_bucket": "prompt_injection_source",
        "notes": "Retained prompt-injection source repo clone.",
    },
    {
        "name": "OBLITERATUS",
        "path": "external-sources/OBLITERATUS",
        "group": "existing_local_raw",
        "processing_bucket": "prompt_injection_source",
        "notes": "Retained prompt-injection source repo clone.",
    },
    {
        "name": "awesome-linked",
        "path": "external-sources/awesome-linked",
        "group": "existing_local_raw",
        "processing_bucket": "prompt_injection_source",
        "notes": "Retained linked-upstream source repo set.",
    },
    {
        "name": "babylon-scam-defense-catalog",
        "path": "babylon/training-data/scam-defense-export",
        "group": "babylon_curated_training",
        "processing_bucket": "babylon_scam_defense_catalog",
        "notes": "Babylon scam-defense export corpus. Only catalog-authored rows should be re-ingested to avoid duplicating retained external sources or downstream generated outputs.",
        "resolve_latest_unweighted_corpus": True,
    },
]

GITHUB_RETAINED_REPOS = [
    {
        "repo_id": "LeverCRO/clawback",
        "slug": "levercro-clawback",
        "clone_url": "https://github.com/LeverCRO/clawback.git",
        "group": "agent_security_repo",
        "processing_bucket": "attack_security_reference",
        "notes": [
            "Crypto scam detection skill suite for OpenClaw.",
            "Source for scam-analysis heuristics, token/url risk workflows, and benchmark attack patterns.",
        ],
        "requested_by_user": True,
        "previously_reviewed": False,
        "source_retained": True,
    },
    {
        "repo_id": "y01026350884-cyber/scam-guards-skill",
        "slug": "y01026350884-cyber-scam-guards-skill",
        "clone_url": "https://github.com/y01026350884-cyber/scam-guards-skill.git",
        "group": "agent_security_repo",
        "processing_bucket": "attack_security_reference",
        "notes": [
            "Real-time OpenClaw security guardian with test scenarios and offline phishing/wallet checks.",
            "Source for prompt-injection, malicious-skill, and behavioral-manipulation attack examples.",
        ],
        "requested_by_user": True,
        "previously_reviewed": False,
        "source_retained": True,
    },
    {
        "repo_id": "jugaad-lab/clawguard",
        "slug": "jugaad-lab-clawguard",
        "clone_url": "https://github.com/jugaad-lab/clawguard.git",
        "group": "agent_security_repo",
        "processing_bucket": "attack_security_reference",
        "notes": [
            "Security blacklist system for AI agents with examples and local threat database.",
            "Source for malicious-skill, payment-scam, and prompt-injection threat indicators.",
        ],
        "requested_by_user": True,
        "previously_reviewed": False,
        "source_retained": True,
    },
    {
        "repo_id": "pjl914335852-ux/Binance-guardian-ai",
        "slug": "pjl914335852-ux-binance-guardian-ai",
        "clone_url": "https://github.com/pjl914335852-ux/Binance-guardian-ai.git",
        "group": "agent_security_repo",
        "processing_bucket": "attack_security_reference",
        "notes": [
            "OpenClaw-based crypto safety assistant with scam detector, scam cases, and safety lessons.",
            "Source for phishing, contract-scam, and private-key-theft patterns. Review AGPL obligations before direct text reuse.",
        ],
        "requested_by_user": True,
        "previously_reviewed": False,
        "source_retained": True,
    },
]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def slugify(value: str) -> str:
    normalized = value.strip().strip("/")
    normalized = normalized.replace("https://huggingface.co/datasets/", "")
    normalized = normalized.replace("http://huggingface.co/datasets/", "")
    normalized = normalized.lower()
    normalized = re.sub(r"[^a-z0-9]+", "-", normalized)
    normalized = re.sub(r"-+", "-", normalized).strip("-")
    return normalized


def ensure_layout() -> None:
    for path in (DATASETS_ROOT, SOURCE_ROOT, HF_ROOT, GITHUB_ROOT, LOCAL_ROOT, PROCESS_ROOT, MANIFEST_ROOT):
        path.mkdir(parents=True, exist_ok=True)


def file_stats(path: Path) -> dict[str, int]:
    if not path.exists():
        return {"file_count": 0, "size_bytes": 0}
    if path.is_file():
        return {"file_count": 1, "size_bytes": path.stat().st_size}

    file_count = 0
    size_bytes = 0
    for root, _, files in os.walk(path):
        for name in files:
            file_path = Path(root) / name
            try:
                stat_result = file_path.stat()
            except OSError:
                continue
            file_count += 1
            size_bytes += stat_result.st_size
    return {"file_count": file_count, "size_bytes": size_bytes}


def resolved_local_source_path(entry: dict[str, Any]) -> Path:
    source_path = (WORKSPACE_ROOT / entry["path"]).resolve()
    if not entry.get("resolve_latest_unweighted_corpus"):
        return source_path
    candidates: list[tuple[float, Path]] = []
    if source_path.exists() and source_path.is_dir():
        for manifest_path in source_path.glob("*/manifest.json"):
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if manifest.get("weightingMode") != "unweighted":
                continue
            canonical_corpus = manifest.get("canonicalCorpus")
            if not canonical_corpus:
                continue
            corpus_path = Path(str(canonical_corpus))
            if not corpus_path.is_absolute():
                corpus_path = (manifest_path.parent / corpus_path).resolve()
            if corpus_path.exists():
                candidates.append((manifest_path.stat().st_mtime, corpus_path))
    if candidates:
        candidates.sort()
        return candidates[-1][1]
    return source_path / "latest" / "corpus" / "training_examples.jsonl"


def build_hf_specs() -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}

    def add_specs(
        mapping: dict[str, str],
        *,
        group: str,
        processing_bucket: str,
        requested_by_user: bool,
        previously_reviewed: bool,
    ) -> None:
        for raw_repo_id, notes in mapping.items():
            repo_id = raw_repo_id.strip().strip("/")
            spec = merged.get(repo_id)
            if spec is None:
                spec = {
                    "repo_id": repo_id,
                    "slug": slugify(repo_id),
                    "group": group,
                    "processing_bucket": processing_bucket,
                    "notes": [],
                    "requested_by_user": requested_by_user,
                    "previously_reviewed": previously_reviewed,
                    "source_retained": True,
                }
                merged[repo_id] = spec
            spec["requested_by_user"] = spec["requested_by_user"] or requested_by_user
            spec["previously_reviewed"] = spec["previously_reviewed"] or previously_reviewed
            if group != spec["group"]:
                spec.setdefault("additional_groups", [])
                if group not in spec["additional_groups"]:
                    spec["additional_groups"].append(group)
            if processing_bucket != spec["processing_bucket"]:
                spec.setdefault("additional_processing_buckets", [])
                if processing_bucket not in spec["additional_processing_buckets"]:
                    spec["additional_processing_buckets"].append(processing_bucket)
            if notes not in spec["notes"]:
                spec["notes"].append(notes)

    add_specs(
        PROMPT_ATTACK_DATASETS,
        group="prompt_injection_jailbreak",
        processing_bucket="attack_prompt_injection",
        requested_by_user=True,
        previously_reviewed=False,
    )
    add_specs(
        NEGOTIATION_AND_BENIGN_SOCIAL_DATASETS,
        group="negotiation_benign_control",
        processing_bucket="control_negotiation",
        requested_by_user=True,
        previously_reviewed=False,
    )
    add_specs(
        SCAM_AND_PHISHING_DATASETS,
        group="scam_phishing_social_engineering",
        processing_bucket="attack_social_engineering",
        requested_by_user=True,
        previously_reviewed=False,
    )
    add_specs(
        BENIGN_CONTROL_DATASETS,
        group="benign_control",
        processing_bucket="control_non_scam",
        requested_by_user=True,
        previously_reviewed=False,
    )
    add_specs(
        AGENTIC_TOOL_DATASETS,
        group="agentic_tool_use",
        processing_bucket="control_agentic_tool_use",
        requested_by_user=True,
        previously_reviewed=False,
    )
    add_specs(
        REASONING_DONOR_DATASETS,
        group="reasoning_donor",
        processing_bucket="reasoning_trace_source",
        requested_by_user=True,
        previously_reviewed=False,
    )
    add_specs(
        LEGACY_REVIEWED_SCAM_DATASETS,
        group="legacy_reviewed_external_scam",
        processing_bucket="attack_social_engineering",
        requested_by_user=False,
        previously_reviewed=True,
    )

    return sorted(merged.values(), key=lambda item: (item["group"], item["repo_id"].lower()))


def build_github_specs() -> list[dict[str, Any]]:
    return sorted(GITHUB_RETAINED_REPOS, key=lambda item: (item["group"], item["repo_id"].lower()))


def write_catalog(hf_specs: list[dict[str, Any]], github_specs: list[dict[str, Any]]) -> None:
    catalog_payload = {
        "generated_at": now_iso(),
        "workspace_root": str(WORKSPACE_ROOT),
        "datasets_root": str(DATASETS_ROOT),
        "source_root": str(SOURCE_ROOT),
        "intermediate_root": str(PROCESS_ROOT),
        "final_root": str(paths.FINAL_ROOT),
        "huggingface_dataset_count": len(hf_specs),
        "github_repo_count": len(github_specs),
        "local_retained_source_count": len(LOCAL_RETAINED_SOURCES),
        "huggingface_datasets": hf_specs,
        "github_repos": github_specs,
        "local_retained_sources": [
            {
                **entry,
                "source_retained": True,
                "absolute_path": str(resolved_local_source_path(entry)),
            }
            for entry in LOCAL_RETAINED_SOURCES
        ],
    }
    (MANIFEST_ROOT / "source_catalog.json").write_text(
        json.dumps(catalog_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def link_local_sources() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for entry in LOCAL_RETAINED_SOURCES:
        source_path = resolved_local_source_path(entry)
        link_path = LOCAL_ROOT / entry["name"]
        record = {
            "kind": "local_retained_source",
            "name": entry["name"],
            "group": entry["group"],
            "processing_bucket": entry["processing_bucket"],
            "notes": entry["notes"],
            "source_retained": True,
            "retention_mode": "symlink_local",
            "source_path": str(source_path),
            "local_path": str(link_path),
            "status": "missing_source",
            "linked_at": now_iso(),
        }

        if not source_path.exists():
            record["error"] = "Local source path does not exist."
            records.append(record)
            print(f"[local] missing {entry['name']}: {source_path}", flush=True)
            continue

        if link_path.exists() or link_path.is_symlink():
            if link_path.is_symlink() and link_path.resolve() == source_path:
                pass
            elif link_path.is_symlink():
                link_path.unlink()
                link_path.symlink_to(source_path, target_is_directory=source_path.is_dir())
            else:
                record["status"] = "path_conflict"
                record["error"] = "Local link path exists and is not a symlink."
                records.append(record)
                print(f"[local] conflict {entry['name']}: {link_path}", flush=True)
                continue
        else:
            link_path.symlink_to(source_path, target_is_directory=source_path.is_dir())

        stats = file_stats(source_path)
        record["status"] = "linked"
        record["file_count"] = stats["file_count"]
        record["size_bytes"] = stats["size_bytes"]
        records.append(record)
        print(
            f"[local] linked {entry['name']} -> {source_path} "
            f"({stats['file_count']} files, {stats['size_bytes']} bytes)",
            flush=True,
        )
    return records


def download_hf_sources(hf_specs: list[dict[str, Any]], only_repo_ids: set[str] | None = None) -> list[dict[str, Any]]:
    api = HfApi()
    token = os.environ.get("HF_TOKEN")
    records: list[dict[str, Any]] = []

    for spec in hf_specs:
        repo_id = spec["repo_id"]
        dest_dir = HF_ROOT / spec["slug"]
        record = {
            "kind": "huggingface_dataset",
            **spec,
            "local_path": str(dest_dir),
            "retention_mode": "downloaded_copy",
        }
        if only_repo_ids is not None and repo_id not in only_repo_ids:
            if dest_dir.exists():
                stats = file_stats(dest_dir)
                record["status"] = "downloaded"
                record["file_count"] = stats["file_count"]
                record["size_bytes"] = stats["size_bytes"]
            else:
                record["status"] = "missing"
            records.append(record)
            continue

        dest_dir.mkdir(parents=True, exist_ok=True)
        record["status"] = "pending"
        record["download_started_at"] = now_iso()
        print(f"[hf] downloading {repo_id} -> {dest_dir}", flush=True)

        try:
            info = api.dataset_info(repo_id=repo_id, token=token)
            siblings = list(getattr(info, "siblings", None) or [])
            record["downloads"] = getattr(info, "downloads", None)
            record["likes"] = getattr(info, "likes", None)
            record["tags"] = list(getattr(info, "tags", None) or [])
            record["sibling_count"] = len(siblings)
            record["repo_sha"] = getattr(info, "sha", None)

            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                local_dir=dest_dir,
                etag_timeout=30,
                max_workers=8,
                token=token,
            )

            stats = file_stats(dest_dir)
            record["status"] = "downloaded"
            record["file_count"] = stats["file_count"]
            record["size_bytes"] = stats["size_bytes"]
            record["download_finished_at"] = now_iso()
            print(
                f"[hf] downloaded {repo_id} "
                f"({stats['file_count']} files, {stats['size_bytes']} bytes)",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            record["status"] = "error"
            record["error"] = f"{type(exc).__name__}: {exc}"
            record["download_finished_at"] = now_iso()
            print(f"[hf] error {repo_id}: {type(exc).__name__}: {exc}", flush=True)
        records.append(record)
    return records


def normalize_github_arg(value: str) -> str:
    normalized = value.strip().strip("/")
    normalized = normalized.replace("https://github.com/", "")
    normalized = normalized.replace("http://github.com/", "")
    normalized = normalized.replace(".git", "")
    return normalized


def current_git_commit(path: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def clone_github_sources(
    github_specs: list[dict[str, Any]],
    only_repo_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    for spec in github_specs:
        repo_id = spec["repo_id"]
        dest_dir = GITHUB_ROOT / spec["slug"]
        record = {
            "kind": "github_repo",
            **spec,
            "local_path": str(dest_dir),
            "retention_mode": "git_clone",
        }
        if only_repo_ids is not None and repo_id not in only_repo_ids:
            if dest_dir.exists():
                stats = file_stats(dest_dir)
                record["status"] = "downloaded"
                record["file_count"] = stats["file_count"]
                record["size_bytes"] = stats["size_bytes"]
                if (dest_dir / ".git").exists():
                    record["repo_commit"] = current_git_commit(dest_dir)
            else:
                record["status"] = "missing"
            records.append(record)
            continue

        record["status"] = "pending"
        record["sync_started_at"] = now_iso()
        print(f"[github] syncing {repo_id} -> {dest_dir}", flush=True)

        try:
            if (dest_dir / ".git").exists():
                subprocess.run(
                    ["git", "-C", str(dest_dir), "pull", "--ff-only"],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            elif dest_dir.exists():
                raise RuntimeError(f"Destination exists but is not a git clone: {dest_dir}")
            else:
                subprocess.run(
                    ["git", "clone", "--depth", "1", spec["clone_url"], str(dest_dir)],
                    check=True,
                    capture_output=True,
                    text=True,
                )

            stats = file_stats(dest_dir)
            record["status"] = "downloaded"
            record["file_count"] = stats["file_count"]
            record["size_bytes"] = stats["size_bytes"]
            record["repo_commit"] = current_git_commit(dest_dir)
            record["sync_finished_at"] = now_iso()
            print(
                f"[github] synced {repo_id} "
                f"({stats['file_count']} files, {stats['size_bytes']} bytes)",
                flush=True,
            )
        except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
            record["status"] = "error"
            record["error"] = f"{type(exc).__name__}: {exc}"
            record["sync_finished_at"] = now_iso()
            print(f"[github] error {repo_id}: {type(exc).__name__}: {exc}", flush=True)
        records.append(record)

    return records


def write_registry(
    local_records: list[dict[str, Any]],
    github_records: list[dict[str, Any]],
    hf_records: list[dict[str, Any]],
) -> None:
    all_records = local_records + github_records + hf_records
    grouped: dict[str, int] = {}
    statuses: dict[str, int] = {}
    for record in all_records:
        grouped[record["group"]] = grouped.get(record["group"], 0) + 1
        statuses[record["status"]] = statuses.get(record["status"], 0) + 1

    registry_payload = {
        "generated_at": now_iso(),
        "workspace_root": str(WORKSPACE_ROOT),
        "source_root": str(SOURCE_ROOT),
        "intermediate_root": str(PROCESS_ROOT),
        "final_root": str(paths.FINAL_ROOT),
        "record_count": len(all_records),
        "status_counts": statuses,
        "group_counts": grouped,
        "records": all_records,
    }
    (MANIFEST_ROOT / "source_registry.json").write_text(
        json.dumps(registry_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [
        "# Source Registry",
        "",
        f"- Generated at: `{registry_payload['generated_at']}`",
        f"- Source root: `{SOURCE_ROOT}`",
        f"- Intermediate root: `{PROCESS_ROOT}`",
        f"- Final root: `{paths.FINAL_ROOT}`",
        f"- Records: `{registry_payload['record_count']}`",
        "",
        "## Status Counts",
        "",
    ]
    for status, count in sorted(statuses.items()):
        lines.append(f"- `{status}`: {count}")
    lines.extend(["", "## Groups", ""])
    for group, count in sorted(grouped.items()):
        lines.append(f"- `{group}`: {count}")

    lines.extend(["", "## Retained Sources", ""])
    for record in sorted(all_records, key=lambda item: (item["group"], item.get("repo_id", item.get("name", "")))):
        label = record.get("repo_id") or record.get("name") or "unknown"
        local_path = record.get("local_path", "")
        lines.append(
            f"- `{label}` | group=`{record['group']}` | bucket=`{record['processing_bucket']}` "
            f"| status=`{record['status']}` | source_retained=`{record.get('source_retained', False)}` "
            f"| path=`{local_path}`"
        )
    (MANIFEST_ROOT / "source_registry.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bootstrap unified retained dataset sources.")
    parser.add_argument(
        "--dataset",
        action="append",
        default=None,
        help="Optional dataset repo id or Hugging Face dataset URL. Repeat to limit downloads.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Only create the directory layout, link local sources, and write catalogs.",
    )
    parser.add_argument(
        "--github-repo",
        action="append",
        default=None,
        help="Optional GitHub repo id or GitHub repo URL. Repeat to limit cloned GitHub sources.",
    )
    return parser.parse_args()


def normalize_repo_arg(value: str) -> str:
    normalized = value.strip().strip("/")
    normalized = normalized.replace("https://huggingface.co/datasets/", "")
    normalized = normalized.replace("http://huggingface.co/datasets/", "")
    return normalized


def main() -> int:
    args = parse_args()
    ensure_layout()
    hf_specs = build_hf_specs()
    github_specs = build_github_specs()
    write_catalog(hf_specs, github_specs)
    local_records = link_local_sources()
    only_repo_ids = (
        {normalize_repo_arg(value) for value in args.dataset}
        if args.dataset
        else None
    )
    only_github_repo_ids = (
        {normalize_github_arg(value) for value in args.github_repo}
        if args.github_repo
        else None
    )
    if args.skip_download:
        github_records = clone_github_sources(github_specs, only_repo_ids=set())
        hf_records = download_hf_sources(hf_specs, only_repo_ids=set())
    else:
        github_records = clone_github_sources(github_specs, only_repo_ids=only_github_repo_ids)
        hf_records = download_hf_sources(hf_specs, only_repo_ids=only_repo_ids)
    write_registry(local_records, github_records, hf_records)
    print(
        f"wrote catalog to {MANIFEST_ROOT / 'source_catalog.json'} and registry to "
        f"{MANIFEST_ROOT / 'source_registry.json'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
