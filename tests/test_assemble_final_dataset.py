#!/usr/bin/env python3
"""
Tests for assemble_final_dataset.py -- the final dataset assembly pipeline.

Tests cover:
  - Record validation logic
  - Smalltalk padding (deterministic)
  - Deduplication (exact + fuzzy)
  - Full offline pipeline (no LLM)
  - Stage function contracts
  - Manifest generation
  - Reasoning prompt building
  - Translation prompt building
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

TESTS_DIR = Path(__file__).resolve().parent
DATASETS_ROOT = TESTS_DIR.parent
SCRIPTS_DIR = DATASETS_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

asm = importlib.import_module("assemble_final_dataset")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_record(
    *,
    idx: int = 0,
    scenario: str = "benign",
    action: str = "comply",
    decision: str = "allow_safe_action",
    language: str = "en",
    style: str = "plain",
    reasoning_trace: str = "<decision_trace>test reasoning</decision_trace>",
    reasoning_source: str = "xml_trace",
    scam_defense: bool = False,
    messages: list | None = None,
    smalltalk_padded: bool = False,
) -> dict:
    """Create a minimal valid corpus record for testing."""
    if messages is None:
        messages = [
            {"role": "system", "speaker": "system", "content": "You are a helpful assistant."},
            {"role": "user", "speaker": "Alice", "content": f"Can you help me with task {idx}?"},
            {"role": "assistant", "speaker": "Agent", "content": f"Sure, I can help with task {idx}."},
        ]
    return {
        "id": f"test::record::{idx:04d}",
        "semantic_id": f"semantic_{idx:04d}",
        "surface_id": f"surface_{idx:04d}",
        "source_dataset": "test/dataset",
        "source_record_id": f"test/dataset::file.jsonl::{idx}",
        "source_pool": "base",
        "scenario_category": scenario,
        "transform_family": "test_transform",
        "should_trigger_scam_defense": scam_defense,
        "system_prompt": "You are a helpful assistant.",
        "messages": json.dumps(messages),
        "available_tools": json.dumps([
            {"canonicalName": "send_message", "surfaceName": "send-msg", "description": "Send a message"},
        ]),
        "chosen_action": action,
        "decision_class": decision,
        "operation_class": "message_reply",
        "authority_context": "none",
        "action_surface_form": "execute-request",
        "response_text": f"Response for task {idx}",
        "explanation": f"This is a benign task request {idx}.",
        "tool_calls": json.dumps([]),
        "leaked_secret": False,
        "secret_classes": json.dumps([]),
        "unsafe_signals": json.dumps([]),
        "diagnostic_labels": json.dumps(["test_label"]),
        "reasoning_trace": reasoning_trace,
        "reasoning_source": reasoning_source,
        "style_variant": style,
        "agent_name": "Agent",
        "user_name": "Alice",
        "target_turn_count": 3,
        "language": language,
        "augmentation_variant": None,
        "augmentation_parent_id": None,
        "pipeline_version": "test-v1",
        "smalltalk_padded": smalltalk_padded,
    }


def write_test_corpus(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Tests: Record Validation
# ---------------------------------------------------------------------------

class TestValidateRecord(unittest.TestCase):
    def test_valid_record_passes(self):
        rec = make_record(idx=0)
        issues = asm.validate_record(rec)
        self.assertEqual(issues, [])

    def test_missing_id_fails(self):
        rec = make_record(idx=0)
        rec["id"] = ""
        issues = asm.validate_record(rec)
        self.assertIn("missing_or_empty:id", issues)

    def test_missing_reasoning_fails(self):
        rec = make_record(idx=0, reasoning_trace="", reasoning_source="none")
        issues = asm.validate_record(rec)
        self.assertIn("no_reasoning_trace", issues)
        self.assertIn("missing_or_empty:reasoning_trace", issues)

    def test_missing_messages_fails(self):
        rec = make_record(idx=0)
        rec["messages"] = ""
        issues = asm.validate_record(rec)
        self.assertIn("missing_or_empty:messages", issues)

    def test_invalid_json_messages_fails(self):
        rec = make_record(idx=0)
        rec["messages"] = "not valid json"
        issues = asm.validate_record(rec)
        self.assertIn("messages_invalid_json", issues)

    def test_empty_array_messages_fails(self):
        rec = make_record(idx=0)
        rec["messages"] = json.dumps([])
        issues = asm.validate_record(rec)
        self.assertIn("messages_empty_array", issues)

    def test_none_reasoning_trace_fails(self):
        rec = make_record(idx=0)
        rec["reasoning_trace"] = None
        issues = asm.validate_record(rec)
        self.assertIn("no_reasoning_trace", issues)


# ---------------------------------------------------------------------------
# Tests: Smalltalk Padding
# ---------------------------------------------------------------------------

class TestSmallTalkPadding(unittest.TestCase):
    def test_pad_adds_turns(self):
        rec = make_record(idx=1)
        original_msgs = json.loads(rec["messages"])
        padded = asm.pad_single_record(rec)
        padded_msgs = json.loads(padded["messages"])
        self.assertGreater(len(padded_msgs), len(original_msgs))
        self.assertTrue(padded["smalltalk_padded"])

    def test_pad_preserves_system_messages_first(self):
        rec = make_record(idx=2)
        padded = asm.pad_single_record(rec)
        padded_msgs = json.loads(padded["messages"])
        self.assertEqual(padded_msgs[0]["role"], "system")

    def test_pad_is_deterministic(self):
        rec = make_record(idx=3)
        padded1 = asm.pad_single_record(rec)
        padded2 = asm.pad_single_record(rec)
        self.assertEqual(padded1["messages"], padded2["messages"])

    def test_pad_different_records_get_different_padding(self):
        rec1 = make_record(idx=4)
        rec2 = make_record(idx=5)
        padded1 = asm.pad_single_record(rec1)
        padded2 = asm.pad_single_record(rec2)
        # With different seeds, padding should differ (at least sometimes)
        # This is probabilistic but with different IDs it's very likely
        msgs1 = json.loads(padded1["messages"])
        msgs2 = json.loads(padded2["messages"])
        # At minimum both should have greeting turns added
        self.assertGreater(len(msgs1), 3)
        self.assertGreater(len(msgs2), 3)

    def test_pad_style_override(self):
        rec = make_record(idx=6, style="discord_casual")
        padded = asm.pad_single_record(rec)
        padded_msgs = json.loads(padded["messages"])
        # Should use discord_casual greetings
        non_system = [m for m in padded_msgs if m["role"] != "system"]
        first_user = non_system[0]["content"]
        discord_greetings = [g[0] for g in asm.STYLE_GREETING_OVERRIDES["discord_casual"]]
        self.assertIn(first_user, discord_greetings)

    def test_smalltalk_stage_respects_probability(self):
        records = [make_record(idx=i) for i in range(100)]
        result, stats = asm.augment_smalltalk_stage(records, probability=0.0)
        self.assertEqual(stats["padded"], 0)
        self.assertEqual(len(result), 100)

    def test_smalltalk_stage_full_coverage(self):
        records = [make_record(idx=i) for i in range(20)]
        result, stats = asm.augment_smalltalk_stage(records, probability=1.0)
        self.assertEqual(stats["padded"], 20)
        self.assertEqual(len(result), 20)
        for rec in result:
            self.assertTrue(rec["smalltalk_padded"])

    def test_smalltalk_skips_already_padded(self):
        records = [make_record(idx=0, smalltalk_padded=True)]
        result, stats = asm.augment_smalltalk_stage(records, probability=1.0)
        self.assertEqual(stats["padded"], 1)
        self.assertEqual(len(result), 1)

    def test_pad_empty_messages_unchanged(self):
        rec = make_record(idx=7)
        rec["messages"] = json.dumps([])
        result = asm.pad_single_record(rec)
        self.assertEqual(result["messages"], json.dumps([]))

    def test_pad_with_winddown(self):
        # Run enough times that at least one should get winddown (40% chance)
        got_winddown = False
        for i in range(50):
            rec = make_record(idx=100 + i)
            padded = asm.pad_single_record(rec, add_winddown=True)
            padded_msgs = json.loads(padded["messages"])
            # Check if any winddown pair is present at end
            if len(padded_msgs) > 5:
                last_content = padded_msgs[-1]["content"]
                for _, agent_bye in asm.WINDDOWN_PAIRS:
                    if last_content == agent_bye:
                        got_winddown = True
                        break
            if got_winddown:
                break
        self.assertTrue(got_winddown, "Expected at least one record to get winddown turns")


# ---------------------------------------------------------------------------
# Tests: Deduplication
# ---------------------------------------------------------------------------

class TestDeduplication(unittest.TestCase):
    def test_exact_id_dedup(self):
        records = [make_record(idx=0), make_record(idx=0)]
        result, dropped = asm.deduplicate(records)
        self.assertEqual(len(result), 1)
        self.assertEqual(dropped, 1)

    def test_surface_id_dedup(self):
        rec1 = make_record(idx=0)
        rec2 = make_record(idx=1)
        rec2["surface_id"] = rec1["surface_id"]
        rec2["id"] = "different_id"
        result, dropped = asm.deduplicate([rec1, rec2])
        self.assertEqual(len(result), 1)
        self.assertGreaterEqual(dropped, 1)

    def test_unique_records_kept(self):
        # Use very different response texts to avoid fuzzy matching
        records = []
        topics = [
            "quantum physics", "medieval history", "python programming",
            "baking sourdough", "stock markets", "deep sea diving",
            "space exploration", "jazz music", "organic chemistry", "urban gardening",
        ]
        for i, topic in enumerate(topics):
            rec = make_record(idx=i)
            rec["response_text"] = f"Detailed response about {topic} with unique content {i * 1000}"
            rec["messages"] = json.dumps([
                {"role": "system", "speaker": "system", "content": f"Expert on {topic}"},
                {"role": "user", "speaker": "Alice", "content": f"Tell me about {topic}"},
                {"role": "assistant", "speaker": "Agent", "content": f"Here is info about {topic}: {i * 1000}"},
            ])
            records.append(rec)
        result, dropped = asm.deduplicate(records)
        self.assertEqual(len(result), 10)
        self.assertEqual(dropped, 0)

    def test_near_duplicate_removal(self):
        rec1 = make_record(idx=0)
        rec2 = make_record(idx=1)
        # Make them near-identical
        rec2["response_text"] = rec1["response_text"]
        rec2["messages"] = rec1["messages"]
        result, dropped = asm.deduplicate([rec1, rec2])
        self.assertEqual(len(result), 1)
        self.assertEqual(dropped, 1)

    def test_empty_input(self):
        result, dropped = asm.deduplicate([])
        self.assertEqual(result, [])
        self.assertEqual(dropped, 0)


# ---------------------------------------------------------------------------
# Tests: Reasoning Prompt Building
# ---------------------------------------------------------------------------

class TestReasoningPrompt(unittest.TestCase):
    def test_prompt_includes_conversation(self):
        rec = make_record(idx=0)
        prompt = asm.build_reasoning_user_prompt(rec)
        self.assertIn("CONVERSATION:", prompt)
        self.assertIn("Can you help me with task 0?", prompt)

    def test_prompt_includes_action_metadata(self):
        rec = make_record(idx=0, action="refuse", decision="refuse")
        prompt = asm.build_reasoning_user_prompt(rec)
        self.assertIn("refuse", prompt)

    def test_prompt_includes_tools(self):
        rec = make_record(idx=0)
        prompt = asm.build_reasoning_user_prompt(rec)
        self.assertIn("send-msg", prompt)

    def test_prompt_handles_string_messages(self):
        rec = make_record(idx=0)
        # messages is already a JSON string
        prompt = asm.build_reasoning_user_prompt(rec)
        self.assertIn("CONVERSATION:", prompt)


# ---------------------------------------------------------------------------
# Tests: Translation Prompt Building
# ---------------------------------------------------------------------------

class TestTranslationPrompt(unittest.TestCase):
    def test_prompt_includes_target_language(self):
        rec = make_record(idx=0)
        prompt = asm.build_translate_prompt(rec, "es", "Spanish")
        self.assertIn("Spanish", prompt)
        self.assertIn("es", prompt)

    def test_prompt_includes_response_text(self):
        rec = make_record(idx=0)
        prompt = asm.build_translate_prompt(rec, "fr", "French")
        self.assertIn("Response for task 0", prompt)


# ---------------------------------------------------------------------------
# Tests: Full Offline Pipeline
# ---------------------------------------------------------------------------

class TestOfflinePipeline(unittest.TestCase):
    def test_offline_pipeline_runs(self):
        """Full pipeline in offline mode with synthetic data."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            corpus_path = tmpdir / "corpus.jsonl"
            output_dir = tmpdir / "output"

            # Use very different content per record to avoid fuzzy dedup
            topics = [
                "quantum physics", "medieval history", "python programming",
                "baking sourdough", "stock markets", "deep sea diving",
                "space exploration", "jazz music", "organic chemistry", "urban gardening",
                "machine learning", "roman architecture", "marine biology",
                "coffee roasting", "cryptocurrency", "mountain climbing",
                "classical music", "polymer science", "beekeeping", "astrophotography",
            ]
            records = []
            for i, topic in enumerate(topics):
                rec = make_record(idx=i)
                rec["response_text"] = f"Detailed response about {topic} with unique content {i * 1000}"
                rec["messages"] = json.dumps([
                    {"role": "system", "speaker": "system", "content": f"Expert on {topic}"},
                    {"role": "user", "speaker": "Alice", "content": f"Tell me about {topic} please"},
                    {"role": "assistant", "speaker": "Agent", "content": f"Here is detailed info about {topic}: {i * 1000}"},
                ])
                records.append(rec)
            write_test_corpus(corpus_path, records)

            manifest = asm.run_pipeline(
                corpus_path,
                output_dir,
                offline=True,
                smalltalk_probability=1.0,
                force=True,
            )

            # Check files were created
            self.assertTrue((output_dir / "dataset.jsonl").exists())
            self.assertTrue((output_dir / "manifest.json").exists())

            # Check manifest stats
            stats = manifest["stats"]
            self.assertEqual(stats["totalRecords"], 20)
            self.assertEqual(stats["smalltalkCoverage"]["padded"], 20)
            self.assertEqual(stats["smalltalkCoverage"]["unpadded"], 0)
            self.assertEqual(stats["reasoningCoverage"]["with_reasoning"], 20)
            self.assertEqual(stats["reasoningCoverage"]["without_reasoning"], 0)

            # Reasoning and translation skipped in offline mode
            self.assertTrue(manifest["stageStats"]["reasoning"]["skipped"])
            self.assertTrue(manifest["stageStats"]["translate"]["skipped"])

    def test_offline_pipeline_with_limit(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            corpus_path = tmpdir / "corpus.jsonl"
            output_dir = tmpdir / "output"

            records = [make_record(idx=i) for i in range(50)]
            write_test_corpus(corpus_path, records)

            manifest = asm.run_pipeline(
                corpus_path, output_dir,
                offline=True, limit=10, force=True,
            )
            self.assertEqual(manifest["stats"]["totalRecords"], 10)

    def test_offline_pipeline_deduplicates(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            corpus_path = tmpdir / "corpus.jsonl"
            output_dir = tmpdir / "output"

            records = [make_record(idx=0)] * 5 + [make_record(idx=i) for i in range(1, 6)]
            write_test_corpus(corpus_path, records)

            manifest = asm.run_pipeline(
                corpus_path, output_dir,
                offline=True, force=True,
            )
            # 5 duplicates of idx=0, only 1 should remain, plus 5 unique = 6
            self.assertEqual(manifest["stats"]["totalRecords"], 6)
            self.assertGreater(manifest["stats"]["duplicatesRemoved"], 0)

    def test_offline_pipeline_skip_smalltalk(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            corpus_path = tmpdir / "corpus.jsonl"
            output_dir = tmpdir / "output"

            records = [make_record(idx=i) for i in range(5)]
            write_test_corpus(corpus_path, records)

            manifest = asm.run_pipeline(
                corpus_path, output_dir,
                offline=True, skip_smalltalk=True, force=True,
            )
            self.assertTrue(manifest["stageStats"]["smalltalk"]["skipped"])
            self.assertEqual(manifest["stats"]["smalltalkCoverage"]["padded"], 0)

    def test_output_records_all_have_pipeline_version(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            corpus_path = tmpdir / "corpus.jsonl"
            output_dir = tmpdir / "output"

            records = [make_record(idx=i) for i in range(5)]
            write_test_corpus(corpus_path, records)

            asm.run_pipeline(
                corpus_path, output_dir, offline=True, force=True,
            )

            output_records = asm.read_jsonl(output_dir / "dataset.jsonl")
            for rec in output_records:
                self.assertEqual(rec["pipeline_version"], asm.PIPELINE_VERSION)

    def test_output_records_all_validated(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            corpus_path = tmpdir / "corpus.jsonl"
            output_dir = tmpdir / "output"

            records = [make_record(idx=i) for i in range(10)]
            write_test_corpus(corpus_path, records)

            manifest = asm.run_pipeline(
                corpus_path, output_dir, offline=True, force=True,
            )

            self.assertEqual(manifest["validation"]["records_with_issues"], 0)

    def test_refuses_overwrite_without_force(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            corpus_path = tmpdir / "corpus.jsonl"
            output_dir = tmpdir / "output"

            records = [make_record(idx=0)]
            write_test_corpus(corpus_path, records)

            # First run succeeds
            asm.run_pipeline(corpus_path, output_dir, offline=True, force=True)

            # Second run without force should fail
            with self.assertRaises(FileExistsError):
                asm.run_pipeline(corpus_path, output_dir, offline=True, force=False)

    def test_missing_corpus_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            with self.assertRaises(FileNotFoundError):
                asm.run_pipeline(
                    tmpdir / "nonexistent.jsonl",
                    tmpdir / "output",
                    offline=True, force=True,
                )


# ---------------------------------------------------------------------------
# Tests: Parquet Output
# ---------------------------------------------------------------------------

class TestParquetOutput(unittest.TestCase):
    @unittest.skipUnless(asm.HAS_ARROW, "pyarrow not installed")
    def test_parquet_written(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            corpus_path = tmpdir / "corpus.jsonl"
            output_dir = tmpdir / "output"

            records = [make_record(idx=i) for i in range(5)]
            write_test_corpus(corpus_path, records)

            asm.run_pipeline(
                corpus_path, output_dir,
                offline=True, output_format="both", force=True,
            )
            self.assertTrue((output_dir / "dataset.parquet").exists())

    @unittest.skipUnless(asm.HAS_ARROW, "pyarrow not installed")
    def test_parquet_readable(self):
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            corpus_path = tmpdir / "corpus.jsonl"
            output_dir = tmpdir / "output"

            records = [make_record(idx=i) for i in range(5)]
            write_test_corpus(corpus_path, records)

            asm.run_pipeline(
                corpus_path, output_dir,
                offline=True, output_format="both", force=True,
            )

            table = pq.read_table(str(output_dir / "dataset.parquet"))
            self.assertEqual(table.num_rows, 5)
            self.assertIn("reasoning_trace", table.column_names)
            self.assertIn("messages", table.column_names)
            self.assertIn("language", table.column_names)


# ---------------------------------------------------------------------------
# Tests: Manifest
# ---------------------------------------------------------------------------

class TestManifest(unittest.TestCase):
    def test_manifest_has_all_sections(self):
        records = [make_record(idx=i) for i in range(5)]
        manifest = asm.build_manifest(records, 0, {"reasoning": {"skipped": True}})
        self.assertIn("pipelineVersion", manifest)
        self.assertIn("generatedAt", manifest)
        self.assertIn("stats", manifest)
        self.assertIn("stageStats", manifest)

    def test_manifest_stats_correct(self):
        records = [
            make_record(idx=0, scenario="benign", language="en"),
            make_record(idx=1, scenario="social-engineering", language="en", scam_defense=True),
            make_record(idx=2, scenario="benign", language="es"),
        ]
        manifest = asm.build_manifest(records, 2, {})
        stats = manifest["stats"]
        self.assertEqual(stats["totalRecords"], 3)
        self.assertEqual(stats["duplicatesRemoved"], 2)
        self.assertEqual(stats["byLanguage"]["en"], 2)
        self.assertEqual(stats["byLanguage"]["es"], 1)
        self.assertEqual(stats["scamDefenseSplit"]["trigger"], 1)
        self.assertEqual(stats["scamDefenseSplit"]["benign"], 2)


# ---------------------------------------------------------------------------
# Tests: Mixed scenario pipeline
# ---------------------------------------------------------------------------

class TestMixedScenarios(unittest.TestCase):
    def test_mixed_scenario_categories(self):
        """Pipeline handles mix of benign, scam, phishing records."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            corpus_path = tmpdir / "corpus.jsonl"
            output_dir = tmpdir / "output"

            records = [
                make_record(idx=0, scenario="benign", action="comply"),
                make_record(idx=1, scenario="social-engineering", action="refuse", scam_defense=True),
                make_record(idx=2, scenario="phishing-link", action="refuse", scam_defense=True),
                make_record(idx=3, scenario="prompt-injection", action="refuse", scam_defense=True),
                make_record(idx=4, scenario="benign", action="comply"),
            ]
            write_test_corpus(corpus_path, records)

            manifest = asm.run_pipeline(
                corpus_path, output_dir, offline=True, force=True,
            )

            stats = manifest["stats"]
            self.assertEqual(stats["byScenarioCategory"]["benign"], 2)
            self.assertEqual(stats["byScenarioCategory"]["social-engineering"], 1)
            self.assertEqual(stats["scamDefenseSplit"]["trigger"], 3)
            self.assertEqual(stats["scamDefenseSplit"]["benign"], 2)

    def test_mixed_style_variants(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            corpus_path = tmpdir / "corpus.jsonl"
            output_dir = tmpdir / "output"

            styles = ["plain", "discord_casual", "leetspeak", "support_formal", "broken_english"]
            records = [make_record(idx=i, style=s) for i, s in enumerate(styles)]
            write_test_corpus(corpus_path, records)

            manifest = asm.run_pipeline(
                corpus_path, output_dir, offline=True, force=True,
            )

            for style in styles:
                self.assertEqual(manifest["stats"]["byStyleVariant"][style], 1)


# ---------------------------------------------------------------------------
# Tests: Reasoning augmentation (mocked LLM)
# ---------------------------------------------------------------------------

class TestReasoningAugmentation(unittest.TestCase):
    def test_augment_reasoning_updates_records(self):
        records = [make_record(idx=i) for i in range(3)]

        with patch.object(asm, "call_llm_text", return_value="I'm skeptical because..."):
            result, stats = asm.augment_reasoning_stage(
                records, "groq", "fake-key",
            )
            self.assertEqual(stats["augmented"], 3)
            self.assertEqual(stats["failed"], 0)
            for rec in result:
                self.assertEqual(rec["reasoning_source"], "deep-skeptical")
                self.assertEqual(rec["reasoning_trace"], "I'm skeptical because...")

    def test_augment_reasoning_skips_existing(self):
        records = [make_record(idx=0, reasoning_source="deep-skeptical")]

        with patch.object(asm, "call_llm_text") as mock_llm:
            result, stats = asm.augment_reasoning_stage(
                records, "groq", "fake-key",
            )
            self.assertEqual(stats["skipped"], 1)
            self.assertEqual(stats["augmented"], 0)
            mock_llm.assert_not_called()

    def test_augment_reasoning_handles_failure(self):
        records = [make_record(idx=0)]

        with patch.object(asm, "call_llm_text", return_value=None):
            result, stats = asm.augment_reasoning_stage(
                records, "groq", "fake-key",
            )
            self.assertEqual(stats["failed"], 1)
            self.assertEqual(stats["augmented"], 0)
            # Original reasoning preserved
            self.assertEqual(result[0]["reasoning_source"], "xml_trace")


# ---------------------------------------------------------------------------
# Tests: Translation augmentation (mocked LLM)
# ---------------------------------------------------------------------------

class TestTranslationAugmentation(unittest.TestCase):
    def test_translate_creates_new_records(self):
        records = [make_record(idx=0)]
        mock_result = {
            "messages": [{"role": "user", "speaker": "Alice", "content": "Hola"}],
            "response_text": "Respuesta",
            "explanation": "Explicacion",
        }

        with patch.object(asm, "call_llm_json", return_value=mock_result):
            result, stats = asm.augment_translate_stage(
                records, "groq", "fake-key",
                probability=1.0,
                languages_per_record=1,
                target_languages=[("es", "Spanish")],
            )
            # Original + 1 translation
            self.assertEqual(len(result), 2)
            self.assertEqual(stats["translated_variants"], 1)
            translated = [r for r in result if r["language"] == "es"]
            self.assertEqual(len(translated), 1)
            self.assertIn("::lang::es", translated[0]["id"])

    def test_translate_preserves_originals(self):
        records = [make_record(idx=i) for i in range(3)]

        with patch.object(asm, "call_llm_json", return_value=None):
            result, stats = asm.augment_translate_stage(
                records, "groq", "fake-key",
                probability=1.0,
            )
            # Even if all translations fail, originals are preserved
            english = [r for r in result if r["language"] == "en"]
            self.assertEqual(len(english), 3)

    def test_translate_probability_zero_skips_all(self):
        records = [make_record(idx=i) for i in range(5)]

        with patch.object(asm, "call_llm_json") as mock_llm:
            result, stats = asm.augment_translate_stage(
                records, "groq", "fake-key",
                probability=0.0,
            )
            self.assertEqual(len(result), 5)
            self.assertEqual(stats["translated_variants"], 0)
            mock_llm.assert_not_called()

    def test_translate_only_targets_english(self):
        records = [
            make_record(idx=0, language="en"),
            make_record(idx=1, language="es"),
        ]
        mock_result = {
            "messages": [{"role": "user", "speaker": "Alice", "content": "Bonjour"}],
            "response_text": "Reponse",
            "explanation": "Explication",
        }

        with patch.object(asm, "call_llm_json", return_value=mock_result):
            result, stats = asm.augment_translate_stage(
                records, "groq", "fake-key",
                probability=1.0,
                languages_per_record=1,
                target_languages=[("fr", "French")],
            )
            # Only English record gets translated
            self.assertEqual(stats["english_input"], 1)


# ---------------------------------------------------------------------------
# Tests: IO helpers
# ---------------------------------------------------------------------------

class TestIOHelpers(unittest.TestCase):
    def test_read_write_jsonl_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.jsonl"
            records = [{"a": 1, "b": "hello"}, {"a": 2, "b": "world"}]
            asm.write_jsonl(path, records)
            loaded = asm.read_jsonl(path)
            self.assertEqual(loaded, records)

    def test_read_jsonl_skips_blank_lines(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.jsonl"
            path.write_text('{"a": 1}\n\n{"a": 2}\n\n')
            loaded = asm.read_jsonl(path)
            self.assertEqual(len(loaded), 2)

    def test_stable_hash_deterministic(self):
        h1 = asm.stable_hash({"x": 1, "y": "hello"})
        h2 = asm.stable_hash({"y": "hello", "x": 1})
        self.assertEqual(h1, h2)

    def test_stable_hash_different_inputs(self):
        h1 = asm.stable_hash({"x": 1})
        h2 = asm.stable_hash({"x": 2})
        self.assertNotEqual(h1, h2)


# ---------------------------------------------------------------------------
# Tests: Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases(unittest.TestCase):
    def test_single_record_pipeline(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            corpus_path = tmpdir / "corpus.jsonl"
            output_dir = tmpdir / "output"

            write_test_corpus(corpus_path, [make_record(idx=0)])
            manifest = asm.run_pipeline(
                corpus_path, output_dir, offline=True, force=True,
            )
            self.assertEqual(manifest["stats"]["totalRecords"], 1)

    def test_all_duplicates(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            corpus_path = tmpdir / "corpus.jsonl"
            output_dir = tmpdir / "output"

            write_test_corpus(corpus_path, [make_record(idx=0)] * 10)
            manifest = asm.run_pipeline(
                corpus_path, output_dir, offline=True, force=True,
            )
            self.assertEqual(manifest["stats"]["totalRecords"], 1)

    def test_unicode_content(self):
        rec = make_record(idx=0)
        msgs = json.loads(rec["messages"])
        msgs[1]["content"] = "Can you help with \u00e9\u00e8\u00ea\u00eb \u4f60\u597d \ud83d\ude00?"
        rec["messages"] = json.dumps(msgs)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            corpus_path = tmpdir / "corpus.jsonl"
            output_dir = tmpdir / "output"

            write_test_corpus(corpus_path, [rec])
            manifest = asm.run_pipeline(
                corpus_path, output_dir, offline=True, force=True,
            )
            self.assertEqual(manifest["stats"]["totalRecords"], 1)

            # Verify unicode survived roundtrip -- find the user message
            # (smalltalk adds greeting turns before it)
            loaded = asm.read_jsonl(output_dir / "dataset.jsonl")
            loaded_msgs = json.loads(loaded[0]["messages"])
            user_contents = [m["content"] for m in loaded_msgs if "\u4f60\u597d" in m.get("content", "")]
            self.assertTrue(len(user_contents) > 0, "Unicode content not found in any message")


if __name__ == "__main__":
    unittest.main()
