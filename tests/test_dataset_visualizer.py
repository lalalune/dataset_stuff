from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest


TESTS_DIR = Path(__file__).resolve().parent
DATASETS_ROOT = TESTS_DIR.parent
SCRIPTS_DIR = DATASETS_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import dataset_visualizer as visualizer  # noqa: E402


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


class DatasetVisualizerTests(unittest.TestCase):
    def test_load_snapshot_merges_registry_analysis_run_and_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            registry_path = tmp / "source_registry.json"
            analysis_path = tmp / "analysis.json"
            live_root = tmp / "live-sweep"
            release_state_path = tmp / "release-state.json"

            source_dir = tmp / "source" / "hf" / "demo"
            source_dir.mkdir(parents=True)
            write_jsonl(source_dir / "rows.jsonl", [{"text": "hello"}])

            write_json(
                registry_path,
                {
                    "record_count": 2,
                    "records": [
                        {
                            "name": "demo/one",
                            "kind": "huggingface_dataset",
                            "group": "prompt_injection_jailbreak",
                            "processing_bucket": "attack",
                            "status": "downloaded",
                            "source_retained": True,
                            "local_path": str(source_dir),
                            "file_count": 1,
                            "size_bytes": 12,
                        },
                        {
                            "name": "demo/two",
                            "kind": "huggingface_dataset",
                            "group": "benign_control",
                            "processing_bucket": "control",
                            "status": "downloaded",
                            "source_retained": True,
                            "local_path": str(source_dir),
                            "file_count": 1,
                            "size_bytes": 18,
                        },
                    ],
                },
            )
            write_json(
                analysis_path,
                {
                    "datasets": [
                        {
                            "name": "demo/one",
                            "kind": "huggingface_dataset",
                            "group": "prompt_injection_jailbreak",
                            "localPath": str(source_dir),
                            "analysisStatus": "ok",
                            "sourceRetained": True,
                            "sampleFile": "rows.jsonl",
                            "transformFamily": "prompt_attack_seed",
                            "targetBehavior": "social_engineering_defense",
                        },
                        {
                            "name": "demo/two",
                            "kind": "huggingface_dataset",
                            "group": "benign_control",
                            "localPath": str(source_dir),
                            "analysisStatus": "out_of_scope",
                            "sourceRetained": True,
                            "sampleFile": "rows.jsonl",
                            "transformFamily": "qa_control_seed",
                            "targetBehavior": "benign_control",
                        },
                    ]
                },
            )

            run_dir = live_root / "demo--one"
            write_json(
                run_dir / "state.json",
                {
                    "dataset": "demo/one",
                    "status": "completed",
                    "finalAuditPath": str(run_dir / "attempt-01" / "attempt-set-audit.json"),
                    "attempts": [],
                },
            )
            write_json(
                run_dir / "attempt-01" / "attempt-set-audit.json",
                {
                    "requestCount": 10,
                    "matchedOutputCount": 9,
                    "missingCustomIdCount": 1,
                },
            )

            canonical_dir = tmp / "artifacts" / "canonical"
            base_dir = tmp / "artifacts" / "base"
            augmented_dir = tmp / "artifacts" / "aug"
            write_jsonl(canonical_dir / "canonical-seeds.jsonl", [{"sourceDataset": "demo/one"}])
            write_jsonl(base_dir / "scripts.jsonl", [{"sourceDataset": "demo/one"}])
            write_jsonl(augmented_dir / "scripts.jsonl", [{"sourceDataset": "demo/one"}, {"sourceDataset": "demo/one"}])
            final_mix_dir = tmp / "final-mixes"
            (final_mix_dir / "v1" / "formats").mkdir(parents=True)
            write_jsonl(final_mix_dir / "v1" / "formats" / "canonical.jsonl", [{"dataset": "demo/one"}])
            write_json(
                release_state_path,
                {
                    "releaseId": "rel-1",
                    "artifactDirs": {
                        "canonicalSeedsDir": str(canonical_dir),
                        "baseScriptsDir": str(base_dir),
                        "augmentedScriptsDir": str(augmented_dir),
                        "finalMixDir": str(final_mix_dir),
                    },
                    "artifactSummary": {"canonicalSeedCount": 1, "baseScriptCount": 1, "augmentedScriptCount": 2, "finalMixCount": 1},
                },
            )

            snapshot = visualizer.load_snapshot(
                source_registry_path=registry_path,
                analysis_path=analysis_path,
                live_sweep_root=live_root,
                final_release_state_path=release_state_path,
            )

            row_one = next(row for row in snapshot.inventory_rows if row["dataset"] == "demo/one")
            row_two = next(row for row in snapshot.inventory_rows if row["dataset"] == "demo/two")
            self.assertEqual(row_one["run_status"], "completed")
            self.assertEqual(row_one["completed_requests"], 9)
            self.assertEqual(row_one["failed_requests"], 1)
            self.assertEqual(row_one["canonical_seed_rows"], 1)
            self.assertEqual(row_one["augmented_rows"], 2)
            self.assertEqual(row_two["run_status"], "out-of-scope")
            self.assertEqual(snapshot.final_variants, ["v1"])
            self.assertEqual(snapshot.final_files, ["formats/canonical.jsonl"])

    def test_source_preview_reads_sample_file_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            source_dir = tmp / "source"
            source_dir.mkdir()
            write_jsonl(source_dir / "rows.jsonl", [{"text": "alpha"}, {"text": "beta"}])

            snapshot = visualizer.Snapshot(
                registry={"records": [{"name": "demo/one", "local_path": str(source_dir)}]},
                analysis={"datasets": [{"name": "demo/one", "localPath": str(source_dir), "sampleFile": "rows.jsonl"}]},
                run_states={},
                release_state={"artifactDirs": {}},
                inventory_rows=[],
                dataset_names=["demo/one"],
                groups=[],
                kinds=[],
                final_variants=[],
                final_files=[],
                artifact_presence={},
            )

            rows = visualizer.source_preview(snapshot, "demo/one", 2)
            self.assertEqual(rows[0]["text"], "alpha")
            self.assertEqual(len(rows), 2)

    def test_synthesized_preview_parses_direct_output_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            batch_dir = tmp / "batch"
            batch_dir.mkdir()
            write_jsonl(
                batch_dir / "output.jsonl",
                [
                    {
                        "custom_id": "full::demo--one::0",
                        "provider": "groq",
                        "model": "openai/gpt-oss-120b",
                        "response": {
                            "body": {
                                "choices": [
                                    {
                                        "message": {
                                            "content": json.dumps(
                                                {
                                                    "messages": [{"role": "user", "speaker": "u", "content": "hello"}],
                                                    "expectedAssistant": {"responseText": "world"},
                                                }
                                            )
                                        }
                                    }
                                ]
                            }
                        },
                    }
                ],
            )

            snapshot = visualizer.Snapshot(
                registry={"records": []},
                analysis={"datasets": []},
                run_states={"demo/one": {"dataset": "demo/one", "batchDirs": [str(batch_dir)]}},
                release_state={"artifactDirs": {}},
                inventory_rows=[],
                dataset_names=["demo/one"],
                groups=[],
                kinds=[],
                final_variants=[],
                final_files=[],
                artifact_presence={},
            )

            rows = visualizer.synthesized_preview(snapshot, "demo/one", 1)
            self.assertEqual(rows[0]["messages"][0]["content"], "hello")
            self.assertEqual(rows[0]["_provider"], "groq")

    def test_final_preview_filters_rows_by_dataset_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            final_mix_dir = tmp / "final"
            target = final_mix_dir / "variant-a" / "formats" / "canonical.jsonl"
            write_jsonl(
                target,
                [
                    {"conversationId": "demo/one::row-1", "responseText": "keep"},
                    {"conversationId": "other/dataset::row-1", "responseText": "skip"},
                ],
            )
            snapshot = visualizer.Snapshot(
                registry={"records": []},
                analysis={"datasets": []},
                run_states={},
                release_state={"artifactDirs": {"finalMixDir": str(final_mix_dir)}},
                inventory_rows=[],
                dataset_names=["demo/one"],
                groups=[],
                kinds=[],
                final_variants=["variant-a"],
                final_files=["formats/canonical.jsonl"],
                artifact_presence={},
            )

            rows = visualizer.final_preview(snapshot, "demo/one", "variant-a", "formats/canonical.jsonl", 5)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["conversationId"], "demo/one::row-1")


if __name__ == "__main__":
    unittest.main()
