# Dataset Staging

This workspace-level staging area separates retained raw sources from normalized and synthesized outputs.

- `source/huggingface/`: raw retained Hugging Face dataset snapshots.
- `source/local-retained/`: symlinks to existing retained local sources already present elsewhere in the workspace.
- `intermediate/normalized/`: dataset analysis, normalization plans, sample audits, and request preparation.
- `intermediate/synthesis/`: synthesis batch manifests, direct-smoke checks, and full-run preflight artifacts.
- `intermediate/artifacts/`: canonical seeds, base scripts, reasoning packs, and augmented scripts.
- `intermediate/runs/live-sweep/`: the single authoritative live synthesis run root.
- `intermediate/maintenance/`: cleanup, migration, and maintenance reports.
- `intermediate/validation/`: ingestion, sample-synthesis, monitoring, and readiness reports.
- `final/train-mixes/`: finalized training-set variants and exported format bundles.
- `final/releases/`: immutable promoted release state and rollback history.
- `archive/legacy-process/`: on-demand archive location for outputs migrated from the old ad hoc `process/` layout.
- `manifests/source_catalog.json`: the source-of-truth catalog for retained sources and requested HF datasets.
- `manifests/source_registry.json`: the current inventory/status registry after linking and downloading.
- `.env.example`: externalized secrets and webhook configuration.
- `requirements.txt`: pinned runtime Python dependencies for the dataset pipeline.
- `requirements-dev.txt`: pinned audit and lint tooling used by the production-readiness gate.
- `tests/`: regression coverage for the pipeline scripts and local visualizer.

Version-control guidance for this directory:

- track the repo scaffolding: `README.md`, `scripts/`, `tests/`, `manifests/`, `requirements*.txt`, and `.env.example`
- keep raw retained sources local-only: `source/huggingface/`, `source/local-retained/`, and any future retained source mirrors
- keep generated pipeline state local-only: `intermediate/` and `final/train-mixes/`
- keep lightweight promotion metadata in git when useful: `final/releases/`

Bootstrap or refresh the staging area with:

```bash
/Users/shawwalters/babylon-workspace/babylon/packages/training/python/.venv-codex/bin/python \
  /Users/shawwalters/babylon-workspace/datasets/scripts/bootstrap_sources.py
```

Install the pinned runtime dependencies with:

```bash
/Users/shawwalters/babylon-workspace/datasets/.venv313/bin/python -m pip install -r \
  /Users/shawwalters/babylon-workspace/datasets/requirements.txt
```

Run the operational gates with:

```bash
/Users/shawwalters/babylon-workspace/datasets/.venv313/bin/python \
  /Users/shawwalters/babylon-workspace/datasets/scripts/validate_processed_datasets.py --write-report

/Users/shawwalters/babylon-workspace/datasets/.venv313/bin/python \
  /Users/shawwalters/babylon-workspace/datasets/scripts/monitor_pipeline_health.py

/Users/shawwalters/babylon-workspace/datasets/.venv313/bin/python \
  /Users/shawwalters/babylon-workspace/datasets/scripts/manage_dataset_release.py status

/Users/shawwalters/babylon-workspace/datasets/.venv313/bin/python \
  /Users/shawwalters/babylon-workspace/datasets/scripts/production_readiness_check.py --write-report
```

Run a live direct synthesis sweep with the default Groq provider:

```bash
/Users/shawwalters/babylon-workspace/datasets/.venv313/bin/python \
  /Users/shawwalters/babylon-workspace/datasets/scripts/run_all_datasets_live_sweep.py \
  --transport direct \
  --provider groq
```

Run the same direct sweep against Cerebras with Qwen 235B:

```bash
/Users/shawwalters/babylon-workspace/datasets/.venv313/bin/python \
  /Users/shawwalters/babylon-workspace/datasets/scripts/run_all_datasets_live_sweep.py \
  --transport direct \
  --provider cerebras \
  --model qwen-3-235b-a22b-instruct-2507
```

Run Cerebras first and automatically fall back to Groq if a direct request fails:

```bash
/Users/shawwalters/babylon-workspace/datasets/.venv313/bin/python \
  /Users/shawwalters/babylon-workspace/datasets/scripts/run_all_datasets_live_sweep.py \
  --transport direct \
  --provider cerebras \
  --model qwen-3-235b-a22b-instruct-2507 \
  --fallback-provider groq
```

Launch the local dataset visualizer:

```bash
/Users/shawwalters/babylon-workspace/datasets/.venv313/bin/python \
  /Users/shawwalters/babylon-workspace/datasets/scripts/dataset_visualizer.py \
  --host 127.0.0.1 \
  --port 7862
```

The visualizer reads the canonical layout only:

- retained source inventory from `manifests/source_registry.json`
- normalization coverage from `intermediate/normalized/analysis.json`
- live synthesis status from `intermediate/runs/live-sweep/*/state.json`
- active artifact membership from `final/releases/release-state.json`
- source, synthesized, and final-format row previews from the current on-disk files

Promote the latest immutable artifact set for deployment:

```bash
/Users/shawwalters/babylon-workspace/datasets/.venv313/bin/python \
  /Users/shawwalters/babylon-workspace/datasets/scripts/manage_dataset_release.py promote
```

Rollback to the previously promoted immutable artifact set:

```bash
/Users/shawwalters/babylon-workspace/datasets/.venv313/bin/python \
  /Users/shawwalters/babylon-workspace/datasets/scripts/manage_dataset_release.py rollback
```
