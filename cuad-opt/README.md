# `cuad-opt`

Modal-backed Legion + Msgboard swarm and matched-compute scaling harness that optimizes a commercial contract clause extraction pipeline on real CUAD PDFs (15 core clauses) for pure `combined_f1` accuracy (`no_llm_accuracy` / `accuracy`) or along the `(combined_f1, usd_per_1k_docs)` Pareto frontier (`pareto`).

## Architecture and boundaries

- `pipeline/` — Seed git repo owned by swarm agents. Implements `cuad_pipeline.extract(pdf_path, clauses, ctx) -> dict[str, list[str]]` starting from a zero-LLM PyMuPDF + BM25 + regex v0 baseline (`extract.py`).
- `services/` — Project-scoped Modal app (`cuad-opt-services`) split cleanly across ownership boundaries:
  - `pricing.py` — Shared cost rates (`L4_USD_PER_SECOND`, TypeSafe `Jev`, OpenRouter) and spend helpers.
  - `scorer.py` — Deterministic CUAD evaluator: verbatim grounding check (rejects hallucinated spans), macro `presence_f1`, macro `span_f1` (token Jaccard >= 0.5), `combined_f1`, and Pareto frontier computation.
  - `world.py` — `CuadOptWorld` state, atomic `main` promotion, split locks (`_budget_lock`, `_db_lock`, `_git_lock`), SQLite ledger/candidates, and incremental bare-repo sync.
  - `http_app.py` — ASGI app (`build_world_asgi`) with `AsyncRWLock`, `asyncio.to_thread` offloading, allowlisted `POST /proxy/v1/{chat/completions,completions,embeddings}`, and admin endpoints.
  - `modal_app.py` — Thin Modal app (`cuad-opt-services`) hosting `WorldService`, `eval_doc_worker`, `DoclingParser` (cached `@app.cls`), `run_training_gpu`, `run_training_cpu`, and `ArtifactInfer` (cached `@app.cls`), with `max_containers=2` caps on GPU/training functions.
- `scaling/` — Pure-stdlib offline matched-compute scaling harness (`schemas.py`, `launch.py`, `manifest.py`, `test_eval.py`, `timeline.py`, `diagnostics.py`, `ord_ladder.py`, `report.py`, and optional `[analysis]` matplotlib `figures.py`).
- `config/clauses.yaml` — Canonical clause definitions (`core_15` default; `all_41` preset available).
- `task/` — Agent sandbox definitions: `task/agent-no-llm/` (used by both `spec-acc-n1.yaml` and `spec-no-llm.yaml`) and `task/agent/` (`spec.yaml` Pareto mode).
- `scripts/` — Shared helpers (`_common.py`), dataset prep (`prepare_cuad.py`, `prepare_train_texts.py`), Modal bootstrap (`setup_modal.py`), baseline runner (`run_baseline.py`), swarm launcher (`run.py`), post-run hidden-test evaluator (`eval_test.py`), run archiver (`archive_run.py`), scaling analyzer (`analyze_scaling.py`), and live CLI/web dashboard (`watch.py`).

## Budget and volume isolation invariants

- **Single metered budget ledger:** Candidate pipelines never receive `OPENROUTER_API_KEY` or `TYPESAFE_API_KEY`; all OpenRouter, TypeSafe `Jev`, and Modal L4 GPU calls route through `WorldService` and stop with `402 BudgetExceeded` once `budget_cap_usd` is reached.
- **Split Modal Volumes (untrusted code isolation):**
  - `cuad-opt-world-private` (RW on `WorldService` **only**, mounted at `/vol/private`): `world/` state (`world.db`, `pipeline.git`, `events.jsonl`) and `private_data/` (`{dev,smoke,test,train}_manifest.json`, `txts/`). Neither `eval_doc_worker` nor `run_training_*` ever mounts gold `dev`/`test` labels or `world.db`.
  - `cuad-opt-pdfs` (RO on `eval_doc_worker` and `DoclingParser`, mounted at `/vol/pdfs`): frozen CUAD PDFs (`<doc_id>.pdf`).
  - `cuad-opt-train-data` (RO on `run_training_gpu` and `run_training_cpu`, mounted at `/vol/train_data`): `train_manifest.json`, `train_texts.jsonl` (402 pre-extracted `train` contracts), and `pdfs/train_*.pdf` (`CUAD_DATA_DIR`, `CUAD_TRAIN_MANIFEST`, `CUAD_TRAIN_TEXTS`). Agents also receive a 15-PDF `sample_train/` baked into sandboxes.
  - `cuad-opt-artifacts` (RO on `eval_doc_worker` and `ArtifactInfer`; RW on `run_training_*` and `WorldService`; mounted at `/vol/artifacts`): trained model artifacts.
  - `cuad-opt-hf-cache` (RW on `DoclingParser`, `run_training_gpu`, and `ArtifactInfer`; mounted at `/vol/hf_cache`): HuggingFace/Docling/Torch model cache.
- **`dev` vs. hidden `test`:** `dev` (40 PDFs) returns per-clause metrics and anonymized error slices. `test` (60 PDFs) stays hidden inside `WorldService` until `scripts/eval_test.py` runs post-experiment.

## Quickstart

> **Model & optional provider note:** `spec*.yaml` defaults to `thinkingmachines/inkling-2-mini` on OpenRouter; swap `model:` and `pricing:` to use any OpenRouter model. `TYPESAFE_API_KEY` (TypeSafe `Jev`) is optional — omit it to run with OpenRouter + Modal L4 GPU/CPU tooling only.

```bash
cd cuad-opt

# 1. Deploy shared `swarm-msgboard` (if needed) + create the 5 split volumes & deploy `cuad-opt-services`
export OPENROUTER_API_KEY="sk-or-..."    # optional: TYPESAFE_API_KEY="..." if using ctx.jev_query()
uv run python scripts/setup_modal.py

# 2. Prepare frozen CUAD splits + `data/train_texts.jsonl` and upload to split volumes
uv run python scripts/prepare_cuad.py --upload-modal

# 3. Launch a fresh matched-compute run (auto-provisions `world-bot` and evaluates `baseline-v0`)
uv run python scripts/run.py --agents 4 --seed 1 --agent-budget 2.0 --manifest scaling_manifest.json

# Or seed a baseline manually first, then reuse it:
# uv run python scripts/run_baseline.py
# uv run python scripts/run.py --reuse-run <run_id> --agents 4 --loop-until 12h

# 4. Evaluate promoted dev checkpoints on hidden `test` (60 PDFs), archive, and analyze sweep
uv run python scripts/eval_test.py --run-id <run_id>
uv run python scripts/archive_run.py <run_id>
uv run --extra analysis python scripts/analyze_scaling.py --manifest scaling_manifest.json --out-dir reports/scaling --figures
```

## Full Sweep Deployment & Runbook

Run these steps before starting a matched-compute `N in {1, 4, 16}` sweep (add `--profile <modal-profile>` if using a non-default Modal profile):

```bash
# 1. Redeploy shared `swarm-msgboard` (dirty-flagged snapshots & resource downsize)
cd infra
uv run python setup_msgboard.py

# 2. Ensure the 5 split Modal volumes exist, refresh `cuad-opt-secrets`, and redeploy `cuad-opt-services`
cd ../cuad-opt
export OPENROUTER_API_KEY="sk-or-..."    # plus TYPESAFE_API_KEY="..." if using ctx.jev_query()
uv run python scripts/setup_modal.py

# 3. Prepare splits + `data/train_texts.jsonl` and upload to split volumes:
#    - `cuad-opt-world-private:/private_data` (manifests + txts/)
#    - `cuad-opt-pdfs:/.` (all PDFs)
#    - `cuad-opt-train-data:/.` (train_manifest.json, train_texts.jsonl, train PDFs only)
uv run python scripts/prepare_cuad.py --upload-modal

# 4. (Optional cleanup if migrating from an older single-volume deployment)
uv run modal volume delete cuad-opt-state --yes

# 5. Dry-run launch checks (verify spec, task_dir, and limits locally without touching Modal)
uv run python scripts/run.py --agents 1 --seed 1 --dry-run
uv run python scripts/run.py --agents 4 --seed 1 --dry-run

# 6. Execute matched-compute N in {1, 4, 16} sweep + hidden-test eval + archive + scaling report
uv run python scripts/run.py --agents <N> --seed <S> --agent-budget 2.0 --manifest scaling_manifest.json
uv run python scripts/eval_test.py --run-id <run_id>
uv run python scripts/archive_run.py <run_id>
uv run --extra analysis python scripts/analyze_scaling.py --manifest scaling_manifest.json --out-dir reports/scaling --figures
```

## Teardown

Follow the workspace teardown convention in [../README.md](../README.md): stop `cuad-opt-sandboxes` and `cuad-opt-services`, and delete the 5 split volumes (`cuad-opt-world-private`, `cuad-opt-pdfs`, `cuad-opt-train-data`, `cuad-opt-artifacts`, `cuad-opt-hf-cache`) and secret `cuad-opt-secrets`.
