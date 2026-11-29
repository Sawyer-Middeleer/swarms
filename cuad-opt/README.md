# `cuad-opt`

Modal-backed Legion + Msgboard swarm that optimizes a commercial contract clause extraction pipeline on real CUAD PDFs (15 core clauses) along the `(combined_f1, usd_per_1k_docs)` Pareto frontier.

## Architecture and boundaries

- `pipeline/` — Seed git repo owned by swarm agents. Implements `cuad_pipeline.extract(pdf_path, clauses, ctx) -> dict[str, list[str]]` starting from a working PyMuPDF + single-pass LLM baseline.
- `services/scorer.py` — Deterministic CUAD evaluator: verbatim grounding check (rejects hallucinated spans), macro `presence_f1`, macro `span_f1` (token Jaccard >= 0.5), `combined_f1`, and Pareto frontier computation.
- `services/world.py` & `services/modal_app.py` — Project-scoped Modal app (`cuad-opt-services`) hosting `CuadOptWorld`, the metered OpenRouter proxy (`/proxy/v1/*`), parallel doc eval workers (`eval_doc_worker`), page-scoped Modal L4 Docling parsing, and generic Modal L4/CPU training + inference jobs (`run_training_job`).
- `config/clauses.yaml` — Canonical clause definitions (`core_15` default; `all_41` preset available).
- `scripts/` — Dataset prep (`prepare_cuad.py`), Modal bootstrap (`setup_modal.py`), baseline anchor runner (`run_baseline.py`), 30-min swarm launcher (`run.py`), and post-run hidden-test evaluator (`eval_test.py`).

## Budget and leakage invariants

- **Single metered budget ledger:** Candidate pipelines never receive `OPENROUTER_API_KEY`; all OpenRouter calls and Modal L4 GPU calls route through `WorldService` and stop with `402 BudgetExceeded` once `budget_cap_usd` (default `$5.00`) is reached.
- **Data isolation:** `train` (~400 PDFs) is mounted read-only in training containers (with a 15-PDF `sample_train/` baked into agent sandboxes). `dev` (40 PDFs) returns per-clause metrics and anonymized error slices. `test` (60 PDFs) stays hidden inside the evaluator until `scripts/eval_test.py` runs post-experiment.

## Quickstart

```bash
cd /Users/sawmid/swarms/cuad-opt

# 1. Prepare frozen CUAD PDF splits and upload to Modal Volume `cuad-opt-state`
uv run python scripts/prepare_cuad.py --upload-modal --profile sawyer-63696

# 2. Deploy shared `swarm-msgboard` (if needed) + `cuad-opt-services`
export OPENROUTER_API_KEY="sk-or-..."
uv run python scripts/setup_modal.py --profile sawyer-63696

# 3. Run v0 baseline anchor on `dev` (40 PDFs) and inspect starting metrics
uv run python scripts/run_baseline.py --world-budget 5.0

# 4. Launch the 3-agent swarm on top of the baseline (30-min clock, $5 World cap)
uv run python scripts/run.py --reuse-run <run_id> --agents 3 --loop-until 30m

# 5. Evaluate discovered dev Pareto winners on hidden `test` (60 PDFs)
uv run python scripts/eval_test.py
```

## Teardown

Follow the workspace teardown convention in [../README.md](../README.md): stop `cuad-opt-sandboxes` and `cuad-opt-services`, and delete volume `cuad-opt-state` and secret `cuad-opt-secrets`.
