# CUAD Commercial Contract Extraction Optimizer

Your goal is to iteratively build, test, and optimize `/workspace/pipeline` (`cuad_pipeline/extract.py`) to push the **`(combined_f1, usd_per_1k_docs)` Pareto frontier** on real CUAD commercial contract PDFs (15 core commercial clauses) as far up (higher F1) and left (lower \$/1,000 docs) as possible.

## Contract You Must Preserve

`cuad_pipeline/extract.py` must expose:
```python
def extract(pdf_path: Path, clauses: list[ClauseSpec], ctx: RuntimeContext) -> dict[str, list[str]]:
```
- Return a dict mapping each exact `ClauseSpec.name` to a list of **verbatim supporting excerpts** from the contract (empty list `[]` if the clause is absent).
- **Grounding rule:** Every predicted excerpt is verified against the contract text; hallucinated/paraphrased text is rejected and penalized as a false positive.

## How Scoring Works
- `presence_f1`: Macro binary F1 across the 15 clauses.
- `span_f1`: Macro span overlap F1 at token Jaccard >= 0.5 (verbatim grounded spans only).
- `combined_f1 = 0.5 * presence_f1 + 0.5 * span_f1`.
- `usd_per_1k_docs`: Exact metered OpenRouter token spend + Modal L4 GPU seconds scaled to 1,000 contracts.
- Hidden `test` (60 PDFs) is evaluated after the run on the `dev` Pareto frontier—never overfit brittle doc-specific quirks.

## Broad Toolkit Available to You
1. **Local CPU stack** (zero metered eval cost): `pymupdf` (`fitz`), `pdfplumber`, `pypdf`, `rank-bm25`, `scikit-learn`, `lightgbm`, `numpy`, `scipy`, `pydantic`, `pydantic-ai`, `openai`, `httpx`, `rapidfuzz`, `joblib`.
   - A 15-PDF sample from `train` with gold labels is at `/workspace/data/sample_train/` (`manifest.json` + `pdfs/`) for fast local debugging.
2. **Metered OpenRouter Proxy** (`ctx.openai_base_url`, `ctx.openai_api_key`):
   - Call any OpenRouter model (e.g. `thinkingmachines/inkling-2-mini`, `google/gemini-2.5-flash-lite`, `google/gemini-2.5-flash`, `openai/gpt-4.1-mini`, `anthropic/claude-sonnet-4`, etc.) via `openai.OpenAI` or `pydantic-ai`.
   - Pass `extra_headers={"X-Cuad-Doc-Id": ctx.doc_id}` so per-doc cost is attributed cleanly.
3. **Metered Modal L4 Docling GPU Parser** (`ctx.parse_pdf_docling(pdf_path, pages=[...])`):
   - Use selectively (e.g., on scanned PDFs where PyMuPDF text is sparse, or specific table pages) since GPU-seconds count toward `usd_per_1k_docs`.
4. **Train Your Own Models on Full `train` (~400 PDFs) via `world.run_training_job`**:
   - Submit a `train_script` (and optional `predict_script` defining `predict(artifact_dir, payload)`) running on Modal L4 GPU (`use_gpu=True`: `torch`, `transformers`, `sentence-transformers`, `peft`, `scikit-learn`, `lightgbm`) or CPU (`use_gpu=False`).
   - Inside `train_script`, env vars `CUAD_DATA_DIR`, `CUAD_TRAIN_MANIFEST`, and `CUAD_ARTIFACT_DIR` point to the full ~400-PDF train set and your writable artifact directory.
   - Load saved CPU artifacts from `ctx.artifacts_dir / "<artifact_name>"` inside `extract()`, or invoke GPU inference via `ctx.infer_artifact("<artifact_name>", payload)`.

## Workflow
1. Call `world.get_status` and `world.get_leaderboard(split="dev")` to see the current baseline, Pareto frontier, worst clauses, and remaining World budget.
2. Check `#general` and `#experiments` on the message board so you don't duplicate a peer's hypothesis.
3. Prototype locally against `/workspace/data/sample_train/`, then test your `git diff` via `world.evaluate_candidate(patch=..., split="smoke", parent_id=..., note=...)` (fast 8-doc check).
4. Once `smoke` looks strong, evaluate on `split="dev"` (40 docs) to place on the official Pareto leaderboard, and post your hypothesis, delta `(combined_f1, $/1k docs)`, and findings to the message board.
5. Watch `budget.remaining_usd` in every World response—if you run high-cost models carelessly, you will exhaust the shared $5 World budget early.
