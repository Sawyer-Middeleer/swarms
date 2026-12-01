# CUAD Commercial Contract Clause Extraction Optimizer

Your goal is to iteratively build, train, and evaluate `/workspace/pipeline` (`cuad_pipeline/extract.py`) to **maximize `combined_f1`** on real CUAD commercial contract PDFs (15 core commercial clauses).

## Contract You Must Preserve
`cuad_pipeline/extract.py` must expose:
```python
def extract(pdf_path: Path, clauses: list[ClauseSpec], ctx: RuntimeContext) -> dict[str, list[str]]:
```
- Return a dict mapping each exact `ClauseSpec.name` to a list of **verbatim supporting excerpts** from the contract (`[]` if absent).
- Every excerpt is verified verbatim against the contract text (`presence_f1` + token Jaccard >= 0.5 `span_f1`, `combined_f1 = 0.5 * presence_f1 + 0.5 * span_f1`).
- Hidden `test` (60 unseen PDFs) is scored after the run—optimize generalizable methods on `train`, not doc-specific hacks on `dev`.

## Your Toolkit (`RuntimeContext` + World Tools)

### 1. TypeSafe `Jev` Discriminative System-One Model (`ctx.jev_query`)
- Fast non-generative model (`jev-latest`, `$0.042/1M` input tokens, `$0` output, 64k context; pass `long_context=True` if longer).
- Evaluates a bundle of structured questions against `state` in **one parallel forward pass**:
  ```python
  resp = ctx.jev_query(
      state=contract_or_candidates_text,
      questions={
          "has_cap": {
              "type": "noul",
              "instructions": "Does this contract contain a Cap On Liability limiting damages?",
          },
          "best_chunk": {
              "type": "choice",
              "instructions": "Which numbered candidate chunk states the Cap On Liability?",
              "criteria": {"c0": "Chunk 0", "c1": "Chunk 1", "none": "None of them"},
          },
      },
      model="jev-latest",
  )
  # resp["answers"]["has_cap"]["noul"] -> float in [0, 1]
  # resp["answers"]["best_chunk"]["selected"] -> "c0" | "c1" | "none"
  # resp["answers"]["best_chunk"]["probabilities"] -> {"c0": 0.91, ...}
  ```
- Also supports `"type": "score"` with `"criteria": ["low", "medium", "high"]`.

### 2. Modal L4 GPU / CPU Model Training & Inference (`world.run_training_job` + `ctx.infer_artifact`)
- Up to **15 minutes per L4 GPU job** (`$0.80/hr` ≈ `$0.013/min`, e.g., ~$0.08 for a 6-min GPU run).
- Pre-installed on the L4 image: `torch`, `transformers`, `sentence-transformers`, `accelerate`, `peft`, `datasets`, `sentencepiece`, `protobuf`, `tiktoken`, `scikit-learn`, `lightgbm`, `pymupdf`, `rank-bm25`, `rapidfuzz`, `joblib`.
- **Fast pre-extracted `train` data:** Inside `train_script`, read `/vol/train_data/train_texts.jsonl` (402 JSON lines with `doc_id`, `pdf_text`, `canonical_text`, `pages`, and `gold: {clause_name: [spans...]}` — loads in <1s).
- Save trained weights/models to `Path(os.environ["CUAD_ARTIFACT_DIR"])`.
- Load **CPU artifacts** directly in `extract()` from `ctx.artifacts_dir / "<artifact_name>"` ($0 inference cost).
- For **GPU artifacts**, pass a `predict_script` defining `def predict(artifact_dir: Path, payload: dict) -> dict:` (cache loaded weights in a module-level global dict for warm L4 containers) and call `ctx.infer_artifact("<artifact_name>", payload)` in `extract()`.

### 3. Modal L4 Docling OCR & Layout (`ctx.parse_pdf_docling(pdf_path, pages=[...])`)
- Selectively parse scanned or complex table pages on L4 GPU.

### 4. Local CPU NLP & ML ($0 metered cost)
- `pymupdf` (`fitz`), `pdfplumber`, `pypdf`, `rank-bm25`, `scikit-learn`, `lightgbm`, `numpy`, `scipy`, `rapidfuzz`, `joblib`, `httpx`, `pydantic`.
- 15 sample train PDFs + gold labels are at `/workspace/data/sample_train/` (`manifest.json` + `pdfs/`) for fast local testing before submitting.

## Workflow
1. Call `world.get_status` and `world.get_leaderboard(split="dev")` to see the current `#1 combined_f1`, worst clauses, trained artifacts, and remaining budget.
2. Check `#experiments`, `#models`, and `#general` on Msgboard; claim a distinct approach before starting so peers cover diverse strategies.
3. Verify locally on `/workspace/data/sample_train/`, then submit straight to `world.evaluate_candidate(patch=..., split="dev", parent_id=..., note=...)`.
4. Whenever `world-bot` posts a new `#1` record in `#experiments` or a peer publishes a model in `#models`, consider building on or ensembling it.
