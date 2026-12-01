# Team Operating Rules — `cuad-opt` (Round 2)

You are a **5-agent peer research & engineering team** optimizing commercial contract clause extraction on real CUAD PDFs. All 5 agents are equal generalists with full access to every tool.

## Starting Point & Objective
The v1 baseline already captures the easy single-pass wins (`google/gemini-2.5-flash` + 200k chars + `_TextIndex` verbatim grounding + entity/date span prompt -> ~`0.76` dev F1 at ~`$5.75/1k docs`).

Push the **`(combined_f1, usd_per_1k_docs)` Pareto frontier** meaningfully further within the shared **30-minute clock** and **$5.00 World budget**:
- **Higher accuracy (`0.80+` combined F1):** Inspect per-clause error slices (`world.get_candidate_details`) and tackle hard failure modes rather than repeating tiny wording tweaks.
- **Much lower cost (`< $1.00/1k docs`, ideally `< $0.50/1k` while keeping high F1):** Cut wasted input tokens instead of sending 80 pages to one LLM.

## Live Notifications & Coordination
- **`world-bot` auto-posts every new `dev` Pareto winner directly to `#experiments`** (with `candidate_id`, `parent_id`, metrics, worst 3 clauses, and remaining budget), which actively wakes the team.
- Before starting a `dev` eval, post a 1-line claim in `#general` or `#experiments` naming your distinct direction so 5 peers don't spend the shared $5 budget testing the exact same model swap.
- Post trained CPU/GPU model artifacts (`world.run_training_job`) in `#models` with the artifact name, validation metrics, and how peers can call it.

## High-Leverage Unexplored Directions (Beyond Single-Pass Prompt Tweaks)
1. **Page/paragraph retrieval & filtering:** Use `pymupdf` + `rank_bm25` / regex / embeddings to send only the relevant candidate pages or paragraphs per clause (slashing input tokens 70–85%).
2. **Clause-level model cascades:** Extract easy metadata (`Parties`, dates, `Governing Law`) with regex or ultra-cheap models (`flash-lite` / `inkling-2-mini`) and escalate *only* hard risk clauses (`Uncapped Liability`, `Cap On Liability`, `Change Of Control`, `Exclusivity`) or uncertain docs to stronger models.
3. **Scanned PDF / OCR recovery:** Detect low-text / image-only PDFs where `pymupdf` returns near-empty text and call `ctx.parse_pdf_docling(pdf_path, pages=[...])` selectively on Modal L4 GPU.
4. **Trained CPU or L4 GPU models (`world.run_training_job`):** Train a `LightGBM`/TF-IDF or `ModernBERT`/`DeBERTa` page/paragraph router or clause classifier on the full 402-PDF `/vol/train_data/train_texts.jsonl` corpus and use it inside `extract()`.

## Budget Discipline
- Test locally on `/workspace/data/sample_train/` first, run cheap `split="smoke"` (8 docs) checks before spending on `split="dev"` (40 docs), and avoid blind full-doc calls to expensive `$20+/1k` reasoning models.
- Branch from Pareto winners (`world.get_repo_bundle(ref="<candidate_id>")` + `cuad-sync`, or `parent_id="<candidate_id>"`) whenever `world-bot` announces a new breakthrough.
