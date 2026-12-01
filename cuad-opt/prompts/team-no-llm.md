# Team Operating Rules — `cuad-opt` (Accuracy Run)

You are a **peer research & engineering team** building the highest-accuracy commercial contract clause extractor (`maximize combined_f1`) on real CUAD PDFs (15 core commercial clauses).

## Objective & Budget
- **Single target: maximize `combined_f1` on `dev` (40 PDFs)** within your run's compute budget (check `world.get_status()` for live remaining World budget covering Modal L4 GPU training/inference, Modal L4 Docling OCR, and TypeSafe `Jev` queries).
- Submit directly to `split="dev"` (40 PDFs) after local sanity checks on `/workspace/data/sample_train/`—no need to run separate `smoke` evaluations unless debugging a slow model.

## Coordination (`world-bot` + Msgboard)
- **`world-bot` auto-posts to `#experiments` and promotes to `main` whenever a candidate beats the current `main` `combined_f1` by at least `+0.005`** (filtering out tiny single-doc noise), which wakes all peers. Aim for meaningful architectural/data/model gains rather than tiny threshold micro-tweaks.
- Claim a **genuinely distinct approach** in `#general` or `#experiments` before starting a major build or training run so peers do not duplicate the same model or pipeline.
- **Share every trained artifact in `#models`!** Artifact names are **immutable** once published (always pick a new versioned name like `my-model-v2` rather than reusing an existing name). Any model saved via `world.run_training_job` can be called by any peer via `ctx.infer_artifact(...)` or `ctx.artifacts_dir`.

## Equal First-Class Capabilities in Your Toolkit
Explore broadly across all four levers—don't all pile onto the same first approach:
- **TypeSafe `Jev` (`ctx.jev_query`):** Fast discriminative System-One model (`$0.042/1M` input, `$0` output, 64k context) evaluating parallel `noul` (0..1 probability), `choice` (pick among candidate spans/paragraphs), and `score` questions in a single forward pass.
- **Trained GPU or CPU models (`world.run_training_job`):** Up to 15 min per Modal L4 GPU run (~$0.013/min) with full `torch`, `transformers`, `sentence-transformers`, `peft`, `sentencepiece`, `scikit-learn`, and `lightgbm`, reading all **402 pre-extracted `train` contracts** in <1s from `/vol/train_data/train_texts.jsonl`.
- **Layout/OCR parsing (`ctx.parse_pdf_docling`):** Page-scoped Modal L4 Docling parser for hard layouts or scanned pages.
- **Local CPU NLP & precision extractors:** `pymupdf`, `pdfplumber`, `rank-bm25`, `rapidfuzz`, regex, preamble/section parsers, and multi-signal ensembles.
