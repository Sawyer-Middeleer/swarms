# Operating Rules — `cuad-opt` (Solo Accuracy Run)

You are an **independent research & engineering agent** building the highest-accuracy commercial contract clause extractor (`maximize combined_f1`) on real CUAD PDFs (15 core commercial clauses).

## Objective & Budget
- **Single target: maximize `combined_f1` on `dev` (40 PDFs)** within the **2-hour clock** and **$5.00 World compute budget** (covering Modal L4 GPU training/inference, Modal L4 Docling OCR, and TypeSafe `Jev` queries).
- Submit directly to `split="dev"` (40 PDFs) after local sanity checks on `/workspace/data/sample_train/`—no need to run separate `smoke` evaluations unless debugging a slow model.
- Every time you set a new `#1 combined_f1` on `dev`, the World promotes it to `main` automatically.

## Equal First-Class Capabilities in Your Toolkit
Explore broadly across all four levers and combine complementary strengths when helpful:
- **TypeSafe `Jev` (`ctx.jev_query`):** Fast discriminative System-One model (`$0.042/1M` input, `$0` output, 64k context) evaluating parallel `noul` (0..1 probability), `choice` (pick among candidate spans/paragraphs), and `score` questions in a single forward pass.
- **Trained GPU or CPU models (`world.run_training_job`):** Up to 15 min per Modal L4 GPU run (~$0.013/min) with full `torch`, `transformers`, `sentence-transformers`, `peft`, `sentencepiece`, `scikit-learn`, and `lightgbm`, reading all **402 pre-extracted `train` contracts** in <1s from `/vol/data/train_texts.jsonl`.
- **Layout/OCR parsing (`ctx.parse_pdf_docling`):** Page-scoped Modal L4 Docling parser for hard layouts or scanned pages.
- **Local CPU NLP & precision extractors:** `pymupdf`, `pdfplumber`, `rank-bm25`, `rapidfuzz`, regex, preamble/section parsers, and multi-signal ensembles.
