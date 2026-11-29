"""v0 baseline contract clause extractor (BM25 + lightweight regex).

Replace or extend this baseline using any combination of:
- TypeSafe Jev discriminative scoring (`ctx.jev_query`)
- Trained GPU or CPU models on `/vol/data/train_texts.jsonl` (`world.run_training_job` / `ctx.infer_artifact`)
- Modal L4 Docling OCR (`ctx.parse_pdf_docling`)
- Local CPU NLP, regex, retrieval, and multi-model ensembles
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf as fitz
from rank_bm25 import BM25Okapi

from .contract import ClauseSpec, RuntimeContext

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n\s*\n")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_DATE_RE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b"
    r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b"
)
_GOV_LAW_RE = re.compile(
    r"[^.\n]*(?:governed by|construed in accordance with|laws of the State of)[^.\n]*\.?",
    re.IGNORECASE,
)

_CLAUSE_KEYWORDS: dict[str, list[str]] = {
    "Parties": ["between", "entered into", "corporation", "llc", "inc", "company"],
    "Agreement Date": ["dated as of", "made as of", "entered into as of", "agreement date"],
    "Effective Date": ["effective date", "effective as of", "commence on"],
    "Expiration Date": ["expire", "expiration", "initial term", "end on", "terminate on"],
    "Renewal Term": ["renew", "renewal", "automatically renew", "successive", "additional term"],
    "Notice Period To Terminate Renewal": ["days prior written notice", "notice of non-renewal", "written notice prior to expiration"],
    "Governing Law": ["governed by", "laws of the state", "construed in accordance with", "jurisdiction"],
    "Termination For Convenience": ["terminate without cause", "for convenience", "without reason", "at any time upon", "days written notice"],
    "Cap On Liability": ["aggregate liability", "shall not exceed", "maximum liability", "limit of liability", "total liability"],
    "Uncapped Liability": ["nothing in this", "shall not limit", "excluded from", "indemnification", "gross negligence", "willful misconduct"],
    "Change Of Control": ["change of control", "change in control", "merger", "acquisition", "consolidation"],
    "Anti-Assignment": ["assign", "assignment", "prior written consent", "transfer this agreement"],
    "Non-Compete": ["compete", "non-compete", "competing", "competitive business"],
    "Exclusivity": ["exclusive", "exclusivity", "sole and exclusive", "exclusively"],
    "Audit Rights": ["audit", "inspect", "books and records", "accounting records"],
}


def _read_pdf_text(pdf_path: Path) -> str:
    doc = fitz.open(str(pdf_path))
    try:
        return "\n\n".join((p.get_text("text") or "").strip() for p in doc if (p.get_text("text") or "").strip())
    finally:
        doc.close()


def _tok(s: str) -> list[str]:
    return _TOKEN_RE.findall(s.lower())


def extract(
    pdf_path: Path,
    clauses: list[ClauseSpec],
    ctx: RuntimeContext,
) -> dict[str, list[str]]:
    text = _read_pdf_text(pdf_path)
    if not text.strip():
        return {c.name: [] for c in clauses}

    sentences = [s.strip() for s in _SENT_SPLIT.split(text) if 15 <= len(s.strip()) <= 800]
    tokenized = [_tok(s) for s in sentences]
    bm25 = BM25Okapi(tokenized) if sentences else None

    out: dict[str, list[str]] = {}
    preamble = text[:3000]
    preamble_dates = _DATE_RE.findall(preamble)

    for c in clauses:
        if c.name == "Agreement Date" and preamble_dates:
            out[c.name] = [preamble_dates[0]]
            continue
        if c.name == "Effective Date" and preamble_dates:
            out[c.name] = [preamble_dates[0]]
            continue
        if c.name == "Governing Law":
            m = _GOV_LAW_RE.search(text)
            out[c.name] = [m.group(0).strip()] if m else []
            continue
        if not bm25:
            out[c.name] = []
            continue
        kws = _CLAUSE_KEYWORDS.get(c.name, _tok(c.name))
        scores = bm25.get_scores(_tok(" ".join(kws)))
        best_idx = int(max(range(len(scores)), key=lambda i: scores[i])) if len(scores) else -1
        if best_idx >= 0 and scores[best_idx] >= 6.5:
            out[c.name] = [sentences[best_idx]]
        else:
            out[c.name] = []
    return out
