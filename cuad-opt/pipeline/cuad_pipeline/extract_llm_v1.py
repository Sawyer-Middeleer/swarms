"""v1 baseline contract clause extractor (Round 1 Pareto winner: ee2480).

Single-pass `google/gemini-2.5-flash` with CUAD span-granularity rules and strict
`_TextIndex` verbatim offset grounding + retry backoff.

Now that single-pass prompt/model wins are already captured here, pushing the Pareto
frontier further requires deeper pipeline work: page/chunk retrieval to slash tokens,
clause-level model cascades, Docling L4 OCR fallback on scanned PDFs, or training
compact CPU/GPU routers via `world.run_training_job` on `/data/train`.
"""

from __future__ import annotations

import json
import os
import re
import time
from difflib import SequenceMatcher
from pathlib import Path

import pymupdf as fitz
from openai import OpenAI
from pydantic import BaseModel, Field

from .contract import ClauseSpec, RuntimeContext

MAX_CHARS = 200_000
_MAX_RETRIES = 4
_WS = re.compile(r"\s+")


class ExtractionPayload(BaseModel):
    clauses: dict[str, list[str]] = Field(default_factory=dict)


def _read_pdf_text(pdf_path: Path) -> str:
    doc = fitz.open(str(pdf_path))
    try:
        pages: list[str] = []
        for idx, page in enumerate(doc, start=1):
            text = (page.get_text("text") or "").strip()
            if text:
                pages.append(f"--- PAGE {idx} ---\n{text}")
        return "\n\n".join(pages)
    finally:
        doc.close()


def _norm(s: str) -> str:
    return _WS.sub(" ", s).strip().lower()


class _TextIndex:
    def __init__(self, text: str):
        self.text = text
        norm_chars: list[str] = []
        orig_map: list[int] = []
        prev_space = False
        for i, ch in enumerate(text):
            if ch.isspace():
                if prev_space:
                    continue
                norm_chars.append(" ")
                orig_map.append(i)
                prev_space = True
            else:
                norm_chars.append(ch.lower())
                orig_map.append(i)
                prev_space = False
        norm_full = "".join(norm_chars)
        stripped = norm_full.lstrip()
        lead = len(norm_full) - len(stripped)
        self.norm = stripped
        self.map = orig_map[lead:]

    def find_span(self, excerpt: str) -> str | None:
        norm_ex = _norm(excerpt)
        if not norm_ex:
            return None
        pos = self.norm.find(norm_ex)
        if pos < 0:
            sm = SequenceMatcher(None, self.norm, norm_ex)
            match = sm.find_longest_match(0, len(self.norm), 0, len(norm_ex))
            if match.size < 0.75 * len(norm_ex):
                return None
            pos = match.a
            length = match.size
        else:
            length = len(norm_ex)
        end_norm_idx = pos + length - 1
        if end_norm_idx >= len(self.map):
            return None
        o_start = self.map[pos]
        o_end = self.map[end_norm_idx]
        j = o_end + 1
        while j < len(self.text) and not self.text[j].isspace():
            j += 1
        span = self.text[o_start:j].strip()
        return span if span else None


def extract(
    pdf_path: Path,
    clauses: list[ClauseSpec],
    ctx: RuntimeContext,
) -> dict[str, list[str]]:
    """Extract verbatim supporting excerpts for each clause in `clauses`."""
    text = _read_pdf_text(pdf_path)
    if not text.strip():
        return {c.name: [] for c in clauses}

    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS]

    clause_guide = "\n".join(f"- {c.name}: {c.description}" for c in clauses)
    system_prompt = (
        "You are a commercial contract analyst extracting exact verbatim supporting excerpts for target legal clauses.\n"
        "Rules:\n"
        "1. Return ONLY a JSON object with top-level key \"clauses\" mapping each exact clause name to a list of verbatim excerpts copied directly from the contract.\n"
        "2. If a clause is NOT present in the contract, return an empty list [] for that clause. Do NOT guess or stretch unrelated boilerplate.\n"
        "3. Each excerpt MUST appear verbatim in the contract text. Keep excerpts SHORT: the operative sentence(s) only (1-3 sentences). Do not copy entire clauses.\n"
        "4. For \"Parties\", return only the entity names/phrases that name each party, not the full preamble sentence. For \"Agreement Date\" and \"Effective Date\", return only the date phrase. For \"Expiration Date\", return the operative sentence(s) describing expiration of the term.\n"
        "5. Include every target clause name as a key.\n"
        "6. Use the exact original punctuation and casing from the contract."
    )
    user_prompt = f"Target clauses:\n{clause_guide}\n\nContract text:\n{text}"

    model = os.environ.get("CUAD_BASELINE_MODEL") or os.environ.get("CUAD_MODEL") or "google/gemini-2.5-flash"
    client = OpenAI(base_url=ctx.openai_base_url, api_key=ctx.openai_api_key, timeout=180.0)
    resp = None
    for attempt in range(_MAX_RETRIES):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                extra_headers={"X-Cuad-Doc-Id": ctx.doc_id},
            )
            break
        except Exception:
            if attempt == _MAX_RETRIES - 1:
                raise
            time.sleep(1.5 * (2**attempt))
    if resp is None:
        return {c.name: [] for c in clauses}

    raw = (resp.choices[0].message.content or "{}").strip()
    try:
        data = json.loads(raw)
        if "clauses" not in data and isinstance(data, dict):
            data = {"clauses": data}
        parsed = ExtractionPayload.model_validate(data)
    except Exception:
        return {c.name: [] for c in clauses}

    out: dict[str, list[str]] = {}
    text_index = _TextIndex(text)
    for c in clauses:
        vals = parsed.clauses.get(c.name, [])
        if isinstance(vals, str):
            vals = [vals] if vals.strip() else []
        grounded: list[str] = []
        seen: set[str] = set()
        for v in vals:
            g = text_index.find_span(str(v))
            if g and _norm(g) not in seen:
                seen.add(_norm(g))
                grounded.append(g)
        out[c.name] = grounded
    return out
