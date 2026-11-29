"""Deterministic CUAD evaluation metrics, verbatim grounding gate, and Pareto frontier."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from rapidfuzz import fuzz

_WS_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_PUNCT_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
    }
)


def normalize_text(text: str) -> str:
    """Normalize quotes, dashes, case, and whitespace for grounding checks."""
    cleaned = text.translate(_PUNCT_MAP).lower()
    return _WS_RE.sub(" ", cleaned).strip()


def tokenize(text: str) -> list[str]:
    """Alphanumeric word tokens for Jaccard span overlap (CUAD standard)."""
    return _TOKEN_RE.findall(normalize_text(text))


def token_jaccard(a: str, b: str) -> float:
    """Token-set Jaccard similarity between two text spans."""
    ta = set(tokenize(a))
    tb = set(tokenize(b))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def is_grounded(span: str, doc_text_norm: str, *, fuzzy_threshold: float = 88.0) -> bool:
    """Check whether a predicted excerpt genuinely appears in the contract text.

    First tries exact normalized substring match; falls back to rapidfuzz partial_ratio
    to tolerate minor PDF line-wrap / hyphenation differences while rejecting hallucinations.
    """
    norm = normalize_text(span)
    if len(norm) < 2:
        return False
    if norm in doc_text_norm:
        return True
    # Only use fuzzy fallback for non-trivial spans; short tokens must match verbatim.
    if len(norm) < 12:
        return False
    return fuzz.partial_ratio(norm, doc_text_norm) >= fuzzy_threshold


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    rec = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def match_spans(preds: list[str], golds: list[str], *, jaccard_threshold: float = 0.5) -> tuple[int, int, int]:
    """Greedy maximum-Jaccard one-to-one span matching at threshold >= 0.5."""
    if not preds and not golds:
        return 0, 0, 0
    if not preds:
        return 0, 0, len(golds)
    if not golds:
        return 0, len(preds), 0

    pairs: list[tuple[float, int, int]] = []
    for pi, p in enumerate(preds):
        for gi, g in enumerate(golds):
            score = token_jaccard(p, g)
            if score >= jaccard_threshold:
                pairs.append((score, pi, gi))
    pairs.sort(key=lambda x: x[0], reverse=True)

    used_p: set[int] = set()
    used_g: set[int] = set()
    tp = 0
    for _, pi, gi in pairs:
        if pi not in used_p and gi not in used_g:
            used_p.add(pi)
            used_g.add(gi)
            tp += 1
    fp = len(preds) - tp
    fn = len(golds) - tp
    return tp, fp, fn


@dataclass
class DocEvalInput:
    doc_id: str
    canonical_text: str
    gold: dict[str, list[str]]
    pred: dict[str, list[str]]


def score_predictions(
    docs: list[DocEvalInput],
    clause_names: list[str],
    *,
    jaccard_threshold: float = 0.5,
    include_error_slices: bool = True,
) -> dict[str, Any]:
    """Compute Presence F1, Grounded Span F1 (Jaccard >= 0.5), hallucination rate, and error slices."""
    pres_counts = {c: [0, 0, 0] for c in clause_names}  # tp, fp, fn
    span_counts = {c: [0, 0, 0] for c in clause_names}  # tp, fp, fn
    support = {c: 0 for c in clause_names}
    hallucinations_by_clause = {c: 0 for c in clause_names}
    total_preds = 0
    total_hallucinations = 0
    # Anonymized error examples per clause (no doc_id or gold text leaked)
    error_examples: dict[str, list[dict[str, Any]]] = {c: [] for c in clause_names}

    for doc in docs:
        doc_norm = normalize_text(doc.canonical_text)
        for c in clause_names:
            golds = [g.strip() for g in doc.gold.get(c, []) if g and g.strip()]
            raw_preds = [p.strip() for p in doc.pred.get(c, []) if p and p.strip()]
            if golds:
                support[c] += 1

            grounded_preds: list[str] = []
            for p in raw_preds:
                total_preds += 1
                if is_grounded(p, doc_norm):
                    grounded_preds.append(p)
                else:
                    total_hallucinations += 1
                    hallucinations_by_clause[c] += 1

            # Presence TP/FP/FN
            has_gold = len(golds) > 0
            has_pred = len(grounded_preds) > 0
            if has_gold and has_pred:
                pres_counts[c][0] += 1
            elif not has_gold and has_pred:
                pres_counts[c][1] += 1
                if include_error_slices and len(error_examples[c]) < 4:
                    error_examples[c].append({"kind": "false_positive", "pred_preview": grounded_preds[0][:140]})
            elif has_gold and not has_pred:
                pres_counts[c][2] += 1
                if include_error_slices and len(error_examples[c]) < 4:
                    kind = "hallucinated_miss" if raw_preds else "false_negative"
                    error_examples[c].append({"kind": kind, "gold_span_count": len(golds)})

            # Span matching (ungrounded predictions count as span FPs so hallucinations are penalized)
            s_tp, s_fp, s_fn = match_spans(grounded_preds, golds, jaccard_threshold=jaccard_threshold)
            s_fp += len(raw_preds) - len(grounded_preds)
            span_counts[c][0] += s_tp
            span_counts[c][1] += s_fp
            span_counts[c][2] += s_fn
            if include_error_slices and has_gold and has_pred and s_tp == 0 and len(error_examples[c]) < 4:
                error_examples[c].append({"kind": "span_mismatch", "pred_preview": grounded_preds[0][:140]})

    per_clause: dict[str, dict[str, Any]] = {}
    pres_f1s: list[float] = []
    span_f1s: list[float] = []
    micro_p_tp = micro_p_fp = micro_p_fn = 0
    micro_s_tp = micro_s_fp = micro_s_fn = 0

    for c in clause_names:
        ptp, pfp, pfn = pres_counts[c]
        stp, sfp, sfn = span_counts[c]
        micro_p_tp += ptp
        micro_p_fp += pfp
        micro_p_fn += pfn
        micro_s_tp += stp
        micro_s_fp += sfp
        micro_s_fn += sfn

        pp, pr, pf1 = _prf(ptp, pfp, pfn)
        sp, sr, sf1 = _prf(stp, sfp, sfn)
        pres_f1s.append(pf1)
        span_f1s.append(sf1)
        entry: dict[str, Any] = {
            "support": support[c],
            "presence_f1": round(pf1, 4),
            "presence_precision": round(pp, 4),
            "presence_recall": round(pr, 4),
            "span_f1": round(sf1, 4),
            "span_precision": round(sp, 4),
            "span_recall": round(sr, 4),
            "fp": pfp,
            "fn": pfn,
            "hallucinations": hallucinations_by_clause[c],
        }
        if include_error_slices and error_examples[c]:
            entry["error_samples"] = error_examples[c]
        per_clause[c] = entry

    macro_pres_f1 = sum(pres_f1s) / len(pres_f1s) if pres_f1s else 0.0
    macro_span_f1 = sum(span_f1s) / len(span_f1s) if span_f1s else 0.0
    _, _, micro_pres_f1 = _prf(micro_p_tp, micro_p_fp, micro_p_fn)
    _, _, micro_span_f1 = _prf(micro_s_tp, micro_s_fp, micro_s_fn)
    combined_f1 = 0.5 * macro_pres_f1 + 0.5 * macro_span_f1
    hallucination_rate = (total_hallucinations / total_preds) if total_preds > 0 else 0.0

    # Rank worst-performing clauses so agents know where the biggest F1 gains sit.
    worst_clauses = sorted(
        (
            {
                "clause": c,
                "combined_f1": round(0.5 * per_clause[c]["presence_f1"] + 0.5 * per_clause[c]["span_f1"], 4),
                "presence_f1": per_clause[c]["presence_f1"],
                "span_f1": per_clause[c]["span_f1"],
                "support": per_clause[c]["support"],
                "fp": per_clause[c]["fp"],
                "fn": per_clause[c]["fn"],
            }
            for c in clause_names
        ),
        key=lambda x: x["combined_f1"],
    )[:5]

    return {
        "n_docs": len(docs),
        "combined_f1": round(combined_f1, 4),
        "presence_f1": round(macro_pres_f1, 4),
        "span_f1": round(macro_span_f1, 4),
        "micro_presence_f1": round(micro_pres_f1, 4),
        "micro_span_f1": round(micro_span_f1, 4),
        "hallucination_rate": round(hallucination_rate, 4),
        "hallucination_count": total_hallucinations,
        "total_predictions": total_preds,
        "worst_clauses": worst_clauses,
        "per_clause": per_clause,
    }


def compute_pareto_frontier(candidates: list[dict[str, Any]]) -> list[str]:
    """Return candidate_ids on the non-dominated (maximize combined_f1, minimize usd_per_1k_docs) frontier.

    Zero-F1 crashed/empty candidates are excluded so failed runs never pollute the low-cost frontier.
    """
    valid = [c for c in candidates if float(c.get("combined_f1", 0.0)) > 0.0]
    frontier: list[str] = []
    for a in valid:
        a_f1 = float(a.get("combined_f1", 0.0))
        a_cost = float(a.get("usd_per_1k_docs", float("inf")))
        dominated = False
        for b in valid:
            if b["candidate_id"] == a["candidate_id"]:
                continue
            b_f1 = float(b.get("combined_f1", 0.0))
            b_cost = float(b.get("usd_per_1k_docs", float("inf")))
            if b_f1 >= a_f1 and b_cost <= a_cost and (b_f1 > a_f1 or b_cost < a_cost):
                dominated = True
                break
        if not dominated:
            frontier.append(a["candidate_id"])
    return frontier
