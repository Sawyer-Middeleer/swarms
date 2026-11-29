"""Unit tests for deterministic CUAD scorer, grounding gate, and Pareto frontier."""

from __future__ import annotations

from services.scorer import (
    DocEvalInput,
    compute_pareto_frontier,
    is_grounded,
    match_spans,
    normalize_text,
    score_predictions,
    token_jaccard,
)


def test_grounding_accepts_verbatim_and_minor_wrap_rejects_hallucination() -> None:
    doc = normalize_text(
        "This Agreement shall be governed by and construed in accordance with the laws of the State of Delaware."
    )
    assert is_grounded("laws of the State of Delaware", doc)
    assert is_grounded("governed by and construed in accordance with the laws of the State of Delaware", doc)
    assert not is_grounded("governed by the laws of the State of New York", doc)
    assert not is_grounded("NY", doc)


def test_span_matching_at_jaccard_threshold() -> None:
    assert token_jaccard("laws of the State of Delaware", "laws of the State of Delaware.") == 1.0
    tp, fp, fn = match_spans(
        ["laws of the State of Delaware", "totally unrelated span"],
        ["governed by the laws of the State of Delaware"],
        jaccard_threshold=0.5,
    )
    assert (tp, fp, fn) == (1, 1, 0)


def test_score_predictions_penalizes_hallucinations_and_tracks_worst_clauses() -> None:
    clauses = ["Governing Law", "Cap On Liability"]
    docs = [
        DocEvalInput(
            doc_id="d1",
            canonical_text="This contract is governed by California law. Liability shall not exceed $100,000.",
            gold={
                "Governing Law": ["governed by California law"],
                "Cap On Liability": ["Liability shall not exceed $100,000"],
            },
            pred={
                "Governing Law": ["governed by California law"],
                "Cap On Liability": ["Completely hallucinated liability clause not in text"],
            },
        ),
        DocEvalInput(
            doc_id="d2",
            canonical_text="No governing law or cap here.",
            gold={"Governing Law": [], "Cap On Liability": []},
            pred={"Governing Law": [], "Cap On Liability": []},
        ),
    ]
    res = score_predictions(docs, clauses)
    assert res["per_clause"]["Governing Law"]["presence_f1"] == 1.0
    assert res["per_clause"]["Governing Law"]["span_f1"] == 1.0
    assert res["per_clause"]["Cap On Liability"]["presence_f1"] == 0.0
    assert res["per_clause"]["Cap On Liability"]["hallucinations"] == 1
    assert res["hallucination_count"] == 1
    assert res["worst_clauses"][0]["clause"] == "Cap On Liability"


def test_pareto_frontier_filters_dominated_and_zero_f1_points() -> None:
    cands = [
        {"candidate_id": "crashed_zero", "combined_f1": 0.0, "usd_per_1k_docs": 0.0},
        {"candidate_id": "baseline", "combined_f1": 0.70, "usd_per_1k_docs": 20.0},
        {"candidate_id": "dominated", "combined_f1": 0.68, "usd_per_1k_docs": 25.0},
        {"candidate_id": "cheap_win", "combined_f1": 0.70, "usd_per_1k_docs": 4.0},
        {"candidate_id": "accurate_win", "combined_f1": 0.82, "usd_per_1k_docs": 12.0},
    ]
    frontier = set(compute_pareto_frontier(cands))
    assert frontier == {"cheap_win", "accurate_win"}
