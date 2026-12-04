"""Slice 3 tests: Legion Health/prices parity, sub-turn proration, test-* exclusion, incumbent F1."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from scaling.schemas import (
    MissingRunArtifactError,
    RunMeta,
    TestTrajectory,
    TestTrajectoryPoint,
    save_run_meta,
    save_test_trajectory,
)
from scaling.timeline import (
    TimelineIntegrityError,
    build_run_timeline,
    cumulative_agent_spend_at,
    parse_legion_turn_segments,
    sum_opt_world_spend_usd,
)


def _sample_legion_run(
    *,
    cost_usd: float,
    tokens: dict[str, dict[str, int]],
    started_at: str = "2026-12-01T12:00:00+00:00",
    ended_at: str = "2026-12-01T12:20:00+00:00",
    pricing: list[float] | None = None,
) -> dict[str, Any]:
    prow = pricing or [0.10, 0.40, 0.015]
    return {
        "run": "cuad-n2-s1-20261201-120000",
        "swarm": "cuad-n2-s1",
        "started_at": started_at,
        "ended_at": ended_at,
        "stop_reason": "budget",
        "spec": {
            "model": "thinkingmachines/inkling-2-mini",
            "pricing": prow,
            "types": {
                "agent": {
                    "model": "thinkingmachines/inkling-2-mini",
                    "resolved_model": {
                        "model_id": "thinkingmachines/inkling-2-mini",
                        "pricing": prow,
                    },
                }
            },
        },
        "totals": {
            "agents": 2,
            "cost_usd": cost_usd,
            "tokens": tokens,
        },
        "budget": {"budget_usd": 2.0, "cost_usd": cost_usd, "stop": "hard"},
        "agents": [
            {"name": "a1", "type": "agent"},
            {"name": "a2", "type": "agent"},
        ],
        "removed_agents": [],
    }


def test_direct_parity_with_legion_health_and_prices(tmp_path: Path) -> None:
    """Feed the exact same events into Legion's Health+prices and scaling.timeline -> exact match."""
    from legion.controller.health import Health
    from legion.controller.prices import cost_usd as legion_cost_usd
    from legion.controller.prices import pinned_price
    from legion.controller.store import Store
    from legion.models import Event, TokenUsage

    model_id = "openrouter/thinkingmachines/inkling-2-mini"
    bare_id = "thinkingmachines/inkling-2-mini"
    pricing_row = [0.10, 0.40, 0.015]
    price_table = {bare_id: pinned_price(pricing_row)}

    raw_events = [
        # a1 turn 1: message usage followed by non-empty turn_ended (turn total MUST win, no double-count!)
        {"ts": "2026-12-01T12:00:00+00:00", "agent": "a1", "type": "turn_started", "data": {}},
        {
            "ts": "2026-12-01T12:02:00+00:00",
            "agent": "a1",
            "type": "message",
            "data": {
                "message": {
                    "role": "assistant",
                    "model": model_id,
                    "usage": {"input": 999, "output": 999, "cacheRead": 999, "cacheWrite": 999},
                }
            },
        },
        {
            "ts": "2026-12-01T12:05:00+00:00",
            "agent": "a1",
            "type": "turn_ended",
            "data": {
                "data": {
                    "tokens": {
                        model_id: {
                            "input": 100_000,
                            "output": 20_000,
                            "cache_read": 500_000,
                            "cache_write": 50_000,
                            "reasoning": 5_000,
                        }
                    }
                }
            },
        },
        # a2 turn 1: empty turn_ended falls back to camelCase message.usage!
        {"ts": "2026-12-01T12:01:00+00:00", "agent": "a2", "type": "turn_started", "data": {}},
        {
            "ts": "2026-12-01T12:03:00+00:00",
            "agent": "a2",
            "type": "message",
            "data": {
                "message": {
                    "role": "assistant",
                    "model": model_id,
                    "usage": {"input": 40_000, "output": 10_000, "cacheRead": 200_000, "cacheWrite": 10_000},
                }
            },
        },
        {"ts": "2026-12-01T12:06:00+00:00", "agent": "a2", "type": "turn_ended", "data": {"data": {"tokens": {}}}},
        # a1 turn 2: orphaned message flushed by next turn_started, then turn_interrupted!
        {"ts": "2026-12-01T12:07:00+00:00", "agent": "a1", "type": "turn_started", "data": {}},
        {
            "ts": "2026-12-01T12:08:00+00:00",
            "agent": "a1",
            "type": "message",
            "data": {
                "message": {
                    "role": "assistant",
                    "model": model_id,
                    "usage": {"input": 25_000, "output": 5_000, "cacheRead": 100_000},
                }
            },
        },
        {"ts": "2026-12-01T12:09:00+00:00", "agent": "a1", "type": "turn_started", "data": {}},
        {
            "ts": "2026-12-01T12:12:00+00:00",
            "agent": "a1",
            "type": "turn_interrupted",
            "data": {
                "data": {
                    "tokens": {
                        model_id: {"input": 10_000, "output": 2_000, "cache_read": 30_000, "cache_write": 0}
                    }
                }
            },
        },
    ]

    # Run through real Legion Health + prices.
    store = Store(tmp_path / "legion_store")
    try:
        health = Health(store, token="tok", run="parity-run")
        now = datetime(2026, 12, 1, 12, 12, tzinfo=UTC).timestamp()
        for raw in raw_events:
            row = {"name": raw["agent"], "swarm": "cuad-n2-s1", "type": "agent"}
            ev = Event(
                ts=datetime.fromisoformat(raw["ts"]),
                agent=raw["agent"],
                type=raw["type"],
                data=raw["data"],
            )
            health.on_events(row, [ev], now)
        # Sum Legion Health's recorded rollups across agents.
        legion_totals = TokenUsage()
        for r in health._rollups.values():
            for u_dict in r["tokens"].values():
                legion_totals = legion_totals + TokenUsage(**u_dict)
        expected_usd = legion_cost_usd({model_id: legion_totals}, price_table)
    finally:
        store.close()

    # Run through scaling.timeline.
    ev_path = tmp_path / "legion_events.jsonl"
    ev_path.write_text("\n".join(json.dumps(e) for e in raw_events) + "\n", encoding="utf-8")
    legion_run = _sample_legion_run(
        cost_usd=expected_usd,
        tokens={model_id: legion_totals.model_dump()},
        pricing=pricing_row,
    )
    segments, integrity = parse_legion_turn_segments(ev_path, legion_run)

    assert integrity.checksum_ok is True
    assert integrity.parsed_tokens.input == legion_totals.input == 175_000
    assert integrity.parsed_tokens.output == legion_totals.output == 37_000
    assert integrity.parsed_tokens.cache_read == legion_totals.cache_read == 830_000
    assert integrity.parsed_tokens.cache_write == legion_totals.cache_write == 60_000
    assert integrity.parsed_tokens.reasoning == legion_totals.reasoning == 5_000
    # reasoning MUST NOT be double-counted into total_tokens!
    assert integrity.parsed_tokens.total_tokens == 175_000 + 37_000 + 830_000 + 60_000
    # cache_write billed at input rate ($0.10/1M), NOT cache_read ($0.015/1M):
    assert integrity.parsed_agent_usd == pytest.approx(expected_usd, abs=1e-6)
    assert len(segments) == 4


def test_eof_flush_and_subturn_proration_prevent_zero_collapse(tmp_path: Path) -> None:
    model_id = "thinkingmachines/inkling-2-mini"
    raw_events = [
        {"ts": "2026-12-01T12:00:00+00:00", "agent": "a1", "type": "turn_started", "data": {}},
        {
            "ts": "2026-12-01T12:10:00+00:00",
            "agent": "a1",
            "type": "turn_ended",
            "data": {"data": {"tokens": {model_id: {"input": 100_000, "output": 0, "cache_read": 0, "cache_write": 0}}}},
        },
        # Second turn killed at EOF before turn_ended!
        {"ts": "2026-12-01T12:10:00+00:00", "agent": "a1", "type": "turn_started", "data": {}},
        {
            "ts": "2026-12-01T12:12:00+00:00",
            "agent": "a1",
            "type": "message",
            "data": {"message": {"role": "assistant", "model": model_id, "usage": {"input": 20_000, "output": 0}}},
        },
    ]
    ev_path = tmp_path / "legion_events.jsonl"
    ev_path.write_text("\n".join(json.dumps(e) for e in raw_events) + "\n", encoding="utf-8")
    # Reported totals only saw turn 1 ($0.01); EOF flush adds $0.002 (within $0.02 tol).
    legion_run = _sample_legion_run(cost_usd=0.01, tokens={model_id: {"input": 100_000}})
    segments, integrity = parse_legion_turn_segments(ev_path, legion_run)
    assert integrity.checksum_ok is True
    assert integrity.parsed_tokens.input == 120_000
    assert any(s.source == "eof_flush" for s in segments)

    # Check mid-turn proration at t=3m and t=7m of the 10-minute turn (100k tokens).
    t_3m = datetime(2026, 12, 1, 12, 3, tzinfo=UTC).timestamp()
    t_7m = datetime(2026, 12, 1, 12, 7, tzinfo=UTC).timestamp()
    t_10m = datetime(2026, 12, 1, 12, 10, tzinfo=UTC).timestamp()
    c3, _ = cumulative_agent_spend_at(segments, t_3m, prorate_subturn=True)
    c7, _ = cumulative_agent_spend_at(segments, t_7m, prorate_subturn=True)
    c10, _ = cumulative_agent_spend_at(segments, t_10m, prorate_subturn=True)
    assert c3.total_tokens == 30_000
    assert c7.total_tokens == 70_000
    assert c10.total_tokens == 100_000


def test_build_run_timeline_excludes_test_spend_includes_failed_gpu_and_avoids_test_peeking(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_1"
    run_dir.mkdir()
    model_id = "thinkingmachines/inkling-2-mini"

    save_run_meta(
        run_dir / "run_meta.json",
        RunMeta(
            run_id="run_1",
            agents=2,
            seed=1,
            mode="no_llm_accuracy",
            min_delta_f1=0.005,
            budget_usd=2.0,
            world_budget_usd=15.0,
            trial_hours=16.0,
            agent_max_turns=50,
            loop_until="12h",
            run_timeout_s=45000,
            spec_path="spec-no-llm.yaml",
            task_dir="task/agent-no-llm",
            stop_reason="budget",
            budget_stop="hard",
            legion_run_dir="run_1-20261201-120000",
            started_at="2026-12-01T12:00:00+00:00",
            ended_at="2026-12-01T12:10:00+00:00",
            elapsed_seconds=600.0,
            exit_code=0,
            world_spent_at_exit_usd=0.35,
            world_budget_exhausted=False,
        ),
    )

    legion_events = [
        {"ts": "2026-12-01T12:00:00+00:00", "agent": "a1", "type": "turn_started", "data": {}},
        {
            "ts": "2026-12-01T12:10:00+00:00",
            "agent": "a1",
            "type": "turn_ended",
            "data": {"data": {"tokens": {model_id: {"input": 1_000_000, "output": 250_000}}}},
        },
    ]
    # Cost = 1.0 * 0.10 + 0.25 * 0.40 = $0.20
    (run_dir / "legion_events.jsonl").write_text("\n".join(json.dumps(e) for e in legion_events) + "\n", encoding="utf-8")
    (run_dir / "legion_run.json").write_text(
        json.dumps(
            _sample_legion_run(
                cost_usd=0.20,
                tokens={model_id: {"input": 1_000_000, "output": 250_000}},
                started_at="2026-12-01T12:00:00+00:00",
                ended_at="2026-12-01T12:10:00+00:00",
            )
        ),
        encoding="utf-8",
    )

    # World events: c1 promoted (test=0.70), then c2 promoted (dev up, test OVERFITS down to 0.67!).
    world_events = [
        {"ts": "2026-12-01T12:00:05+00:00", "kind": "evaluate", "candidate_id": "baseline-v0", "agent": "baseline", "split": "dev", "combined_f1": 0.52, "promoted": False},
        {"ts": "2026-12-01T12:04:00+00:00", "kind": "evaluate", "candidate_id": "c1", "agent": "a1", "split": "dev", "combined_f1": 0.72, "promoted": True},
        {"ts": "2026-12-01T12:08:00+00:00", "kind": "evaluate", "candidate_id": "c2", "agent": "a1", "split": "dev", "combined_f1": 0.75, "promoted": True},
        {"ts": "2026-12-01T12:15:00+00:00", "kind": "evaluate", "candidate_id": "test-c2", "agent": "test-eval", "split": "test", "combined_f1": 0.67, "promoted": False},
    ]
    (run_dir / "events.jsonl").write_text("\n".join(json.dumps(e) for e in world_events) + "\n", encoding="utf-8")

    # Spend ledger has: failed GPU train ($0.10, no train_artifact event!), c1 Jev ($0.15), c2 Jev ($0.10),
    # AND post-run test-c2 Jev ($0.90) which MUST BE EXCLUDED!
    export_doc = {
        "run_id": "run_1",
        "candidates": [
            {"candidate_id": "baseline-v0", "split": "dev"},
            {"candidate_id": "c1", "split": "dev"},
            {"candidate_id": "c2", "split": "dev"},
            {"candidate_id": "test-c2", "split": "test"},
        ],
        "spend_ledger": [
            {"ts": "2026-12-01T12:02:00+00:00", "eval_id": "train:failed-job", "kind": "gpu_train", "cost_usd": 0.10},
            {"ts": "2026-12-01T12:03:50+00:00", "eval_id": "c1", "kind": "jev", "cost_usd": 0.15},
            {"ts": "2026-12-01T12:07:50+00:00", "eval_id": "c2", "kind": "jev", "cost_usd": 0.10},
            {"ts": "2026-12-01T12:15:00+00:00", "eval_id": "test-c2", "kind": "jev", "cost_usd": 0.90},
        ],
    }
    (run_dir / "export.json").write_text(json.dumps(export_doc), encoding="utf-8")

    def _pt(order: int, cid: str, dev_f1: float, test_f1: float, *, base: bool = False, promo: bool = False) -> TestTrajectoryPoint:
        return TestTrajectoryPoint(
            order=order,
            dev_candidate_id=cid,
            test_candidate_id=f"test-{cid}",
            dev_ts="2026-12-01T12:00:00+00:00",
            agent="a1",
            parent_id="main",
            commit_sha=f"sha-{cid}",
            note="",
            is_baseline=base,
            is_promoted=promo,
            is_dev_best=cid == "c2",
            dev_combined_f1=dev_f1,
            dev_presence_f1=dev_f1,
            dev_span_f1=dev_f1,
            test_combined_f1=test_f1,
            test_presence_f1=test_f1,
            test_span_f1=test_f1,
            test_micro_presence_f1=test_f1,
            test_micro_span_f1=test_f1,
            test_hallucination_rate=0.0,
            test_eval_cost_usd=0.0,
            test_usd_per_1k_docs=0.0,
            test_p50_s=0.1,
            test_p95_s=0.2,
            n_docs=60,
            error_count=0,
            cached=False,
        )

    save_test_trajectory(
        run_dir / "test_trajectory.json",
        TestTrajectory(
            run_id="run_1",
            mode="no_llm_accuracy",
            min_delta_f1=0.005,
            evaluated_at="2026-12-01T12:20:00+00:00",
            test_eval_spend_usd=0.90,
            points=(
                _pt(0, "baseline-v0", 0.52, 0.457, base=True),
                _pt(1, "c1", 0.72, 0.70, promo=True),
                _pt(2, "c2", 0.75, 0.67, promo=True),
            ),
        ),
    )

    tl = build_run_timeline(run_dir)
    assert tl.integrity.checksum_ok is True
    assert len(tl.events) == 3  # baseline, c1, c2 (test-c2 excluded!)
    assert tl.events[1].world_usd == pytest.approx(0.25, abs=1e-6)  # includes $0.10 failed GPU + $0.15 c1
    assert tl.events[2].world_usd == pytest.approx(0.35, abs=1e-6)  # excludes $0.90 test-c2!
    assert tl.final_world_usd == pytest.approx(0.35, abs=1e-6)
    # Unbiased incumbent main test F1 MUST drop from 0.70 -> 0.67 (NO cummax peeking!).
    assert tl.events[1].current_main_test_f1 == pytest.approx(0.70)
    assert tl.events[2].current_main_test_f1 == pytest.approx(0.67)
    assert tl.events[2].best_seen_test_f1 == pytest.approx(0.70)

    # Tampered legion_run.json cost must trigger TimelineIntegrityError.
    bad_lr = json.loads((run_dir / "legion_run.json").read_text(encoding="utf-8"))
    bad_lr["totals"]["cost_usd"] = 9.99
    (run_dir / "legion_run.json").write_text(json.dumps(bad_lr), encoding="utf-8")
    with pytest.raises(TimelineIntegrityError):
        build_run_timeline(run_dir, strict_checksum=True)

    # Hard cutover: missing legion_events.jsonl fails immediately.
    (run_dir / "legion_events.jsonl").unlink()
    with pytest.raises(MissingRunArtifactError, match="legion_events.jsonl"):
        build_run_timeline(run_dir)


def _write_minimal_run_fixture(
    run_dir: Path,
    *,
    world_events: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    test_points: tuple[TestTrajectoryPoint, ...],
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    model_id = "thinkingmachines/inkling-2-mini"
    save_run_meta(
        run_dir / "run_meta.json",
        RunMeta(
            run_id=run_dir.name,
            agents=1,
            seed=1,
            mode="no_llm_accuracy",
            min_delta_f1=0.005,
            budget_usd=2.0,
            world_budget_usd=15.0,
            trial_hours=16.0,
            agent_max_turns=50,
            loop_until="12h",
            run_timeout_s=45000,
            spec_path="spec-acc-n1.yaml",
            task_dir="task/agent-no-llm",
            stop_reason="budget",
            budget_stop="hard",
            legion_run_dir=f"{run_dir.name}-20261201-120000",
            started_at="2026-12-01T12:00:00+00:00",
            ended_at="2026-12-01T12:10:00+00:00",
            elapsed_seconds=600.0,
            exit_code=0,
            world_spent_at_exit_usd=0.0,
            world_budget_exhausted=False,
        ),
    )
    legion_events = [
        {"ts": "2026-12-01T12:00:00+00:00", "agent": "a1", "type": "turn_started", "data": {}},
        {
            "ts": "2026-12-01T12:10:00+00:00",
            "agent": "a1",
            "type": "turn_ended",
            "data": {"data": {"tokens": {model_id: {"input": 1_000_000, "output": 0}}}},
        },
    ]
    (run_dir / "legion_events.jsonl").write_text("\n".join(json.dumps(e) for e in legion_events) + "\n", encoding="utf-8")
    (run_dir / "legion_run.json").write_text(
        json.dumps(
            _sample_legion_run(
                cost_usd=0.10,
                tokens={model_id: {"input": 1_000_000}},
                started_at="2026-12-01T12:00:00+00:00",
                ended_at="2026-12-01T12:10:00+00:00",
            )
        ),
        encoding="utf-8",
    )
    (run_dir / "events.jsonl").write_text("\n".join(json.dumps(e) for e in world_events) + "\n", encoding="utf-8")
    (run_dir / "export.json").write_text(
        json.dumps({"run_id": run_dir.name, "candidates": candidates, "spend_ledger": []}),
        encoding="utf-8",
    )
    save_test_trajectory(
        run_dir / "test_trajectory.json",
        TestTrajectory(
            run_id=run_dir.name,
            mode="no_llm_accuracy",
            min_delta_f1=0.005,
            evaluated_at="2026-12-01T12:20:00+00:00",
            test_eval_spend_usd=0.0,
            points=test_points,
        ),
    )


def _mk_tpt(
    order: int, cid: str, dev_f1: float, test_f1: float, *, base: bool = False, promo: bool = False, error_count: int = 0
) -> TestTrajectoryPoint:
    return TestTrajectoryPoint(
        order=order,
        dev_candidate_id=cid,
        test_candidate_id=f"test-{cid}",
        dev_ts="2026-12-01T12:04:00+00:00",
        agent="a1",
        parent_id="main",
        commit_sha=f"sha-{cid}",
        note="",
        is_baseline=base,
        is_promoted=promo,
        is_dev_best=not base,
        dev_combined_f1=dev_f1,
        dev_presence_f1=dev_f1,
        dev_span_f1=dev_f1,
        test_combined_f1=test_f1,
        test_presence_f1=test_f1,
        test_span_f1=test_f1,
        test_micro_presence_f1=test_f1,
        test_micro_span_f1=test_f1,
        test_hallucination_rate=0.0,
        test_eval_cost_usd=0.0,
        test_usd_per_1k_docs=0.0,
        test_p50_s=0.1,
        test_p95_s=0.2,
        n_docs=60,
        error_count=error_count,
        cached=False,
    )


def test_missing_baseline_does_not_fabricate_t0_score(tmp_path: Path) -> None:
    run_dir = tmp_path / "no_base"
    _write_minimal_run_fixture(
        run_dir,
        world_events=[
            {"ts": "2026-12-01T12:05:00+00:00", "kind": "evaluate", "candidate_id": "c1", "agent": "a1", "split": "dev", "combined_f1": 0.72, "promoted": True}
        ],
        candidates=[{"candidate_id": "c1", "split": "dev", "promoted": 1}],
        test_points=(_mk_tpt(0, "c1", 0.72, 0.70, base=False, promo=True),),
    )
    tl = build_run_timeline(run_dir)
    assert tl.events[0].is_baseline is True
    assert tl.events[0].candidate_id is None
    assert tl.events[0].dev_combined_f1 == 0.0
    assert tl.events[0].test_combined_f1 == 0.0
    assert tl.events[0].current_main_test_f1 == 0.0
    assert tl.events[1].current_main_test_f1 == pytest.approx(0.70)


def test_missing_test_trajectory_targets_and_error_count_warnings(tmp_path: Path) -> None:
    # Case A: promoted dev candidate c2 missing from test_trajectory.json.
    run_a = tmp_path / "missing_promo"
    _write_minimal_run_fixture(
        run_a,
        world_events=[
            {"ts": "2026-12-01T12:00:05+00:00", "kind": "evaluate", "candidate_id": "baseline-v0", "agent": "baseline", "split": "dev", "combined_f1": 0.52, "promoted": False},
            {"ts": "2026-12-01T12:04:00+00:00", "kind": "evaluate", "candidate_id": "c1", "agent": "a1", "split": "dev", "combined_f1": 0.70, "promoted": True},
            {"ts": "2026-12-01T12:08:00+00:00", "kind": "evaluate", "candidate_id": "c2", "agent": "a1", "split": "dev", "combined_f1": 0.75, "promoted": True},
        ],
        candidates=[
            {"candidate_id": "baseline-v0", "split": "dev", "promoted": 0},
            {"candidate_id": "c1", "split": "dev", "promoted": 1},
            {"candidate_id": "c2", "split": "dev", "promoted": 1},
        ],
        test_points=(
            _mk_tpt(0, "baseline-v0", 0.52, 0.45, base=True),
            _mk_tpt(1, "c1", 0.70, 0.68, promo=True, error_count=2),
        ),
    )
    with pytest.raises(TimelineIntegrityError, match="missing from test_trajectory.json"):
        build_run_timeline(run_a, strict_checksum=True)
    tl_warn = build_run_timeline(run_a, strict_checksum=False)
    assert any("missing from test_trajectory.json: c2" in w for w in tl_warn.integrity.warnings)
    assert any("error_count=2" in w for w in tl_warn.integrity.warnings)

    # Case B: baseline-v0 present in dev, missing from test_trajectory.json.
    run_b = tmp_path / "missing_base"
    _write_minimal_run_fixture(
        run_b,
        world_events=[
            {"ts": "2026-12-01T12:00:05+00:00", "kind": "evaluate", "candidate_id": "baseline-v0", "agent": "baseline", "split": "dev", "combined_f1": 0.52, "promoted": False},
        ],
        candidates=[{"candidate_id": "baseline-v0", "split": "dev", "promoted": 0}],
        test_points=(),
    )
    with pytest.raises(TimelineIntegrityError, match="Baseline dev candidate"):
        build_run_timeline(run_b, strict_checksum=True)


def test_eof_flush_strict_non_eof_checksum_and_orphaned_turn_end_ts(tmp_path: Path) -> None:
    model_id = "thinkingmachines/inkling-2-mini"
    # Turn 1 (a1): orphaned message at 12:08 flushed by next turn_started at 12:25 -> end_ts MUST be 12:08!
    # Turn 2 (a1): normal turn_ended 100k input ($0.01).
    # Turn 3 (a1): EOF flush adding 1,000,000 input ($0.10 > usd_tol=0.02).
    raw_events = [
        {"ts": "2026-12-01T12:07:00+00:00", "agent": "a1", "type": "turn_started", "data": {}},
        {
            "ts": "2026-12-01T12:08:00+00:00",
            "agent": "a1",
            "type": "message",
            "data": {"message": {"role": "assistant", "model": model_id, "usage": {"input": 50_000, "output": 0}}},
        },
        {"ts": "2026-12-01T12:25:00+00:00", "agent": "a1", "type": "turn_started", "data": {}},
        {
            "ts": "2026-12-01T12:26:00+00:00",
            "agent": "a1",
            "type": "turn_ended",
            "data": {"data": {"tokens": {model_id: {"input": 100_000, "output": 0}}}},
        },
        {"ts": "2026-12-01T12:26:00+00:00", "agent": "a1", "type": "turn_started", "data": {}},
        {
            "ts": "2026-12-01T12:27:00+00:00",
            "agent": "a1",
            "type": "message",
            "data": {"message": {"role": "assistant", "model": model_id, "usage": {"input": 1_000_000, "output": 0}}},
        },
    ]
    ev_path = tmp_path / "legion_events.jsonl"
    ev_path.write_text("\n".join(json.dumps(e) for e in raw_events) + "\n", encoding="utf-8")

    # Non-EOF matches exactly: 150k input ($0.015). EOF adds $0.10 (> $0.02 tol) -> MUST still pass!
    lr_ok = _sample_legion_run(cost_usd=0.015, tokens={model_id: {"input": 150_000}})
    segs, integrity = parse_legion_turn_segments(ev_path, lr_ok)
    assert integrity.checksum_ok is True
    assert integrity.parsed_agent_usd == pytest.approx(0.115, abs=1e-6)
    orphaned = next(s for s in segs if s.source == "message_fallback")
    assert orphaned.start_ts == datetime(2026, 12, 1, 12, 7, tzinfo=UTC).timestamp()
    assert orphaned.end_ts == datetime(2026, 12, 1, 12, 8, tzinfo=UTC).timestamp()

    # Total including EOF flush matches legion_run.json exactly (1.15M input, $0.115) -> MUST also pass!
    lr_eof_included = _sample_legion_run(cost_usd=0.115, tokens={model_id: {"input": 1_150_000}})
    _, eof_inc_integrity = parse_legion_turn_segments(ev_path, lr_eof_included)
    assert eof_inc_integrity.checksum_ok is True
    assert eof_inc_integrity.usd_delta == pytest.approx(0.0, abs=1e-6)

    # Non-EOF deficit masked by EOF flush (+1M > 10k deficit) -> MUST fail!
    lr_bad = _sample_legion_run(cost_usd=0.016, tokens={model_id: {"input": 160_000}})
    _, bad_integrity = parse_legion_turn_segments(ev_path, lr_bad)
    assert bad_integrity.checksum_ok is False


def test_extract_price_tables_seeds_default_from_spec_types_when_top_level_absent(tmp_path: Path) -> None:
    model_id = "thinkingmachines/inkling-2-mini"
    ev_path = tmp_path / "legion_events.jsonl"
    ev_path.write_text(
        "\n".join(
            [
                json.dumps({"ts": "2026-12-01T12:00:00+00:00", "agent": "a1", "type": "turn_started", "data": {}}),
                json.dumps(
                    {
                        "ts": "2026-12-01T12:01:00+00:00",
                        "agent": "a1",
                        "type": "turn_ended",
                        "data": {"data": {"tokens": {model_id: {"input": 1_000_000, "output": 0}}}},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    legion_run = {
        "spec": {
            # No top-level model/pricing; only spec.types!
            "types": {
                "agent": {
                    "model": model_id,
                    "pricing": [0.10, 0.40, 0.015],
                    "resolved_model": {"model_id": model_id, "pricing": None},
                }
            },
        },
        "totals": {"cost_usd": 0.10, "tokens": {model_id: {"input": 1_000_000}}},
        "agents": [],
        "removed_agents": [],
    }
    _, integrity = parse_legion_turn_segments(ev_path, legion_run)
    assert integrity.checksum_ok is True
    assert integrity.parsed_agent_usd == pytest.approx(0.10, abs=1e-6)


def test_sum_opt_world_spend_usd() -> None:
    assert sum_opt_world_spend_usd({"candidates": []}) is None
    assert (
        sum_opt_world_spend_usd(
            {
                "candidates": [{"candidate_id": "custom-test", "split": "test"}],
                "spend_ledger": [{"eval_id": "custom-test", "cost_usd": 4.0}, {"eval_id": "test-c1", "cost_usd": 2.0}],
            }
        )
        == 0.0
    )
    assert (
        sum_opt_world_spend_usd(
            {
                "candidates": [{"candidate_id": "c1", "split": "dev"}, {"candidate_id": "custom-test", "split": "test"}],
                "spend_ledger": [
                    {"eval_id": "c1", "cost_usd": 0.25},
                    {"eval_id": "custom-test", "cost_usd": 4.0},
                    {"eval_id": "test-c1", "cost_usd": 2.0},
                ],
            }
        )
        == 0.25
    )
