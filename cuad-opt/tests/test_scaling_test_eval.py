"""Slice 2 tests: untruncated promoted selection, idempotent resume, adaptive bump, crash safety."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from scaling.schemas import load_test_trajectory
from scaling.test_eval import (
    compute_budget_bump,
    find_errored_tests,
    merge_trajectory_points,
    partition_existing_tests,
    select_trajectory_targets,
)


def _dev_row(
    cid: str,
    ts: str,
    f1: float,
    *,
    promoted: int = 0,
    agent: str = "a1",
    parent_id: str = "main",
    sha: str | None = None,
) -> dict[str, Any]:
    return {
        "candidate_id": cid,
        "ts": ts,
        "agent": agent,
        "parent_id": parent_id,
        "split": "dev",
        "commit_sha": sha or f"sha-{cid}",
        "note": f"note-{cid}",
        "n_docs": 40,
        "combined_f1": f1,
        "presence_f1": min(1.0, f1 + 0.1),
        "span_f1": max(0.0, f1 - 0.1),
        "micro_presence_f1": f1,
        "micro_span_f1": f1,
        "hallucination_rate": 0.0,
        "eval_cost_usd": 0.01,
        "usd_per_1k_docs": 0.25,
        "p50_s": 0.2,
        "p95_s": 0.5,
        "promoted": promoted,
    }


def _test_row(cid: str, f1: float, *, cost: float = 0.05) -> dict[str, Any]:
    return {
        "candidate_id": f"test-{cid}",
        "ts": "2026-12-01T14:00:00+00:00",
        "agent": "test-eval",
        "parent_id": cid,
        "split": "test",
        "commit_sha": f"sha-{cid}",
        "note": f"hidden test for {cid}",
        "n_docs": 60,
        "combined_f1": f1,
        "presence_f1": f1 + 0.05,
        "span_f1": f1 - 0.05,
        "micro_presence_f1": f1 + 0.04,
        "micro_span_f1": f1 - 0.04,
        "hallucination_rate": 0.0,
        "eval_cost_usd": cost,
        "usd_per_1k_docs": round(cost / 60 * 1000, 4),
        "p50_s": 0.3,
        "p95_s": 0.8,
        "error_count": 0,
    }


def test_select_trajectory_targets_handles_over_200_candidates_and_unpromoted_dev_best() -> None:
    cands: list[dict[str, Any]] = [
        _dev_row("baseline-v0", "2026-12-01T10:00:00+00:00", 0.5225, promoted=0, agent="baseline"),
    ]
    promoted_indices = {10, 40, 90, 150, 205, 215, 224}
    for i in range(1, 225):
        ts = f"2026-12-01T10:{i // 60:02d}:{i % 60:02d}+00:00"
        f1 = 0.53 + i * 0.0008
        cands.append(_dev_row(f"c-{i:03d}", ts, f1, promoted=1 if i in promoted_indices else 0))
    # Final candidate #225 beats #224 by +0.003 (< min_delta_f1=0.005), so unpromoted but #1 dev.
    cands.append(_dev_row("c-225", "2026-12-01T13:55:00+00:00", 0.53 + 224 * 0.0008 + 0.003, promoted=0))

    targets = select_trajectory_targets(cands, include_dev_best=True)
    ids = [t.dev_candidate_id for t in targets]
    assert ids[0] == "baseline-v0"
    assert targets[0].is_baseline is True
    assert targets[0].is_promoted is False
    # Includes promoted rows past LIMIT 200 (205, 215, 224) plus unpromoted #1 dev (225).
    assert ids == ["baseline-v0", "c-010", "c-040", "c-090", "c-150", "c-205", "c-215", "c-224", "c-225"]
    assert all(t.is_promoted for t in targets[1:-1])
    assert targets[-1].is_promoted is False
    assert targets[-1].is_dev_best is True

    # Partition detects existing test rows cleanly.
    cached, pending = partition_existing_tests(targets, [*cands, _test_row("baseline-v0", 0.457)])
    assert list(cached) == ["baseline-v0"]
    assert len(pending) == 8


def test_eval_test_idempotent_resume_and_adaptive_budget_bump(tmp_path: Path, monkeypatch) -> None:
    eval_mod = importlib.import_module("scripts.eval_test")
    monkeypatch.setattr(eval_mod, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        eval_mod,
        "load_env",
        lambda root=None, **kw: {"CUAD_WORLD_URL": "https://world.test", "LEGION_WORLD_ADMIN_TOKEN": "a-tok"},
    )

    state_candidates = [
        _dev_row("baseline-v0", "2026-12-01T10:00:00+00:00", 0.52, promoted=0, agent="baseline"),
        _dev_row("c1", "2026-12-01T10:10:00+00:00", 0.60, promoted=1),
        _dev_row("c2", "2026-12-01T10:20:00+00:00", 0.65, promoted=1),
        _dev_row("c3", "2026-12-01T10:30:00+00:00", 0.70, promoted=1),
        _dev_row("c4", "2026-12-01T10:40:00+00:00", 0.74, promoted=1),
        # Pre-existing hidden-test rows (simulating resume after prior partial run).
        _test_row("baseline-v0", 0.457, cost=0.0),
        _test_row("c1", 0.560, cost=0.05),
    ]

    remaining = 1.6  # > headroom (1.0) initially; drops by 0.9 per eval -> triggers bump on second pending eval!
    posted: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal remaining
        url = str(request.url)
        if url == "https://world.test/_admin/state":
            return httpx.Response(
                200,
                json={
                    "run_id": "sweep-n4-s1",
                    "mode": "no_llm_accuracy",
                    "min_delta_f1": 0.005,
                    "budget": {"remaining_usd": remaining, "budget_cap_usd": 15.0, "spent_usd": 13.4},
                    "candidates": state_candidates,
                },
            )
        if url == "https://world.test/_admin/eval_split":
            body = json.loads(request.content.decode("utf-8"))
            posted.append(body)
            bump = float(body.get("bump_budget_usd", 0.0))
            remaining = remaining + bump - 0.9
            dev_id = body["parent_id"]
            res = _test_row(dev_id, 0.60 + 0.02 * len(posted), cost=0.9)
            res["budget"] = {"remaining_usd": round(remaining, 4)}
            return httpx.Response(200, json={"ok": True, "result": res})
        raise AssertionError(f"Unexpected call: {url}")

    transport = httpx.MockTransport(handler)
    orig_client = httpx.Client
    monkeypatch.setattr(eval_mod.httpx, "Client", lambda **kw: orig_client(transport=transport, **kw))

    # Wrong --run-id guard aborts before any POST.
    assert eval_mod.main(["--run-id", "wrong-run"]) == 2
    assert posted == []

    # Resume evaluates ONLY c2, c3, c4 (never baseline-v0 or c1!).
    assert eval_mod.main(["--run-id", "sweep-n4-s1", "--headroom-usd", "1.0", "--bump-step-usd", "2.0"]) == 0
    assert [p["parent_id"] for p in posted] == ["c2", "c3", "c4"]
    # Eval 1 (c2): remaining=1.6 >= 1.0 -> NO bump; after eval remaining=0.7.
    assert "bump_budget_usd" not in posted[0]
    # Eval 2 (c3): remaining=0.7 < 1.0 -> BUMP=2.0; after eval remaining=1.8.
    assert posted[1]["bump_budget_usd"] == 2.0
    # Eval 3 (c4): remaining=1.8 >= 1.0 -> NO bump.
    assert "bump_budget_usd" not in posted[2]

    traj = load_test_trajectory(tmp_path / "runs" / "sweep-n4-s1")
    assert [pt.dev_candidate_id for pt in traj.points] == ["baseline-v0", "c1", "c2", "c3", "c4"]
    assert [pt.cached for pt in traj.points] == [True, True, False, False, False]
    assert traj.points[-1].is_dev_best is True


def test_eval_test_checkpoints_incrementally_before_mid_batch_failure(tmp_path: Path, monkeypatch) -> None:
    eval_mod = importlib.import_module("scripts.eval_test")
    monkeypatch.setattr(eval_mod, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        eval_mod,
        "load_env",
        lambda root=None, **kw: {"CUAD_WORLD_URL": "https://world.test", "LEGION_WORLD_ADMIN_TOKEN": "a-tok"},
    )

    state_candidates = [
        _dev_row("baseline-v0", "2026-12-01T10:00:00+00:00", 0.52, promoted=0, agent="baseline"),
        _dev_row("c1", "2026-12-01T10:10:00+00:00", 0.60, promoted=1),
        _dev_row("c2", "2026-12-01T10:20:00+00:00", 0.65, promoted=1),
    ]
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        if str(request.url) == "https://world.test/_admin/state":
            return httpx.Response(
                200,
                json={
                    "run_id": "crash-run",
                    "mode": "no_llm_accuracy",
                    "min_delta_f1": 0.005,
                    "budget": {"remaining_usd": 5.0},
                    "candidates": state_candidates,
                },
            )
        calls += 1
        if calls == 3:
            raise httpx.ReadTimeout("simulated network drop")
        body = json.loads(request.content.decode("utf-8"))
        res = _test_row(body["parent_id"], 0.5 + 0.05 * calls, cost=0.05)
        res["budget"] = {"remaining_usd": 4.9}
        return httpx.Response(200, json={"ok": True, "result": res})

    transport = httpx.MockTransport(handler)
    orig_client = httpx.Client
    monkeypatch.setattr(eval_mod.httpx, "Client", lambda **kw: orig_client(transport=transport, **kw))

    with pytest.raises(httpx.ReadTimeout):
        eval_mod.main(["--run-id", "crash-run"])

    # First 2 checkpoints were already atomically persisted to disk!
    traj = load_test_trajectory(tmp_path / "runs" / "crash-run")
    assert [pt.dev_candidate_id for pt in traj.points] == ["baseline-v0", "c1"]
    assert compute_budget_bump(remaining_usd=0.5, headroom_usd=1.0, bump_step_usd=2.0) == 2.0
    assert compute_budget_bump(remaining_usd=1.5, headroom_usd=1.0, bump_step_usd=2.0) == 0.0


def test_partition_excludes_errored_tests_and_eval_test_refuses_poisoned_rows(
    tmp_path: Path, monkeypatch
) -> None:
    eval_mod = importlib.import_module("scripts.eval_test")
    monkeypatch.setattr(eval_mod, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        eval_mod,
        "load_env",
        lambda root=None, **kw: {"CUAD_WORLD_URL": "https://world.test", "LEGION_WORLD_ADMIN_TOKEN": "a-tok"},
    )

    errored_c1 = _test_row("c1", 0.0)
    errored_c1["error_count"] = 60
    cands = [
        _dev_row("baseline-v0", "2026-12-01T10:00:00+00:00", 0.52, promoted=0, agent="baseline"),
        _dev_row("c1", "2026-12-01T10:10:00+00:00", 0.60, promoted=1),
        _test_row("baseline-v0", 0.457, cost=0.0),
        errored_c1,
    ]
    targets = select_trajectory_targets(cands)
    cached, pending = partition_existing_tests(targets, cands)
    assert list(cached) == ["baseline-v0"]
    assert [t.dev_candidate_id for t in pending] == ["c1"]
    assert list(find_errored_tests(targets, cands)) == ["c1"]

    # Case A: pre-existing error_count > 0 in World state aborts cleanly with exit 1.
    def handler_pre_errored(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://world.test/_admin/state":
            return httpx.Response(
                200,
                json={
                    "run_id": "err-run",
                    "mode": "no_llm_accuracy",
                    "min_delta_f1": 0.005,
                    "budget": {"remaining_usd": 5.0},
                    "candidates": cands,
                },
            )
        raise AssertionError("Should abort before calling eval_split")

    orig_client = httpx.Client
    monkeypatch.setattr(
        eval_mod.httpx, "Client", lambda **kw: orig_client(transport=httpx.MockTransport(handler_pre_errored), **kw)
    )
    assert eval_mod.main(["--run-id", "err-run"]) == 1
    assert not (tmp_path / "runs" / "err-run" / "test_trajectory.json").exists()

    # Case B: mid-batch eval returns error_count > 0 -> preserves prior clean checkpoints, refuses poisoned row, exits 1.
    clean_cands = [c for c in cands if c.get("candidate_id") != "test-c1"]

    def handler_live_error(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://world.test/_admin/state":
            return httpx.Response(
                200,
                json={
                    "run_id": "err-run-2",
                    "mode": "no_llm_accuracy",
                    "min_delta_f1": 0.005,
                    "budget": {"remaining_usd": 5.0},
                    "candidates": clean_cands,
                },
            )
        if str(request.url) == "https://world.test/_admin/eval_split":
            res = _test_row("c1", 0.0, cost=0.02)
            res["error_count"] = 60
            return httpx.Response(200, json={"ok": True, "result": res})
        raise AssertionError(f"Unexpected call: {request.url}")

    monkeypatch.setattr(
        eval_mod.httpx, "Client", lambda **kw: orig_client(transport=httpx.MockTransport(handler_live_error), **kw)
    )
    assert eval_mod.main(["--run-id", "err-run-2"]) == 1
    traj = load_test_trajectory(tmp_path / "runs" / "err-run-2")
    assert [pt.dev_candidate_id for pt in traj.points] == ["baseline-v0"]


def test_eval_test_candidates_subset_merges_existing_trajectory_chronologically(
    tmp_path: Path, monkeypatch
) -> None:
    eval_mod = importlib.import_module("scripts.eval_test")
    monkeypatch.setattr(eval_mod, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        eval_mod,
        "load_env",
        lambda root=None, **kw: {"CUAD_WORLD_URL": "https://world.test", "LEGION_WORLD_ADMIN_TOKEN": "a-tok"},
    )

    state_candidates = [
        _dev_row("baseline-v0", "2026-12-01T10:00:00+00:00", 0.52, promoted=0, agent="baseline"),
        _dev_row("c1", "2026-12-01T10:10:00+00:00", 0.60, promoted=1),
        _dev_row("c2", "2026-12-01T10:20:00+00:00", 0.65, promoted=0),
        _dev_row("c3", "2026-12-01T10:30:00+00:00", 0.70, promoted=1),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://world.test/_admin/state":
            return httpx.Response(
                200,
                json={
                    "run_id": "merge-run",
                    "mode": "no_llm_accuracy",
                    "min_delta_f1": 0.005,
                    "budget": {"remaining_usd": 5.0},
                    "candidates": state_candidates,
                },
            )
        if str(request.url) == "https://world.test/_admin/eval_split":
            body = json.loads(request.content.decode("utf-8"))
            res = _test_row(body["parent_id"], 0.62, cost=0.10)
            res["budget"] = {"remaining_usd": 4.9}
            return httpx.Response(200, json={"ok": True, "result": res})
        raise AssertionError(f"Unexpected call: {request.url}")

    orig_client = httpx.Client
    monkeypatch.setattr(
        eval_mod.httpx, "Client", lambda **kw: orig_client(transport=httpx.MockTransport(handler), **kw)
    )

    # First run evaluates promoted history: baseline-v0, c1, c3 (total cost 0.30).
    assert eval_mod.main(["--run-id", "merge-run"]) == 0
    # Add c2 subset: must merge with existing trajectory rather than overwriting baseline-v0, c1, c3!
    assert eval_mod.main(["--run-id", "merge-run", "--candidates", "c2"]) == 0

    traj = load_test_trajectory(tmp_path / "runs" / "merge-run")
    assert [pt.dev_candidate_id for pt in traj.points] == ["baseline-v0", "c1", "c2", "c3"]
    assert [pt.order for pt in traj.points] == [0, 1, 2, 3]
    assert traj.test_eval_spend_usd == pytest.approx(0.40, abs=1e-6)
    assert len(merge_trajectory_points(traj.points, [])) == 4
