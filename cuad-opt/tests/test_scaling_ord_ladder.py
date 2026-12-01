"""Slice 5 tests: Ord lambda recovery, anti-leakage BoK, cluster bootstrap, milestones, end-to-end CLI."""

from __future__ import annotations

import importlib
import itertools
import json
import math
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from scaling.manifest import upsert_manifest_run
from scaling.ord_ladder import (
    bootstrap_ord_comparison,
    build_shared_log2_grid,
    compute_milestones,
    fit_ord_ols,
    synthesize_indep_bok_iid_exact,
    synthesize_indep_bok_without_replacement,
)
from scaling.report import render_report_markdown
from scaling.schemas import (
    ManifestRunEntry,
    MissingRunArtifactError,
    RunMeta,
    TestTrajectory,
    TestTrajectoryPoint,
    save_run_meta,
    save_test_trajectory,
)
from scaling.timeline import AlignedEvent, RunTimeline, TimelineIntegrity, TokenCounts, TurnSpendSegment


def _synthetic_timeline(
    run_id: str,
    agents: int,
    seed: int,
    points: list[tuple[float, float, float, float]],
    *,
    final_tokens: int = 2_000_000,
) -> RunTimeline:
    """Build an in-memory RunTimeline from `(tokens, wall_s, dev_f1, test_f1)` tuples."""
    meta = RunMeta(
        run_id=run_id,
        agents=agents,
        seed=seed,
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
        legion_run_dir=f"{run_id}-20261201-120000",
        started_at="2026-12-01T12:00:00+00:00",
        ended_at="2026-12-01T13:00:00+00:00",
        elapsed_seconds=3600.0,
        exit_code=0,
        world_spent_at_exit_usd=0.5,
        world_budget_exhausted=False,
    )
    t0 = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
    events: list[AlignedEvent] = []
    best_dev = 0.0
    best_test = 0.0
    for idx, (toks, wall_s, dev_f1, test_f1) in enumerate(points):
        best_dev = max(best_dev, dev_f1)
        best_test = max(best_test, test_f1)
        ts_dt = t0 + timedelta(seconds=wall_s)
        usd = toks * 1e-6
        events.append(
            AlignedEvent(
                ts=ts_dt.isoformat(),
                ts_epoch=ts_dt.timestamp(),
                wall_seconds=wall_s,
                kind="baseline" if idx == 0 else "evaluate",
                split="dev",
                candidate_id="baseline-v0" if idx == 0 else f"c{idx}",
                artifact_name=None,
                agent="baseline" if idx == 0 else "a1",
                is_baseline=idx == 0,
                is_promoted=idx > 0,
                is_dev_best=idx == len(points) - 1,
                dev_combined_f1=dev_f1,
                test_combined_f1=test_f1,
                running_best_dev_f1=best_dev,
                current_main_test_f1=test_f1,
                best_seen_test_f1=best_test,
                agent_input_tokens=int(toks),
                agent_output_tokens=0,
                agent_cached_tokens=0,
                agent_cache_write_tokens=0,
                agent_total_tokens=int(toks),
                agent_usd=usd,
                world_usd=usd * 0.25,
                total_usd=usd * 1.25,
            )
        )
    zero = TokenCounts(input=final_tokens)
    integrity = TimelineIntegrity(
        checksum_ok=True,
        parsed_tokens=zero,
        reported_tokens=zero,
        token_delta=TokenCounts(),
        parsed_agent_usd=final_tokens * 1e-6,
        reported_agent_usd=final_tokens * 1e-6,
        usd_delta=0.0,
        budget_overshoot_ratio=1.0,
        cache_read_share=0.0,
        world_budget_utilization=0.1,
        attribution_mode="subturn_linear",
        clock_skew_warning=None,
        warnings=(),
    )
    return RunTimeline(
        run_meta=meta,
        t0_ts=t0.isoformat(),
        integrity=integrity,
        turn_segments=(),
        events=tuple(events),
        final_agent_tokens=final_tokens,
        final_agent_usd=final_tokens * 1e-6,
        final_world_usd=final_tokens * 0.25e-6,
        final_total_usd=final_tokens * 1.25e-6,
        final_wall_seconds=points[-1][1],
    )


@pytest.mark.parametrize("true_lambda", [0.0, 0.5, 0.75, 1.0, 1.25])
def test_fit_ord_ols_recovers_exact_lambda(true_lambda: float) -> None:
    a, b = 0.20, 0.04
    c = b * (1.0 - true_lambda)
    samples = [
        (n, float(t), a + b * math.log2(t) - c * math.log2(n))
        for n in (1, 4, 16)
        for t in (100_000, 400_000, 1_600_000, 6_400_000)
    ]
    fit = fit_ord_ols(samples)
    assert fit.degenerate is False
    assert fit.lambda_hat == pytest.approx(true_lambda, abs=1e-8)
    assert fit.r_squared == pytest.approx(1.0, abs=1e-8)


def test_independent_bok_anti_leakage_and_exact_iid_matches_brute_force() -> None:
    # Seed 3 has highest dev (0.70) at T/2=500k, but LOWER test (0.61) than Seed 2 (dev=0.68, test=0.66)!
    # Also include a tie case at T/2=250k where Seed 1 and Seed 2 tie on dev=0.60.
    s1 = _synthetic_timeline("n1-s1", 1, 1, [(0, 0, 0.50, 0.45), (250_000, 100, 0.60, 0.55), (500_000, 200, 0.65, 0.60)])
    s2 = _synthetic_timeline("n1-s2", 1, 2, [(0, 0, 0.50, 0.45), (250_000, 120, 0.60, 0.63), (500_000, 240, 0.68, 0.66)])
    s3 = _synthetic_timeline("n1-s3", 1, 3, [(0, 0, 0.50, 0.45), (250_000, 110, 0.58, 0.50), (500_000, 210, 0.70, 0.61)])

    wor = synthesize_indep_bok_without_replacement([s1, s2, s3], k=2, grid=[500_000.0, 1_000_000.0])
    # At T=1_000_000 (T/2=500k), subsets of size 2 are:
    # {s1,s2} -> dev winner s2 (test=0.66), oracle=0.66
    # {s1,s3} -> dev winner s3 (test=0.61), oracle=0.61
    # {s2,s3} -> dev winner s3 (test=0.61!), oracle=0.66!
    # Mean dev-selected = (0.66 + 0.61 + 0.61) / 3, Mean oracle = (0.66 + 0.61 + 0.66) / 3
    assert wor[1]["test_f1"] == pytest.approx((0.66 + 0.61 + 0.61) / 3.0, abs=1e-12)
    assert wor[1]["oracle_test_f1"] == pytest.approx((0.66 + 0.61 + 0.66) / 3.0, abs=1e-12)
    assert wor[1]["test_f1"] < wor[1]["oracle_test_f1"]

    # Verify exact closed-form i.i.d. formula matches brute-force S^k enumeration for k=2 and k=4 (including dev tie at 250k!).
    for k in (2, 4):
        grid = [k * 250_000.0, k * 500_000.0]
        iid = synthesize_indep_bok_iid_exact([s1, s2, s3], k=k, grid=grid)
        seeds = [
            [(0.60, 0.55), (0.60, 0.63), (0.58, 0.50)],  # at 250k
            [(0.65, 0.60), (0.68, 0.66), (0.70, 0.61)],  # at 500k
        ]
        for idx, pair_list in enumerate(seeds):
            total = 0.0
            combos = list(itertools.product(pair_list, repeat=k))
            for draw in combos:
                max_d = max(d for d, _ in draw)
                tied_t = [t for d, t in draw if abs(d - max_d) <= 1e-12]
                total += sum(tied_t) / len(tied_t)
            expected = total / len(combos)
            assert iid[idx]["test_f1"] == pytest.approx(expected, abs=1e-12)


def test_wor_vs_iid_separation_bootstrap_determinism_and_degeneracy() -> None:
    # 3 N=1 seeds with N in {1, 4, 16}: WOR cannot evaluate k=4 or k=16 (needs >=4), so WOR has only N=1 -> degenerate;
    # i.i.d. sensitivity covers all of {1, 4, 16}!
    def _mk(n: int, seed: int, shift: float) -> RunTimeline:
        pts = [
            (0, 0.0, 0.50, 0.45),
            (200_000, 60.0 / n, 0.58 + shift, 0.55 + shift),
            (600_000, 180.0 / n, 0.66 + shift, 0.63 + shift),
            (1_600_000, 480.0 / n, 0.74 + shift, 0.71 + shift),
        ]
        return _synthetic_timeline(f"r-n{n}-s{seed}", n, seed, pts, final_tokens=1_800_000)

    by_n = {
        1: [_mk(1, 1, 0.0), _mk(1, 2, 0.01), _mk(1, 3, -0.01)],
        4: [_mk(4, 1, -0.02), _mk(4, 2, -0.01), _mk(4, 3, -0.03)],
        16: [_mk(16, 1, -0.04), _mk(16, 2, -0.03), _mk(16, 3, -0.05)],
    }
    res1 = bootstrap_ord_comparison(by_n, n_grid=12, n_boot=100, seed=42)
    res2 = bootstrap_ord_comparison(by_n, n_grid=12, n_boot=100, seed=42)
    assert asdict(res1) == asdict(res2)
    assert res1.n_values_indep_wor == (1,)
    assert res1.indep_wor_fit.degenerate is True
    assert res1.n_values_indep_iid == (1, 4, 16)
    assert res1.indep_iid_fit.degenerate is False
    assert res1.lambda_swarm.estimate is not None
    assert res1.lambda_swarm.ci_low <= res1.lambda_swarm.estimate <= res1.lambda_swarm.ci_high
    # WOR emits point-only BootstrapCI (no biased with-replacement CI); i.i.d. sensitivity has valid paired CIs.
    assert res1.lambda_indep_wor.ci_low is None
    assert res1.lambda_indep_wor.ci_high is None
    assert res1.delta_lambda_wor.ci_low is None
    assert res1.delta_lambda_wor.ci_high is None
    assert res1.lambda_indep_iid_sensitivity.ci_low is not None
    assert res1.lambda_indep_iid_sensitivity.ci_high is not None
    assert res1.delta_lambda_iid_sensitivity.estimate is not None
    assert res1.delta_lambda_iid_sensitivity.ci_low is not None
    assert res1.delta_lambda_iid_sensitivity.ci_high is not None

    # Flat b=0 curves must produce clean degenerate counts without ZeroDivisionError/NaN.
    flat_by_n = {
        1: [_synthetic_timeline("f-1", 1, 1, [(0, 0, 0.5, 0.5), (1_000_000, 100, 0.5, 0.5)], final_tokens=1_000_000)],
        4: [_synthetic_timeline("f-4", 4, 1, [(0, 0, 0.5, 0.5), (1_000_000, 25, 0.5, 0.5)], final_tokens=1_000_000)],
    }
    flat_res = bootstrap_ord_comparison(flat_by_n, n_grid=8, n_boot=20, seed=0)
    assert flat_res.swarm_fit.degenerate is True
    assert flat_res.degenerate_draws_swarm == 20
    json.dumps(asdict(flat_res), allow_nan=False)


def test_censored_milestones() -> None:
    by_n = {
        1: [
            _synthetic_timeline("n1-1", 1, 1, [(0, 0, 0.5, 0.45), (500_000, 600, 0.68, 0.66), (1_000_000, 1200, 0.74, 0.72)]),
            _synthetic_timeline("n1-2", 1, 2, [(0, 0, 0.5, 0.45), (600_000, 700, 0.67, 0.65)]),
            _synthetic_timeline("n1-3", 1, 3, [(0, 0, 0.5, 0.45), (700_000, 800, 0.60, 0.58)]),
        ],
        4: [
            _synthetic_timeline("n4-1", 4, 1, [(0, 0, 0.5, 0.45), (600_000, 200, 0.69, 0.67)]),
            _synthetic_timeline("n4-2", 4, 2, [(0, 0, 0.5, 0.45), (800_000, 250, 0.68, 0.66)]),
            _synthetic_timeline("n4-3", 4, 3, [(0, 0, 0.5, 0.45), (900_000, 300, 0.67, 0.65)]),
        ],
    }
    rows = {(r.milestone_f1, r.agents): r for r in compute_milestones(by_n, [0.65, 0.72])}
    # At 0.65: 2/3 N=1 seeds reach (600s, 700s, +inf) -> censored median = 700s, 600k tokens!
    assert rows[(0.65, 1)].reached_count == 2
    assert rows[(0.65, 1)].censored_median_wall_s == 700.0
    assert rows[(0.65, 1)].censored_median_x == 600_000.0
    # At 0.65: 3/3 N=4 seeds reach (200s, 250s, 300s) -> median 250s -> speedup = 700/250 = 2.8x, mult = 800/600 = 1.3333x
    assert rows[(0.65, 4)].censored_median_wall_s == 250.0
    assert rows[(0.65, 4)].wall_speedup_vs_n1 == pytest.approx(2.8, abs=1e-4)
    assert rows[(0.65, 4)].compute_multiplier_vs_n1 == pytest.approx(800_000 / 600_000, abs=1e-4)
    # At 0.72: only 1/3 N=1 reaches -> censored median is None!
    assert rows[(0.72, 1)].reached_count == 1
    assert rows[(0.72, 1)].censored_median_wall_s is None


def _create_disk_sweep(root: Path) -> Path:
    """Create a complete synthetic 3x2 sweep (`N in {1, 4, 16}` x 2 seeds) with real git bundles."""
    manifest_path = root / "scaling_manifest.json"
    model_id = "thinkingmachines/inkling-2-mini"
    t0 = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)

    for n in (1, 4, 16):
        for seed in (1, 2):
            run_id = f"cuad-n{n}-s{seed}"
            run_dir = root / "runs" / run_id
            run_dir.mkdir(parents=True)

            # Build real temp git repo + bundle.
            repo = root / "_repos" / run_id
            repo.mkdir(parents=True)
            subprocess.run(["git", "-C", str(repo), "init", "-b", "main"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@t"], check=True, capture_output=True)
            (repo / "extract.py").write_text("def extract():\n    return 0\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-m", "base"], check=True, capture_output=True)
            base_sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()

            (repo / "extract.py").write_text(f"def extract():\n    return {n + seed}\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-m", "c1"], check=True, capture_output=True)
            c1_sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()

            (repo / "extract.py").write_text(f"def extract():\n    model = 'art-{run_id}'\n    return {n + seed + 1}\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-m", "c2"], check=True, capture_output=True)
            c2_sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
            subprocess.run(["git", "-C", str(repo), "bundle", "create", str(run_dir / "pipeline.bundle"), "--all"], check=True, capture_output=True)

            dur_s = 3600.0 / n
            ended = t0 + timedelta(seconds=dur_s)
            t1 = t0 + timedelta(seconds=dur_s * 0.35)
            t2 = t0 + timedelta(seconds=dur_s * 0.85)

            # 10M input + 2.5M output = $1.00 + $1.00 = $2.00 exact!
            legion_evs = [
                {"ts": t0.isoformat(), "agent": "a1", "type": "turn_started", "data": {}},
                {
                    "ts": ended.isoformat(),
                    "agent": "a1",
                    "type": "turn_ended",
                    "data": {"data": {"tokens": {model_id: {"input": 10_000_000, "output": 2_500_000}}}},
                },
            ]
            (run_dir / "legion_events.jsonl").write_text("\n".join(json.dumps(e) for e in legion_evs) + "\n", encoding="utf-8")
            (run_dir / "legion_run.json").write_text(
                json.dumps(
                    {
                        "started_at": t0.isoformat(),
                        "ended_at": ended.isoformat(),
                        "stop_reason": "budget",
                        "spec": {
                            "model": model_id,
                            "pricing": [0.10, 0.40, 0.015],
                            "types": {"agent": {"model": model_id, "pricing": [0.10, 0.40, 0.015]}},
                        },
                        "totals": {"cost_usd": 2.0, "tokens": {model_id: {"input": 10_000_000, "output": 2_500_000}}},
                        "budget": {"budget_usd": 2.0, "cost_usd": 2.0, "stop": "hard"},
                        "agents": [{"name": "a1", "type": "agent"}],
                        "removed_agents": [],
                    }
                ),
                encoding="utf-8",
            )

            bonus = 0.005 * seed - 0.01 * math.log2(n)
            f1_1 = round(0.60 + bonus, 4)
            f1_2 = round(0.70 + bonus, 4)
            world_evs = [
                {"ts": t0.isoformat(), "kind": "evaluate", "candidate_id": "baseline-v0", "agent": "baseline", "split": "dev", "combined_f1": 0.52, "promoted": False},
                {"ts": t1.isoformat(), "kind": "evaluate", "candidate_id": "c1", "agent": "a1", "split": "dev", "combined_f1": f1_1 + 0.02, "promoted": True},
                {"ts": t2.isoformat(), "kind": "evaluate", "candidate_id": "c2", "agent": "a2" if n > 1 else "a1", "split": "dev", "combined_f1": f1_2 + 0.02, "promoted": True},
            ]
            (run_dir / "events.jsonl").write_text("\n".join(json.dumps(e) for e in world_evs) + "\n", encoding="utf-8")
            (run_dir / "export.json").write_text(
                json.dumps(
                    {
                        "run_id": run_id,
                        "mode": "no_llm_accuracy",
                        "min_delta_f1": 0.005,
                        "candidates": [
                            {"candidate_id": "baseline-v0", "ts": t0.isoformat(), "agent": "baseline", "parent_id": "main", "split": "dev", "commit_sha": base_sha, "promoted": 0},
                            {"candidate_id": "c1", "ts": t1.isoformat(), "agent": "a1", "parent_id": "baseline-v0", "split": "dev", "commit_sha": c1_sha, "promoted": 1},
                            {"candidate_id": "c2", "ts": t2.isoformat(), "agent": "a2" if n > 1 else "a1", "parent_id": "c1", "split": "dev", "commit_sha": c2_sha, "promoted": 1},
                        ],
                        "artifacts": [{"artifact_name": f"art-{run_id}", "agent": "a1"}],
                        "spend_ledger": [
                            {"ts": t1.isoformat(), "eval_id": "c1", "kind": "jev", "cost_usd": 0.15},
                            {"ts": t2.isoformat(), "eval_id": "c2", "kind": "jev", "cost_usd": 0.25},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            def _tpt(order: int, cid: str, ts_iso: str, sha: str, dev_v: float, test_v: float, base: bool, promo: bool, ag: str) -> TestTrajectoryPoint:
                return TestTrajectoryPoint(
                    order=order,
                    dev_candidate_id=cid,
                    test_candidate_id=f"test-{cid}",
                    dev_ts=ts_iso,
                    agent=ag,
                    parent_id="main",
                    commit_sha=sha,
                    note="",
                    is_baseline=base,
                    is_promoted=promo,
                    is_dev_best=cid == "c2",
                    dev_combined_f1=dev_v,
                    dev_presence_f1=dev_v,
                    dev_span_f1=dev_v,
                    test_combined_f1=test_v,
                    test_presence_f1=test_v,
                    test_span_f1=test_v,
                    test_micro_presence_f1=test_v,
                    test_micro_span_f1=test_v,
                    test_hallucination_rate=0.0,
                    test_eval_cost_usd=0.0,
                    test_usd_per_1k_docs=0.0,
                    test_p50_s=0.2,
                    test_p95_s=0.4,
                    n_docs=60,
                    error_count=0,
                    cached=False,
                )

            save_test_trajectory(
                run_dir / "test_trajectory.json",
                TestTrajectory(
                    run_id=run_id,
                    mode="no_llm_accuracy",
                    min_delta_f1=0.005,
                    evaluated_at=ended.isoformat(),
                    test_eval_spend_usd=0.0,
                    points=(
                        _tpt(0, "baseline-v0", t0.isoformat(), base_sha, 0.52, 0.457, True, False, "baseline"),
                        _tpt(1, "c1", t1.isoformat(), c1_sha, f1_1 + 0.02, f1_1, False, True, "a1"),
                        _tpt(2, "c2", t2.isoformat(), c2_sha, f1_2 + 0.02, f1_2, False, True, "a2" if n > 1 else "a1"),
                    ),
                ),
            )
            save_run_meta(
                run_dir / "run_meta.json",
                RunMeta(
                    run_id=run_id,
                    agents=n,
                    seed=seed,
                    mode="no_llm_accuracy",
                    min_delta_f1=0.005,
                    budget_usd=2.0,
                    world_budget_usd=15.0,
                    trial_hours=16.0,
                    agent_max_turns=50,
                    loop_until="12h",
                    run_timeout_s=45000,
                    spec_path="spec-acc-n1.yaml" if n == 1 else "spec-no-llm.yaml",
                    task_dir="task/agent-acc-n1" if n == 1 else "task/agent-no-llm",
                    stop_reason="budget",
                    budget_stop="hard",
                    legion_run_dir=f"{run_id}-20261201-120000",
                    started_at=t0.isoformat(),
                    ended_at=ended.isoformat(),
                    elapsed_seconds=dur_s,
                    exit_code=0,
                    world_spent_at_exit_usd=0.40,
                    world_budget_exhausted=False,
                ),
            )
            upsert_manifest_run(manifest_path, ManifestRunEntry(run_id=run_id, agents=n, seed=seed))
    return manifest_path


def test_end_to_end_cli_pure_stdlib_with_numpy_matplotlib_blocked_and_hard_cutover(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    manifest_path = _create_disk_sweep(tmp_path)
    out_dir = tmp_path / "out"

    class _BlockPlotLibs:
        def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> None:
            if fullname.split(".")[0] in ("matplotlib", "numpy"):
                raise ImportError(f"blocked: {fullname}")
            return None

    monkeypatch.setattr(sys, "meta_path", [_BlockPlotLibs(), *sys.meta_path])
    for m in [k for k in list(sys.modules) if k in ("matplotlib", "numpy") or k.startswith(("matplotlib.", "numpy."))]:
        monkeypatch.delitem(sys.modules, m, raising=False)

    cli = importlib.import_module("scripts.analyze_scaling")
    rc = cli.main(["--manifest", str(manifest_path), "--out-dir", str(out_dir), "--n-boot", "50", "--bootstrap-seed", "7"])
    assert rc == 0
    assert "numpy" not in sys.modules
    assert "matplotlib" not in sys.modules

    report = json.loads((out_dir / "scaling_report.json").read_text(encoding="utf-8"))
    md = (out_dir / "scaling_report.md").read_text(encoding="utf-8")
    assert len(report["runs"]) == 6
    assert report["ord_axes"]["agent_total_tokens"]["lambda_swarm"]["estimate"] is not None
    assert "## 1. Run Integrity & Stop-Reason Audit" in md
    assert "## 2. Toby Ord Scaling Exponent" in md
    assert "## 5. Structural Diagnostics" in md

    # Requesting --figures while matplotlib is missing exits cleanly with code 2 and install hint.
    rc_fig = cli.main(["--manifest", str(manifest_path), "--out-dir", str(out_dir), "--n-boot", "10", "--figures"])
    assert rc_fig == 2
    assert "uv sync --extra analysis" in capsys.readouterr().err

    # Hard cutover: deleting legion_events.jsonl from one run must fail immediately.
    (tmp_path / "runs" / "cuad-n1-s1" / "legion_events.jsonl").unlink()
    with pytest.raises(MissingRunArtifactError, match="legion_events.jsonl"):
        cli.main(["--manifest", str(manifest_path), "--out-dir", str(out_dir), "--n-boot", "10"])


def test_optional_figures_rendering_when_matplotlib_installed(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    pytest.importorskip("numpy")
    manifest_path = _create_disk_sweep(tmp_path)
    out_dir = tmp_path / "out_figs"
    cli = importlib.import_module("scripts.analyze_scaling")
    rc = cli.main(["--manifest", str(manifest_path), "--out-dir", str(out_dir), "--n-boot", "25", "--figures"])
    assert rc == 0
    fig_dir = out_dir / "figures"
    expected = [
        "fig1_equal_budget_ladder_tokens.png",
        "fig2_equal_budget_ladder_usd.png",
        "fig3_ord_lambda_and_milestones.png",
        "fig4_diagnostics_vs_n.png",
    ]
    for name in expected:
        p = fig_dir / name
        assert p.is_file()
        assert p.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_build_shared_log2_grid_resists_tiny_early_outlier() -> None:
    outlier = _synthetic_timeline("out", 1, 1, [(0, 0, 0.5, 0.45), (1_000, 1, 0.51, 0.46), (20_000_000, 1000, 0.7, 0.65)], final_tokens=20_000_000)
    normals = [
        _synthetic_timeline(f"n-{i}", 1, i + 2, [(0, 0, 0.5, 0.45), (1_000_000, 100, 0.6, 0.55), (20_000_000, 1000, 0.7, 0.65)], final_tokens=20_000_000)
        for i in range(5)
    ]
    grid = build_shared_log2_grid([outlier, *normals], x_attr="agent_total_tokens", n_grid=25)
    assert grid[0] == pytest.approx(1_000_000.0)
    assert grid[-1] == pytest.approx(20_000_000.0)


def test_bok_wall_seconds_interpolates_via_turn_segments() -> None:
    t0 = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
    t0_s = t0.timestamp()
    tl_base = _synthetic_timeline(
        "seg-1",
        1,
        1,
        [(0, 0, 0.5, 0.45), (1_000_000, 1000.0, 0.7, 0.65)],
        final_tokens=1_000_000,
    )
    seg = TurnSpendSegment(
        agent="a1",
        model="m",
        start_ts=t0_s,
        end_ts=t0_s + 1000.0,
        tokens=TokenCounts(input=1_000_000),
        usd=0.10,
        source="turn_total",
    )
    tl_with_seg = RunTimeline(
        run_meta=tl_base.run_meta,
        t0_ts=tl_base.t0_ts,
        integrity=tl_base.integrity,
        turn_segments=(seg,),
        events=tl_base.events,
        final_agent_tokens=1_000_000,
        final_agent_usd=0.10,
        final_world_usd=0.0,
        final_total_usd=0.10,
        final_wall_seconds=1000.0,
    )
    tl2 = RunTimeline(
        run_meta=tl_base.run_meta.model_copy(update={"run_id": "seg-2", "seed": 2}),
        t0_ts=tl_base.t0_ts,
        integrity=tl_base.integrity,
        turn_segments=(seg,),
        events=tl_base.events,
        final_agent_tokens=1_000_000,
        final_agent_usd=0.10,
        final_world_usd=0.0,
        final_total_usd=0.10,
        final_wall_seconds=1000.0,
    )
    # Query at T=1_000_000 for k=2 -> per_seed_budget = 500_000 -> halfway through the 1000s turn -> ~500s!
    wor = synthesize_indep_bok_without_replacement([tl_with_seg, tl2], k=2, grid=[1_000_000.0])
    iid = synthesize_indep_bok_iid_exact([tl_with_seg, tl2], k=2, grid=[1_000_000.0])
    assert wor[0]["wall_seconds"] == pytest.approx(500.0, abs=1.0)
    assert iid[0]["wall_seconds"] == pytest.approx(500.0, abs=1.0)


def test_report_markdown_distinguishes_na_vs_censored_and_surfaces_iid_delta() -> None:
    report = {
        "sweep_id": "s1",
        "model": "m",
        "mode": "no_llm_accuracy",
        "min_delta_f1": 0.005,
        "target_budget_usd": 2.0,
        "preflight_warnings": [],
        "runs": [],
        "ord_axes": {
            ax: {
                "lambda_swarm": {"estimate": 0.8, "ci_low": 0.7, "ci_high": 0.9},
                "lambda_indep_wor": {"estimate": 0.6, "ci_low": None, "ci_high": None},
                "delta_lambda_wor": {"estimate": 0.2, "ci_low": None, "ci_high": None},
                "lambda_indep_iid_sensitivity": {"estimate": 0.55, "ci_low": 0.45, "ci_high": 0.65},
                "delta_lambda_iid_sensitivity": {"estimate": 0.25, "ci_low": 0.10, "ci_high": 0.40},
                "swarm_fit": {"r_squared": 0.98},
            }
            for ax in ("agent_total_tokens", "agent_usd", "total_usd")
        },
        "equal_budget_ladder": [],
        "milestones": [
            # N=1 censored -> N=4 reached (medians present) must show "n/a" for speedup/multiplier, NOT "censored"!
            {
                "milestone_f1": 0.70,
                "agents": 1,
                "reached_count": 0,
                "total_seeds": 3,
                "censored_median_wall_s": None,
                "censored_median_x": None,
                "wall_speedup_vs_n1": None,
                "compute_multiplier_vs_n1": None,
            },
            {
                "milestone_f1": 0.70,
                "agents": 4,
                "reached_count": 3,
                "total_seeds": 3,
                "censored_median_wall_s": 400.0,
                "censored_median_x": 1_200_000.0,
                "wall_speedup_vs_n1": None,
                "compute_multiplier_vs_n1": None,
            },
        ],
        "diagnostics_by_n": [],
    }
    md = render_report_markdown(report)
    assert "Δλ i.i.d. (90% CI)" in md
    assert "0.250 [0.100, 0.400]" in md
    assert "| 0.70 | 1 | 0/3 | censored | censored | censored | censored |" in md
    assert "| 0.70 | 4 | 3/3 | 400.0 | n/a | 1.20 | n/a |" in md
