"""Unit tests for CuadOptWorld: budget caps, candidate evaluation, branching, and training artifacts."""

from __future__ import annotations

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from legion.world import Agent, ToolError
from services.world import (
    GPU_TRAIN_RESERVE_USD,
    BudgetExceededError,
    CuadOptWorld,
    DocEvalOutcome,
    compute_cold_openrouter_cost,
)


def _make_seed_bundle(tmp_path: Path) -> bytes:
    repo = tmp_path / "seed_pipeline"
    repo.mkdir()
    (repo / "extract.py").write_text("VERSION = 1\n", encoding="utf-8")
    subprocess.run(["git", "init", "-b", "main", str(repo)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "test"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)
    bundle = tmp_path / "seed.bundle"
    subprocess.run(["git", "-C", str(repo), "bundle", "create", str(bundle), "refs/heads/main"], check=True, capture_output=True)
    return bundle.read_bytes()


def _make_fake_data(data_root: Path) -> None:
    (data_root / "pdfs").mkdir(parents=True)
    (data_root / "txts").mkdir(parents=True)
    for split in ("smoke", "dev", "test"):
        doc_id = f"{split}_0000"
        (data_root / "pdfs" / f"{doc_id}.pdf").write_bytes(b"%PDF-1.4\n")
        (data_root / "txts" / f"{doc_id}.txt").write_text(
            "This Agreement is governed by Delaware law. Liability shall not exceed $50,000.",
            encoding="utf-8",
        )
        manifest = [
            {
                "doc_id": doc_id,
                "pdf_rel_path": f"pdfs/{doc_id}.pdf",
                "txt_rel_path": f"txts/{doc_id}.txt",
                "gold": {
                    "Governing Law": ["governed by Delaware law"],
                    "Cap On Liability": ["Liability shall not exceed $50,000"],
                },
            }
        ]
        (data_root / f"{split}_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_world_evaluate_pareto_and_budget_enforcement(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    _make_fake_data(data_root)
    clauses = [
        {"name": "Governing Law", "description": "Governing law"},
        {"name": "Cap On Liability", "description": "Liability cap"},
    ]

    world_box: dict[str, CuadOptWorld] = {}

    def fake_eval(*, repo_tar, docs, clauses, eval_id, eval_token, proxy_base_url, world_base_url, extra_env):
        w = world_box["w"]
        assert w.resolve_eval_token(eval_token) == eval_id
        w.record_spend(eval_id=eval_id, doc_id=docs[0]["doc_id"], kind="openrouter", model="mini", cost_usd=0.60, prompt_tokens=1000)
        return [
            DocEvalOutcome(
                doc_id=docs[0]["doc_id"],
                predictions={
                    "Governing Law": ["governed by Delaware law"],
                    "Cap On Liability": ["Liability shall not exceed $50,000"],
                },
                elapsed_s=1.25,
            )
        ]

    def fake_train(*, run_id, artifact_name, train_script, predict_script, use_gpu):
        return {"exit_code": 0, "elapsed_s": 45.0, "stdout_tail": "trained ok", "files": ["model.joblib"]}

    world = CuadOptWorld(
        work_root=tmp_path / "work",
        data_root=data_root,
        artifacts_root=tmp_path / "artifacts",
        run_id="test-run",
        clauses=clauses,
        budget_cap_usd=1.00,
        eval_runner=fake_eval,
        train_runner=fake_train,
    )
    world_box["w"] = world
    world.seed_from_bundle_bytes(_make_seed_bundle(tmp_path))

    agent = Agent(name="alpha")
    patch = (
        "diff --git a/extract.py b/extract.py\n"
        "--- a/extract.py\n"
        "+++ b/extract.py\n"
        "@@ -1 +1 @@\n"
        "-VERSION = 1\n"
        "+VERSION = 2\n"
    )
    res = world.evaluate_candidate(agent=agent, patch=patch, split="dev", parent_id="main", note="v2")
    assert res["combined_f1"] == 1.0
    assert res["is_pareto"] is True
    assert res["promoted_to_main"] is True
    assert res["eval_cost_usd"] == pytest.approx(0.60)
    assert res["budget"]["remaining_usd"] == pytest.approx(0.40)

    # Training job bills L4 GPU seconds cleanly.
    tr = world.run_training_job(agent=agent, artifact_name="router_v1", train_script="print('hi')", use_gpu=True)
    assert tr["ok"] is True
    assert tr["train_cost_usd"] > 0.0
    assert len(world.list_artifacts()["artifacts"]) == 1

    # Exceeding budget triggers hard stop.
    world.record_spend(eval_id="extra", kind="openrouter", model="big", cost_usd=0.50)
    with pytest.raises(BudgetExceededError):
        world.check_budget()
    with pytest.raises(ToolError) as exc_info:
        world.evaluate_candidate(agent=agent, patch="", split="smoke", parent_id="main")
    assert exc_info.value.code == "budget_exceeded"

    # Agents cannot inspect hidden test split.
    world.budget_cap_usd = 5.0
    t_res = world.evaluate_internal(patch="", split="test", parent_id="main", agent_name="operator", note="hidden")
    with pytest.raises(ToolError):
        world.get_candidate_details(t_res["candidate_id"])


def test_cold_marginal_cost_ignores_cross_candidate_cache_but_credits_intra_doc_cache(tmp_path: Path) -> None:
    pricing = {"google/gemini-2.5-flash": (0.30 / 1_000_000.0, 2.50 / 1_000_000.0, 0.03 / 1_000_000.0)}

    # Call #1 on a doc: 80k cached_tokens from an earlier candidate MUST be billed at full uncached rate.
    call1 = compute_cold_openrouter_cost(
        pricing, "google/gemini-2.5-flash", prompt_tokens=100_000, completion_tokens=1_000, cached_tokens=80_000, doc_call_index=1
    )
    assert call1 == pytest.approx(0.03 + 0.0025)

    # Call #2 on the SAME doc: 80k intra-doc cached tokens ARE credited at cache-read rate.
    call2 = compute_cold_openrouter_cost(
        pricing, "google/gemini-2.5-flash", prompt_tokens=100_000, completion_tokens=1_000, cached_tokens=80_000, doc_call_index=2
    )
    assert call2 == pytest.approx(20_000 * (0.30 / 1e6) + 80_000 * (0.03 / 1e6) + 0.0025)
    assert call2 < call1

    # Verify World decouples actual billed spend (budget cap) from cold marginal cost (Pareto $/1k).
    data_root = tmp_path / "data"
    _make_fake_data(data_root)
    clauses = [
        {"name": "Governing Law", "description": "Governing law"},
        {"name": "Cap On Liability", "description": "Liability cap"},
    ]
    box: dict[str, CuadOptWorld] = {}

    def cached_eval(*, repo_tar, docs, clauses, eval_id, eval_token, proxy_base_url, world_base_url, extra_env):
        w = box["w"]
        idx = w.next_doc_call_index(eval_id, docs[0]["doc_id"])
        assert idx == 1
        # Provider billed $0.005 due to cross-candidate cache, but cold list cost is $0.030.
        w.record_spend(
            eval_id=eval_id,
            doc_id=docs[0]["doc_id"],
            kind="openrouter",
            model="google/gemini-2.5-flash",
            cost_usd=0.005,
            cold_cost_usd=0.030,
            prompt_tokens=100_000,
            cached_tokens=80_000,
        )
        assert w.next_doc_call_index(eval_id, docs[0]["doc_id"]) == 2
        return [
            DocEvalOutcome(
                doc_id=docs[0]["doc_id"],
                predictions={
                    "Governing Law": ["governed by Delaware law"],
                    "Cap On Liability": ["Liability shall not exceed $50,000"],
                },
                elapsed_s=1.0,
            )
        ]

    world = CuadOptWorld(
        work_root=tmp_path / "work",
        data_root=data_root,
        artifacts_root=tmp_path / "artifacts",
        run_id="cold-cost-test",
        clauses=clauses,
        budget_cap_usd=5.0,
        eval_runner=cached_eval,
    )
    box["w"] = world
    world.seed_from_bundle_bytes(_make_seed_bundle(tmp_path))

    res = world.evaluate_candidate(agent=Agent(name="tester"), patch="", split="dev", parent_id="main")
    assert res["eval_cost_usd"] == pytest.approx(0.005)
    assert res["budget"]["spent_usd"] == pytest.approx(0.005)
    # 1 doc at $0.030 cold cost -> $30.00 / 1k docs (NOT $5.00 from cross-candidate cache!)
    assert res["usd_per_1k_docs"] == pytest.approx(30.0)


def test_no_llm_accuracy_mode_only_notifies_on_strict_new_best_f1(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    _make_fake_data(data_root)
    clauses = [
        {"name": "Governing Law", "description": "Governing law"},
        {"name": "Cap On Liability", "description": "Liability cap"},
    ]
    wins: list[str] = []
    call_preds = [
        {"Governing Law": ["governed by Delaware law"], "Cap On Liability": []},  # 0.50 F1
        {"Governing Law": ["governed by Delaware law"], "Cap On Liability": []},  # 0.50 F1 (tie -> no win)
        {"Governing Law": ["governed by Delaware law"], "Cap On Liability": ["Liability shall not exceed $50,000"]},  # 1.00 F1 (new #1!)
    ]

    def step_eval(*, repo_tar, docs, clauses, eval_id, eval_token, proxy_base_url, world_base_url, extra_env):
        preds = call_preds.pop(0)
        return [DocEvalOutcome(doc_id=docs[0]["doc_id"], predictions=preds, elapsed_s=0.5)]

    world = CuadOptWorld(
        work_root=tmp_path / "work",
        data_root=data_root,
        artifacts_root=tmp_path / "artifacts",
        run_id="acc-mode-test",
        clauses=clauses,
        budget_cap_usd=5.0,
        mode="no_llm_accuracy",
        eval_runner=step_eval,
        on_pareto_win=lambda r: wins.append(r["candidate_id"]),
    )
    world.seed_from_bundle_bytes(_make_seed_bundle(tmp_path))

    r1 = world.evaluate_candidate(agent=Agent(name="a"), patch="", split="dev", parent_id="main", note="first")
    r2 = world.evaluate_candidate(agent=Agent(name="b"), patch="", split="dev", parent_id="main", note="tie")
    r3 = world.evaluate_candidate(agent=Agent(name="c"), patch="", split="dev", parent_id="main", note="new-best")
    assert r1["is_pareto"] is True
    assert r2["is_pareto"] is False
    assert r3["is_pareto"] is True
    assert wins == [r1["candidate_id"], r3["candidate_id"]]


def test_min_delta_f1_promotion_and_immutable_artifacts(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    _make_fake_data(data_root)
    clauses = [
        {"name": "Governing Law", "description": "Governing law"},
        {"name": "Cap On Liability", "description": "Liability cap"},
    ]
    wins: list[str] = []

    def fake_train(*, run_id, artifact_name, train_script, predict_script, use_gpu):
        return {"exit_code": 0, "elapsed_s": 5.0, "stdout_tail": "ok", "files": ["model.pt"]}

    # Use a patched scorer output via 2-clause predictions: 0.50 (baseline) -> 0.50 (no gain) -> 1.00 (+0.50 >= 0.005).
    # Plus explicitly verify small delta (< 0.005) does not promote while cumulative >= 0.005 over main DOES promote.
    from services import world as world_mod

    orig_score = world_mod.score_predictions
    fake_f1s = iter([0.5000, 0.5030, 0.5060])

    def fake_score(docs, clause_names, **kwargs):
        f1 = next(fake_f1s)
        return {
            "n_docs": len(docs),
            "combined_f1": f1,
            "presence_f1": f1,
            "span_f1": f1,
            "micro_presence_f1": f1,
            "micro_span_f1": f1,
            "hallucination_rate": 0.0,
            "worst_clauses": [],
            "per_clause": {},
        }

    def noop_eval(*, repo_tar, docs, clauses, eval_id, eval_token, proxy_base_url, world_base_url, extra_env):
        return [DocEvalOutcome(doc_id=docs[0]["doc_id"], predictions={}, elapsed_s=0.1)]

    world_mod.score_predictions = fake_score
    try:
        world = CuadOptWorld(
            work_root=tmp_path / "work",
            data_root=data_root,
            artifacts_root=tmp_path / "artifacts",
            run_id="delta-test",
            clauses=clauses,
            budget_cap_usd=5.0,
            mode="accuracy",
            min_delta_f1=0.005,
            eval_runner=noop_eval,
            train_runner=fake_train,
            on_pareto_win=lambda r: wins.append(r["candidate_id"]),
        )
        world.seed_from_bundle_bytes(_make_seed_bundle(tmp_path))

        base = world.evaluate_internal(
            patch="", split="dev", parent_id="main", agent_name="baseline", note="base", promote_if_pareto=False, explicit_id="baseline-v0"
        )
        assert base["combined_f1"] == 0.5000
        assert base["promoted_to_main"] is False

        small = world.evaluate_candidate(agent=Agent(name="a"), patch="", split="dev", parent_id="main", note="+0.003 noise")
        assert small["combined_f1"] == 0.5030
        assert small["promoted_to_main"] is False
        assert small["is_pareto"] is False

        big = world.evaluate_candidate(agent=Agent(name="b"), patch="", split="dev", parent_id="main", note="+0.006 over main")
        assert big["combined_f1"] == 0.5060
        assert big["promoted_to_main"] is True
        assert big["is_pareto"] is True
        assert wins == [base["candidate_id"], big["candidate_id"]] or wins == [big["candidate_id"]]
        assert big["candidate_id"] in wins and small["candidate_id"] not in wins

        # Artifacts are immutable once published.
        tr1 = world.run_training_job(agent=Agent(name="a"), artifact_name="clf-v1", train_script="print(1)", use_gpu=False)
        assert tr1["ok"] is True
        with pytest.raises(ToolError, match="already exists"):
            world.run_training_job(agent=Agent(name="b"), artifact_name="clf-v1", train_script="print(2)", use_gpu=False)
    finally:
        world_mod.score_predictions = orig_score


def test_atomic_budget_reservation_and_threaded_training_cap(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    _make_fake_data(data_root)
    clauses = [{"name": "Governing Law", "description": "Governing law"}]

    world = CuadOptWorld(
        work_root=tmp_path / "work",
        data_root=data_root,
        artifacts_root=tmp_path / "artifacts",
        run_id="budget-race-test",
        clauses=clauses,
        budget_cap_usd=0.50,
    )

    # Reserve -> settle -> release invariants under concurrent threads.
    def _try_reserve(_i: int) -> str | None:
        try:
            return world.reserve_budget(0.15)
        except BudgetExceededError:
            return None

    with ThreadPoolExecutor(max_workers=12) as pool:
        tokens = list(pool.map(_try_reserve, range(20)))

    acquired = [t for t in tokens if t is not None]
    assert len(acquired) == 3  # 3 * 0.15 = 0.45 <= 0.50, 4th (0.60) rejected
    summary = world.budget_summary()
    assert summary["reserved_usd"] == pytest.approx(0.45)
    assert summary["remaining_usd"] == pytest.approx(0.05)

    # Settling replaces reservation atomically with actual spend; releasing frees reservation.
    world.settle_spend(acquired[0], eval_id="e1", kind="openrouter", model="mini", cost_usd=0.05)
    world.release_budget(acquired[1])
    world.release_budget(acquired[2])
    after = world.budget_summary()
    assert after["spent_usd"] == pytest.approx(0.05)
    assert after["reserved_usd"] == pytest.approx(0.0)
    assert after["remaining_usd"] == pytest.approx(0.45)

    # Multi-threaded run_training_job(use_gpu=True) respects reservation cap without overshooting.
    import threading

    barrier = threading.Barrier(4)
    in_flight = 0
    max_in_flight = 0
    count_lock = threading.Lock()

    def slow_train(*, run_id, artifact_name, train_script, predict_script, use_gpu):
        nonlocal in_flight, max_in_flight
        with count_lock:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
        try:
            barrier.wait(timeout=2.0)
        except threading.BrokenBarrierError:
            pass
        with count_lock:
            in_flight -= 1
        return {"exit_code": 0, "elapsed_s": 90.0, "stdout_tail": "ok", "files": ["model.pt"]}

    world2 = CuadOptWorld(
        work_root=tmp_path / "work2",
        data_root=data_root,
        artifacts_root=tmp_path / "artifacts2",
        run_id="train-race-test",
        clauses=clauses,
        budget_cap_usd=GPU_TRAIN_RESERVE_USD * 2.5,  # allows at most 2 concurrent reservations
        train_runner=slow_train,
    )

    def _run_train(idx: int) -> str:
        try:
            world2.run_training_job(
                agent=Agent(name=f"a{idx}"),
                artifact_name=f"art-{idx}",
                train_script="print(1)",
                use_gpu=True,
            )
            return "ok"
        except ToolError as exc:
            return exc.code or "err"

    with ThreadPoolExecutor(max_workers=6) as pool:
        outcomes = list(pool.map(_run_train, range(6)))

    assert max_in_flight <= 2
    assert outcomes.count("budget_exceeded") >= 1
    assert world2.budget_summary()["reserved_usd"] == pytest.approx(0.0)
    assert world2.budget_summary()["spent_usd"] <= world2.budget_cap_usd + 1e-6
