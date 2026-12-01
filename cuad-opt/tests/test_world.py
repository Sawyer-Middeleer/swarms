"""Unit tests for CuadOptWorld: budget caps, candidate evaluation, branching, and training artifacts."""

from __future__ import annotations

import base64
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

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
        res_id = w.reserve_budget(0.60)
        w.settle_spend(
            res_id,
            eval_id=eval_id,
            doc_id=docs[0]["doc_id"],
            kind="openrouter",
            model="mini",
            cost_usd=0.60,
            prompt_tokens=1000,
        )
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
    assert not hasattr(CuadOptWorld, "record_spend")
    extra_res = world.reserve_budget(0.10)
    world.settle_spend(extra_res, eval_id="extra", kind="openrouter", model="big", cost_usd=0.50)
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
        res_id = w.reserve_budget(0.01)
        w.settle_spend(
            res_id,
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


def test_world_strict_mode_indexes_duplicate_id_and_untruncated_pareto(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    _make_fake_data(data_root)
    clauses = [{"name": "Governing Law", "description": "Governing law"}]

    with pytest.raises(ValueError, match="invalid mode"):
        CuadOptWorld(
            work_root=tmp_path / "work_bad",
            data_root=data_root,
            artifacts_root=tmp_path / "artifacts_bad",
            run_id="bad-mode",
            clauses=clauses,
            mode="typo_mode",
        )

    eval_calls = 0

    def counting_eval(*, repo_tar, docs, clauses, eval_id, eval_token, proxy_base_url, world_base_url, extra_env):
        nonlocal eval_calls
        eval_calls += 1
        res_id = world.reserve_budget(0.02)
        world.settle_spend(res_id, eval_id=eval_id, doc_id=docs[0]["doc_id"], kind="openrouter", model="big", cost_usd=0.02)
        return [
            DocEvalOutcome(
                doc_id=docs[0]["doc_id"],
                predictions={"Governing Law": ["governed by Delaware law"]},
                elapsed_s=0.1,
            )
        ]

    world = CuadOptWorld(
        work_root=tmp_path / "work",
        data_root=data_root,
        artifacts_root=tmp_path / "artifacts",
        run_id="pareto-cap-test",
        clauses=clauses,
        budget_cap_usd=100.0,
        eval_runner=counting_eval,
    )
    world.seed_from_bundle_bytes(_make_seed_bundle(tmp_path))

    # SQLite indexes exist.
    with world._connect() as conn:
        spend_idx = {r["name"] for r in conn.execute("PRAGMA index_list(spend_ledger)").fetchall()}
        cand_idx = {r["name"] for r in conn.execute("PRAGMA index_list(candidates)").fetchall()}
    assert "idx_spend_ledger_eval_doc_kind" in spend_idx
    assert "idx_candidates_split_f1" in cand_idx

    # Pre-eval duplicate explicit_id check fails before invoking eval_runner.
    world.evaluate_internal(patch="", split="dev", parent_id="main", agent_name="op", note="first", explicit_id="fixed-1")
    assert eval_calls == 1
    with pytest.raises(ToolError) as dup_exc:
        world.evaluate_internal(patch="", split="dev", parent_id="main", agent_name="op", note="dup", explicit_id="fixed-1")
    assert dup_exc.value.code == "duplicate_candidate_id"
    assert eval_calls == 1

    # Insert 105 dev candidates: ranks 1..104 have high F1=0.90 and high cost=$10.0,
    # while rank 105 has lower F1=0.50 and ultra-low cost=$0.01 (so it IS Pareto-optimal!).
    with world._db_lock, world._connect() as conn:
        for i in range(104):
            conn.execute(
                """
                INSERT INTO candidates (
                    candidate_id, ts, agent, parent_id, split, commit_sha, note, n_docs,
                    combined_f1, presence_f1, span_f1, micro_presence_f1, micro_span_f1,
                    hallucination_rate, eval_cost_usd, usd_per_1k_docs, p50_s, p95_s,
                    train_capex_usd, promoted, details_json
                ) VALUES (?, ?, ?, ?, 'dev', 'sha', '', 1, 0.90, 0.90, 0.90, 0.90, 0.90, 0.0, 0.01, 10.0, 0.1, 0.2, 0.0, 0, '{}')
                """,
                (f"expensive-{i:03d}", f"2026-01-01T00:{i // 60:02d}:{i % 60:02d}", "a", "main"),
            )
        conn.execute(
            """
            INSERT INTO candidates (
                candidate_id, ts, agent, parent_id, split, commit_sha, note, n_docs,
                combined_f1, presence_f1, span_f1, micro_presence_f1, micro_span_f1,
                hallucination_rate, eval_cost_usd, usd_per_1k_docs, p50_s, p95_s,
                train_capex_usd, promoted, details_json
            ) VALUES ('cheap-pareto', '2026-01-01T02:00:00', 'a', 'main', 'dev', 'sha', '', 1, 0.50, 0.50, 0.50, 0.50, 0.50, 0.0, 0.001, 0.01, 0.1, 0.2, 0.0, 0, '{}')
            """
        )

    top5 = world._list_candidates("dev", limit=5)
    assert len(top5) == 5
    status = world.get_status()
    assert status["dev_candidate_count"] == 106
    frontier_ids = {r["candidate_id"] for r in status["dev_pareto_frontier"]}
    assert "cheap-pareto" in frontier_ids


def test_atomic_main_promotion_under_concurrent_evaluations(tmp_path: Path) -> None:
    import threading

    data_root = tmp_path / "data"
    _make_fake_data(data_root)
    clauses = [
        {"name": "Governing Law", "description": "Governing law"},
        {"name": "Cap On Liability", "description": "Liability cap"},
    ]
    from services import world as world_mod

    orig_score = world_mod.score_predictions
    f1_by_note = {"cand-high": 0.90, "cand-low": 0.60, "cand-mid": 0.75}
    barrier = threading.Barrier(3)

    def concurrent_eval(*, repo_tar, docs, clauses, eval_id, eval_token, proxy_base_url, world_base_url, extra_env):
        # Synchronize all 3 workers so they enter the promotion critical section concurrently.
        barrier.wait(timeout=5.0)
        return [
            DocEvalOutcome(
                doc_id=docs[0]["doc_id"],
                predictions={"Governing Law": [eval_id], "Cap On Liability": []},
                elapsed_s=0.1,
            )
        ]

    def fake_score(docs, clause_names, **kwargs):
        cid = docs[0].pred.get("Governing Law", [""])[0]
        f1 = f1_by_note[cid]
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

    world_mod.score_predictions = fake_score
    try:
        world = CuadOptWorld(
            work_root=tmp_path / "work",
            data_root=data_root,
            artifacts_root=tmp_path / "artifacts",
            run_id="atomic-promo",
            clauses=clauses,
            budget_cap_usd=10.0,
            eval_runner=concurrent_eval,
        )
        world.seed_from_bundle_bytes(_make_seed_bundle(tmp_path))

        def _submit(idx: int, cid: str) -> dict[str, Any]:
            patch = (
                "diff --git a/extract.py b/extract.py\n"
                "--- a/extract.py\n"
                "+++ b/extract.py\n"
                "@@ -1 +1 @@\n"
                "-VERSION = 1\n"
                f"+VERSION = {idx + 2}\n"
            )
            return world.evaluate_internal(
                patch=patch,
                split="dev",
                parent_id="baseline",
                agent_name=f"agent-{idx}",
                note=cid,
                explicit_id=cid,
            )

        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = [
                pool.submit(_submit, 0, "cand-high"),
                pool.submit(_submit, 1, "cand-low"),
                pool.submit(_submit, 2, "cand-mid"),
            ]
            results = [f.result() for f in futs]

        main_sha = world._head_sha("refs/heads/main")
        by_id = {r["candidate_id"]: r for r in results}
        assert main_sha == by_id["cand-high"]["commit_sha"]
        with world._connect() as conn:
            promoted_rows = conn.execute(
                "SELECT candidate_id, commit_sha, combined_f1 FROM candidates WHERE promoted = 1 ORDER BY combined_f1 DESC"
            ).fetchall()
        assert promoted_rows
        assert promoted_rows[0]["commit_sha"] == main_sha
        assert float(promoted_rows[0]["combined_f1"]) == pytest.approx(0.90)
    finally:
        world_mod.score_predictions = orig_score


def test_get_repo_bundle_commit_sha_matches_bundle_under_concurrent_main_promotion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    data_root = tmp_path / "data"
    _make_fake_data(data_root)
    clauses = [
        {"name": "Governing Law", "description": "Governing law"},
        {"name": "Cap On Liability", "description": "Liability cap"},
    ]
    from services import world as world_mod

    def noop_eval(*, repo_tar, docs, clauses, eval_id, eval_token, proxy_base_url, world_base_url, extra_env):
        return [
            DocEvalOutcome(
                doc_id=docs[0]["doc_id"],
                predictions={
                    "Governing Law": ["governed by Delaware law"],
                    "Cap On Liability": ["Liability shall not exceed $50,000"],
                },
                elapsed_s=0.05,
            )
        ]

    world = CuadOptWorld(
        work_root=tmp_path / "work",
        data_root=data_root,
        artifacts_root=tmp_path / "artifacts",
        run_id="bundle-race-test",
        clauses=clauses,
        budget_cap_usd=10.0,
        eval_runner=noop_eval,
    )
    base_sha = world.seed_from_bundle_bytes(_make_seed_bundle(tmp_path))

    # Deterministic TOCTOU test: promote refs/heads/main from a worker thread right after
    # get_repo_bundle("main") releases _git_lock and before `git bundle create` executes.
    real_run = subprocess.run
    injected_promo: dict[str, Any] = {}
    race_fired = False

    def racing_run(cmd: Any, *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        nonlocal race_fired
        if (
            not race_fired
            and isinstance(cmd, list)
            and "bundle" in cmd
            and "create" in cmd
            and "refs/heads/main" in cmd
        ):
            race_fired = True
            patch = (
                "diff --git a/extract.py b/extract.py\n"
                "--- a/extract.py\n"
                "+++ b/extract.py\n"
                "@@ -1 +1 @@\n"
                "-VERSION = 1\n"
                "+VERSION = 99\n"
            )

            def _promote() -> None:
                injected_promo["res"] = world.evaluate_internal(
                    patch=patch,
                    split="dev",
                    parent_id="baseline",
                    agent_name="promoter",
                    note="race-promote",
                    explicit_id="cand-race-1",
                )

            t = threading.Thread(target=_promote)
            t.start()
            t.join(timeout=10.0)
            assert not t.is_alive()
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(world_mod.subprocess, "run", racing_run)
    bundle_res = world.get_repo_bundle("main")
    monkeypatch.undo()

    assert race_fired is True
    promoted_sha = injected_promo["res"]["commit_sha"]
    assert promoted_sha != base_sha
    assert bundle_res["commit_sha"] == promoted_sha

    out_bundle = tmp_path / "race.bundle"
    out_bundle.write_bytes(base64.b64decode(bundle_res["bundle_b64"]))
    heads = subprocess.run(
        ["git", "bundle", "list-heads", str(out_bundle)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    head_map = {line.split(None, 1)[1]: line.split(None, 1)[0] for line in heads if line.strip()}
    assert head_map["refs/heads/main"] == bundle_res["commit_sha"]

    # Concurrent promotion + get_repo_bundle("main") stress loop: every returned commit_sha
    # must match `git bundle list-heads` in the accompanying bundle.
    orig_score = world_mod.score_predictions
    f1_counter = iter([0.92, 0.94, 0.96, 0.98])
    f1_lock = threading.Lock()

    def escalating_score(docs, clause_names, **kwargs):
        with f1_lock:
            f1 = next(f1_counter, 0.99)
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

    world_mod.score_predictions = escalating_score
    try:
        stop_readers = threading.Event()
        mismatches: list[tuple[str, str]] = []
        bundles_checked = 0
        check_lock = threading.Lock()

        def _reader(worker_idx: int) -> None:
            nonlocal bundles_checked
            i = 0
            while not stop_readers.is_set():
                b = world.get_repo_bundle("main")
                bp = tmp_path / f"stress-{worker_idx}-{i}.bundle"
                bp.write_bytes(base64.b64decode(b["bundle_b64"]))
                hp = subprocess.run(
                    ["git", "bundle", "list-heads", str(bp)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                b_heads = {ln.split(None, 1)[1]: ln.split(None, 1)[0] for ln in hp.stdout.splitlines() if ln.strip()}
                actual_sha = b_heads["refs/heads/main"]
                with check_lock:
                    bundles_checked += 1
                    if actual_sha != b["commit_sha"]:
                        mismatches.append((b["commit_sha"], actual_sha))
                i += 1

        def _promoter(idx: int) -> None:
            patch = (
                "diff --git a/extract.py b/extract.py\n"
                "--- a/extract.py\n"
                "+++ b/extract.py\n"
                "@@ -1 +1 @@\n"
                "-VERSION = 1\n"
                f"+VERSION = {idx + 200}\n"
            )
            world.evaluate_internal(
                patch=patch,
                split="dev",
                parent_id="baseline",
                agent_name=f"p-{idx}",
                note=f"promo-{idx}",
                explicit_id=f"cand-stress-{idx}",
            )

        with ThreadPoolExecutor(max_workers=6) as pool:
            reader_futs = [pool.submit(_reader, r_idx) for r_idx in range(2)]
            promo_futs = [pool.submit(_promoter, p_idx) for p_idx in range(4)]
            for f in promo_futs:
                f.result()
            stop_readers.set()
            for f in reader_futs:
                f.result()

        assert bundles_checked >= 2
        assert mismatches == []
    finally:
        world_mod.score_predictions = orig_score
