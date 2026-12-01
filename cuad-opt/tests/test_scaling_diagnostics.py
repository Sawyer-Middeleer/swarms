"""Slice 4 tests: dual-channel cross-agent lineage & causal-DAG vs parallel-branch EvoTrace cycling."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from scaling.diagnostics import (
    analyze_run_diagnostics,
    find_referenced_artifacts,
)
from scaling.schemas import MissingRunArtifactError, RunMeta, save_run_meta


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _init_repo(repo: Path) -> str:
    repo.mkdir(parents=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "cuad-test")
    _git(repo, "config", "user.email", "test@cuad.local")
    (repo / "extract.py").write_text("def extract():\n    x = 1\n    y = 2\n    return x + y\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "baseline-v0")
    return _git(repo, "rev-parse", "HEAD")


def _commit_on(repo: Path, parent_sha: str, branch: str, content: str, msg: str) -> str:
    _git(repo, "checkout", "-B", branch, parent_sha)
    (repo / "extract.py").write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "--allow-empty", "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


def _save_run_fixture(
    run_dir: Path,
    repo: Path,
    *,
    run_id: str,
    agents: int,
    candidates: list[dict[str, Any]],
    artifacts: list[dict[str, Any]],
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    _git(repo, "bundle", "create", str(run_dir / "pipeline.bundle"), "--all")
    save_run_meta(
        run_dir / "run_meta.json",
        RunMeta(
            run_id=run_id,
            agents=agents,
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
            legion_run_dir=f"{run_id}-20261201-120000",
            started_at="2026-12-01T12:00:00+00:00",
            ended_at="2026-12-01T13:00:00+00:00",
            elapsed_seconds=3600.0,
            exit_code=0,
            world_spent_at_exit_usd=0.5,
            world_budget_exhausted=False,
        ),
    )
    (run_dir / "export.json").write_text(
        json.dumps({"run_id": run_id, "candidates": candidates, "artifacts": artifacts}),
        encoding="utf-8",
    )


def test_parallel_branch_alternation_produces_zero_causal_dag_cycling(tmp_path: Path) -> None:
    """Two agents alternating commits off baseline MUST NOT create fake O(N) causal-DAG cycling."""
    repo = tmp_path / "repo"
    base_sha = _init_repo(repo)

    # Agent A edits x -> 10 (deletes x = 1); Agent B independently off base edits y -> 20 (deletes y = 2).
    c1 = _commit_on(repo, base_sha, "a1-1", "def extract():\n    x = 10\n    y = 2\n    return x + y\n", "c1")
    c2 = _commit_on(repo, base_sha, "a2-1", "def extract():\n    x = 1\n    y = 20\n    return x + y\n", "c2")
    # Agent A builds on c1; Agent B builds on c2 — neither ever re-introduces a line deleted in its OWN ancestry!
    c3 = _commit_on(repo, c1, "a1-2", "def extract():\n    x = 11\n    y = 2\n    return x + y\n", "c3")
    c4 = _commit_on(repo, c2, "a2-2", "def extract():\n    x = 1\n    y = 21\n    return x + y\n", "c4")

    run_dir = tmp_path / "run_parallel"
    _save_run_fixture(
        run_dir,
        repo,
        run_id="run_parallel",
        agents=2,
        candidates=[
            {"candidate_id": "baseline-v0", "ts": "2026-12-01T12:00:00+00:00", "agent": "baseline", "parent_id": "main", "split": "dev", "commit_sha": base_sha, "promoted": 0},
            {"candidate_id": "c1", "ts": "2026-12-01T12:01:00+00:00", "agent": "a1", "parent_id": "baseline-v0", "split": "dev", "commit_sha": c1, "promoted": 1},
            {"candidate_id": "c2", "ts": "2026-12-01T12:02:00+00:00", "agent": "a2", "parent_id": "baseline-v0", "split": "dev", "commit_sha": c2, "promoted": 0},
            {"candidate_id": "c3", "ts": "2026-12-01T12:03:00+00:00", "agent": "a1", "parent_id": "c1", "split": "dev", "commit_sha": c3, "promoted": 0},
            {"candidate_id": "c4", "ts": "2026-12-01T12:04:00+00:00", "agent": "a2", "parent_id": "c2", "split": "dev", "commit_sha": c4, "promoted": 0},
        ],
        artifacts=[],
    )

    diag = analyze_run_diagnostics(run_dir)
    assert diag.causal_dag_cycling.commits_analyzed == 4
    assert diag.causal_dag_cycling.reintroduced_lines == 0
    assert diag.causal_dag_cycling.line_reintroduction_rate == 0.0


def test_true_cycling_tree_revisit_and_dual_channel_lineage(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base_sha = _init_repo(repo)

    # c1 (a1): adds line `alpha = 42`
    s1 = "def extract():\n    x = 1\n    y = 2\n    alpha = 42\n    return x + y + alpha\n"
    c1 = _commit_on(repo, base_sha, "c1", s1, "c1")

    # c2 (a1 on c1): deletes `alpha = 42`, references artifact `lgbm-v2` trained by `a2`!
    s2 = "def extract():\n    x = 1\n    y = 2\n    model = 'lgbm-v2'\n    return x + y\n"
    c2 = _commit_on(repo, c1, "c2", s2, "c2")

    # c3 (a2 on c2): re-introduces `alpha = 42` and reverts cleanly to c1's exact tree!
    c3 = _commit_on(repo, c2, "c3", s1, "c3")

    run_dir = tmp_path / "run_lineage"
    _save_run_fixture(
        run_dir,
        repo,
        run_id="run_lineage",
        agents=2,
        candidates=[
            {"candidate_id": "baseline-v0", "ts": "2026-12-01T12:00:00+00:00", "agent": "baseline", "parent_id": "main", "split": "dev", "commit_sha": base_sha, "promoted": 0},
            {"candidate_id": "c1", "ts": "2026-12-01T12:01:00+00:00", "agent": "a1", "parent_id": "baseline-v0", "split": "dev", "commit_sha": c1, "promoted": 1},
            {"candidate_id": "c2", "ts": "2026-12-01T12:02:00+00:00", "agent": "a1", "parent_id": "c1", "split": "dev", "commit_sha": c2, "promoted": 1},
            {"candidate_id": "c3", "ts": "2026-12-01T12:03:00+00:00", "agent": "a2", "parent_id": "c2", "split": "dev", "commit_sha": c3, "promoted": 1},
        ],
        artifacts=[
            {"artifact_name": "lgbm-v2", "agent": "a2"},
            {"artifact_name": "lgbm-v20", "agent": "a1"},
        ],
    )

    diag = analyze_run_diagnostics(run_dir)
    # Lineage:
    # - c1: solo a1 (git=False, art=False, combined=False)
    # - c2: a1 on c1(a1) using a2's lgbm-v2 (git=False, art=True, combined=True)
    # - c3: a2 on c2(a1) (direct_handoff=True, git=True, art=False, combined=True)
    assert diag.lineage.promoted_count == 3
    assert diag.lineage.direct_handoff_rate == pytest.approx(1 / 3, abs=1e-5)
    assert diag.lineage.git_cross_agent_rate == pytest.approx(1 / 3, abs=1e-5)
    assert diag.lineage.artifact_cross_agent_rate == pytest.approx(1 / 3, abs=1e-5)
    assert diag.lineage.combined_cross_agent_rate == pytest.approx(2 / 3, abs=1e-5)
    assert diag.lineage.cross_agent_artifact_reuse_count == 1
    assert diag.lineage.cross_agent_artifact_reuse_rate == pytest.approx(0.5, abs=1e-5)

    # Cycling: c3 re-introduces `alpha = 42` AND `return x + y + alpha` (both deleted in c2!) and revisits c1's tree!
    assert diag.causal_dag_cycling.reintroduced_lines >= 2
    assert diag.causal_dag_cycling.tree_revisit_count == 1
    assert diag.promoted_main_cycling.tree_revisit_count == 1

    # Boundary safety: lgbm-v2 does NOT match lgbm-v20.
    assert find_referenced_artifacts({"a.py": "load('lgbm-v20')"}, ["lgbm-v2", "lgbm-v20"]) == ("lgbm-v20",)


def test_solo_n1_has_zero_cross_agent_lineage_and_hard_cutover_on_missing_bundle(tmp_path: Path) -> None:
    repo = tmp_path / "repo_solo"
    base_sha = _init_repo(repo)
    c1 = _commit_on(repo, base_sha, "c1", "def extract():\n    return 99\n", "c1")

    run_dir = tmp_path / "run_solo"
    _save_run_fixture(
        run_dir,
        repo,
        run_id="run_solo",
        agents=1,
        candidates=[
            {"candidate_id": "baseline-v0", "ts": "2026-12-01T12:00:00+00:00", "agent": "baseline", "parent_id": "main", "split": "dev", "commit_sha": base_sha, "promoted": 0},
            {"candidate_id": "c1", "ts": "2026-12-01T12:01:00+00:00", "agent": "solo-1", "parent_id": "baseline-v0", "split": "dev", "commit_sha": c1, "promoted": 1},
        ],
        artifacts=[{"artifact_name": "solo-lgbm", "agent": "solo-1"}],
    )
    diag = analyze_run_diagnostics(run_dir)
    assert diag.lineage.git_cross_agent_rate == 0.0
    assert diag.lineage.artifact_cross_agent_rate == 0.0
    assert diag.lineage.combined_cross_agent_rate == 0.0

    (run_dir / "pipeline.bundle").unlink()
    with pytest.raises(MissingRunArtifactError, match="pipeline.bundle"):
        analyze_run_diagnostics(run_dir)


def test_deleted_py_file_and_baseline_tree_revisit_and_noop_commits(tmp_path: Path) -> None:
    repo = tmp_path / "repo_edge"
    base_sha = _init_repo(repo)

    # c1 adds helper.py and modifies extract.py
    _git(repo, "checkout", "-B", "c1", base_sha)
    (repo / "helper.py").write_text("def help_fn():\n    return 77\n", encoding="utf-8")
    (repo / "extract.py").write_text("def extract():\n    return 10\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "c1")
    c1 = _git(repo, "rev-parse", "HEAD")

    # c2 deletes helper.py AND reverts extract.py back to baseline-v0 -> tree_sha matches baseline-v0!
    _git(repo, "checkout", "-B", "c2", c1)
    (repo / "helper.py").unlink()
    (repo / "extract.py").write_text("def extract():\n    x = 1\n    y = 2\n    return x + y\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "c2-revert")
    c2 = _git(repo, "rev-parse", "HEAD")

    # c3 (a2) builds on a no-op candidate c2_noop (which reuses c2's commit_sha with parent_id="c2") and re-adds helper.py!
    _git(repo, "checkout", "-B", "c3", c2)
    (repo / "helper.py").write_text("def help_fn():\n    return 77\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "c3-readd")
    c3 = _git(repo, "rev-parse", "HEAD")

    run_dir = tmp_path / "run_edge"
    _save_run_fixture(
        run_dir,
        repo,
        run_id="run_edge",
        agents=2,
        candidates=[
            {"candidate_id": "baseline-v0", "ts": "2026-12-01T12:00:00+00:00", "agent": "baseline", "parent_id": "main", "split": "dev", "commit_sha": base_sha, "promoted": 0},
            {"candidate_id": "c1", "ts": "2026-12-01T12:01:00+00:00", "agent": "a1", "parent_id": "baseline-v0", "split": "dev", "commit_sha": c1, "promoted": 1},
            {"candidate_id": "c2", "ts": "2026-12-01T12:02:00+00:00", "agent": "a1", "parent_id": "c1", "split": "dev", "commit_sha": c2, "promoted": 1},
            {"candidate_id": "c2-noop", "ts": "2026-12-01T12:03:00+00:00", "agent": "a3", "parent_id": "c2", "split": "dev", "commit_sha": c2, "promoted": 1},
            {"candidate_id": "c3", "ts": "2026-12-01T12:04:00+00:00", "agent": "a2", "parent_id": "c2-noop", "split": "dev", "commit_sha": c3, "promoted": 1},
        ],
        artifacts=[],
    )

    diag = analyze_run_diagnostics(run_dir)
    # c2 reverted cleanly to baseline-v0's tree -> 1 revisit; c2-noop has identical tree_sha to c2 -> NOT a second revisit!
    assert diag.causal_dag_cycling.tree_revisit_count == 1
    assert diag.promoted_main_cycling.tree_revisit_count == 1
    # c3 re-introduced lines from deleted helper.py (def help_fn():, return 77)
    assert diag.causal_dag_cycling.reintroduced_lines >= 2
    assert diag.promoted_main_cycling.reintroduced_lines >= 2
    # c3's causal parent is c2-noop (agent a3), preserving a3 in git_ancestor_agents!
    c3_detail = next(d for d in diag.lineage.details if d.candidate_id == "c3")
    assert "a3" in c3_detail.git_ancestor_agents


def test_linear_promoted_main_diffs_vs_prev_main_and_smoke_parent_lineage(tmp_path: Path) -> None:
    repo = tmp_path / "repo_main"
    base_sha = _init_repo(repo)

    # Parallel promoted branches off baseline:
    # c1 deletes `y = 2` (y = 20); c2 keeps `y = 2` (x = 10).
    c1 = _commit_on(repo, base_sha, "c1", "def extract():\n    x = 1\n    y = 20\n    return x + y\n", "c1")
    c2 = _commit_on(repo, base_sha, "c2", "def extract():\n    x = 10\n    y = 2\n    return x + y\n", "c2")

    run_dir_par = tmp_path / "run_par_main"
    _save_run_fixture(
        run_dir_par,
        repo,
        run_id="run_par_main",
        agents=2,
        candidates=[
            {"candidate_id": "baseline-v0", "ts": "2026-12-01T12:00:00+00:00", "agent": "baseline", "parent_id": "main", "split": "dev", "commit_sha": base_sha, "promoted": 0},
            {"candidate_id": "c1", "ts": "2026-12-01T12:01:00+00:00", "agent": "a1", "parent_id": "baseline-v0", "split": "dev", "commit_sha": c1, "promoted": 1},
            {"candidate_id": "c2", "ts": "2026-12-01T12:02:00+00:00", "agent": "a2", "parent_id": "baseline-v0", "split": "dev", "commit_sha": c2, "promoted": 1},
        ],
        artifacts=[],
    )
    diag_par = analyze_run_diagnostics(run_dir_par)
    # In causal_dag: c1/c2 are disjoint branches off baseline -> 0 cycling.
    assert diag_par.causal_dag_cycling.reintroduced_lines == 0
    # In linear_promoted_main: c2 diffs vs c1 and re-adds `y = 2` (deleted by c1) -> 1 reintroduced line!
    assert diag_par.promoted_main_cycling.reintroduced_lines >= 1

    # Intermediate smoke parent s1 (a2) deletes `z = 9` -> d1 (a1, parent=s1) re-adds `z = 9`.
    pre_s = _commit_on(repo, c2, "pre_s", "def extract():\n    x = 10\n    y = 2\n    z = 9\n    return x + y\n", "pre_s")
    s1 = _commit_on(repo, pre_s, "s1", "def extract():\n    x = 10\n    y = 2\n    return x + y\n", "s1")
    d1 = _commit_on(repo, s1, "d1", "def extract():\n    x = 10\n    y = 2\n    z = 9\n    return x + y\n", "d1")

    run_dir = tmp_path / "run_smoke"
    _save_run_fixture(
        run_dir,
        repo,
        run_id="run_smoke",
        agents=2,
        candidates=[
            {"candidate_id": "baseline-v0", "ts": "2026-12-01T12:00:00+00:00", "agent": "baseline", "parent_id": "main", "split": "dev", "commit_sha": base_sha, "promoted": 0},
            {"candidate_id": "c2", "ts": "2026-12-01T12:01:00+00:00", "agent": "a2", "parent_id": "baseline-v0", "split": "dev", "commit_sha": c2, "promoted": 1},
            {"candidate_id": "pre-s", "ts": "2026-12-01T12:02:00+00:00", "agent": "a2", "parent_id": "c2", "split": "smoke", "commit_sha": pre_s, "promoted": 0},
            {"candidate_id": "s1", "ts": "2026-12-01T12:03:00+00:00", "agent": "a2", "parent_id": "pre-s", "split": "smoke", "commit_sha": s1, "promoted": 0},
            {"candidate_id": "d1", "ts": "2026-12-01T12:04:00+00:00", "agent": "a1", "parent_id": "s1", "split": "dev", "commit_sha": d1, "promoted": 1},
        ],
        artifacts=[],
    )

    diag = analyze_run_diagnostics(run_dir)
    # d1 re-adds `z = 9` deleted by smoke parent s1!
    assert diag.causal_dag_cycling.reintroduced_lines == 1
    # d1 inherits cross-agent handoff from smoke parent s1 (a2 -> a1)!
    d1_detail = next(d for d in diag.lineage.details if d.candidate_id == "d1")
    assert d1_detail.is_direct_handoff is True
    assert "a2" in d1_detail.git_ancestor_agents


def test_find_referenced_artifacts_ignores_comments_and_identifiers() -> None:
    src = (
        "# comment mentioning lgbm-v2 should be ignored\n"
        "def lgbm_v2_loader():\n"
        "    lgbm_v2 = 'unrelated'\n"
        "    return lgbm_v2\n"
    )
    assert find_referenced_artifacts({"a.py": src}, ["lgbm-v2", "lgbm_v2"]) == ()

    src_real = (
        "MODEL_NAME = 'lgbm-v2'\n"
        "PATH = f'models/lgbm-v3/weights.bin'\n"
    )
    assert find_referenced_artifacts({"a.py": src_real}, ["lgbm-v2", "lgbm-v3"]) == ("lgbm-v2", "lgbm-v3")
