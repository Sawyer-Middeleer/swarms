"""Slice 1 schema validation and hard-cutover contract tests."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import pytest

from scaling.schemas import (
    REQUIRED_RUN_FILES,
    SCHEMA_VERSION,
    ManifestRunEntry,
    MissingRunArtifactError,
    RunMeta,
    ScalingManifest,
    ScalingSchemaError,
    TestTrajectory,
    TestTrajectoryPoint,
    assert_required_run_files,
    is_baseline_candidate_id,
    load_run_meta,
    load_test_trajectory,
    save_run_meta,
    save_test_trajectory,
)


def _sample_run_meta(run_id: str = "cuad-n4-s1", agents: int = 4, seed: int = 1) -> RunMeta:
    return RunMeta(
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
        ended_at="2026-12-01T13:10:00+00:00",
        elapsed_seconds=4200.0,
        exit_code=0,
        world_spent_at_exit_usd=1.25,
        world_budget_exhausted=False,
    )


def test_run_meta_round_trip_and_strict_validation(tmp_path: Path) -> None:
    meta = _sample_run_meta()
    path = tmp_path / "run_meta.json"
    save_run_meta(path, meta)
    loaded = load_run_meta(tmp_path)
    assert loaded == meta
    assert loaded.schema_version == SCHEMA_VERSION

    bad = meta.model_dump(mode="json")
    bad["schema_version"] = 99
    with pytest.raises(ScalingSchemaError, match="schema_version"):
        RunMeta.from_dict(bad)

    bad["schema_version"] = True
    with pytest.raises(ScalingSchemaError, match="schema_version"):
        RunMeta.from_dict(bad)

    bad2 = meta.model_dump(mode="json")
    bad2["agents"] = 0
    with pytest.raises(ScalingSchemaError, match="agents"):
        RunMeta.from_dict(bad2)

    bad3 = meta.model_dump(mode="json")
    bad3["seed"] = True
    with pytest.raises(ScalingSchemaError):
        RunMeta.from_dict(bad3)

    bad4 = meta.model_dump(mode="json")
    bad4["budget_usd"] = "2.0"
    with pytest.raises(ScalingSchemaError):
        RunMeta.from_dict(bad4)


def test_test_trajectory_round_trip_and_validation(tmp_path: Path) -> None:
    pt = TestTrajectoryPoint(
        order=0,
        dev_candidate_id="baseline-v0",
        test_candidate_id="test-baseline-v0",
        dev_ts="2026-12-01T12:01:00+00:00",
        agent="baseline",
        parent_id="main",
        commit_sha="abc123",
        note="v0 baseline",
        is_baseline=True,
        is_promoted=False,
        is_dev_best=False,
        dev_combined_f1=0.5225,
        dev_presence_f1=0.68,
        dev_span_f1=0.365,
        test_combined_f1=0.457,
        test_presence_f1=0.657,
        test_span_f1=0.257,
        test_micro_presence_f1=0.64,
        test_micro_span_f1=0.25,
        test_hallucination_rate=0.0,
        test_eval_cost_usd=0.0,
        test_usd_per_1k_docs=0.0,
        test_p50_s=0.2,
        test_p95_s=0.5,
        n_docs=60,
        error_count=0,
        cached=False,
    )
    traj = TestTrajectory(
        run_id="cuad-n4-s1",
        mode="no_llm_accuracy",
        min_delta_f1=0.005,
        evaluated_at="2026-12-01T13:20:00+00:00",
        test_eval_spend_usd=0.0,
        points=(pt,),
    )
    save_test_trajectory(tmp_path / "test_trajectory.json", traj)
    assert load_test_trajectory(tmp_path) == traj

    bad = traj.model_dump(mode="json")
    bad["split"] = "dev"
    with pytest.raises(ScalingSchemaError, match="split='test'"):
        TestTrajectory.from_dict(bad)


def test_manifest_rejects_duplicate_ids_and_coordinates() -> None:
    base = {
        "schema_version": SCHEMA_VERSION,
        "sweep_id": "ord-v1",
        "model": "thinkingmachines/inkling-2-mini",
        "mode": "no_llm_accuracy",
        "min_delta_f1": 0.005,
        "target_budget_usd": 2.0,
        "world_budget_usd": 15.0,
        "runs_dir": "runs",
        "runs": [
            ManifestRunEntry(run_id="r1", agents=1, seed=1).model_dump(mode="json"),
            ManifestRunEntry(run_id="r2", agents=1, seed=1).model_dump(mode="json"),
        ],
    }
    with pytest.raises(ScalingSchemaError, match="duplicate \\(agents, seed\\)"):
        ScalingManifest.from_dict(base)

    base["runs"] = [
        ManifestRunEntry(run_id="r1", agents=1, seed=1).model_dump(mode="json"),
        ManifestRunEntry(run_id="r1", agents=4, seed=1).model_dump(mode="json"),
    ]
    with pytest.raises(ScalingSchemaError, match="duplicate run_id"):
        ScalingManifest.from_dict(base)


def test_is_baseline_candidate_id_helper() -> None:
    assert is_baseline_candidate_id("baseline-v0") is True
    assert is_baseline_candidate_id("baseline-v1") is True
    assert is_baseline_candidate_id("c1") is False
    assert is_baseline_candidate_id("") is False
    assert is_baseline_candidate_id(None) is False


def test_assert_required_run_files_hard_cutover(tmp_path: Path) -> None:
    for name in REQUIRED_RUN_FILES:
        (tmp_path / name).write_text("{}\n", encoding="utf-8")
    assert_required_run_files(tmp_path)

    (tmp_path / "legion_events.jsonl").unlink()
    with pytest.raises(MissingRunArtifactError, match="legion_events.jsonl"):
        assert_required_run_files(tmp_path)


def test_scaling_core_modules_import_without_numpy_or_matplotlib(monkeypatch) -> None:
    class _BlockPlotLibs:
        def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> None:
            if fullname.split(".")[0] in ("matplotlib", "numpy"):
                raise ImportError(f"blocked: {fullname}")
            return None

    monkeypatch.setattr(sys, "meta_path", [_BlockPlotLibs(), *sys.meta_path])
    for mod_name in [
        m
        for m in list(sys.modules)
        if m in ("matplotlib", "numpy", "scaling.schemas", "scaling.launch", "scaling.manifest")
        or m.startswith(("matplotlib.", "numpy."))
    ]:
        monkeypatch.delitem(sys.modules, mod_name, raising=False)

    for target in ("scaling.schemas", "scaling.launch", "scaling.manifest"):
        importlib.import_module(target)
    assert "numpy" not in sys.modules
    assert "matplotlib" not in sys.modules
