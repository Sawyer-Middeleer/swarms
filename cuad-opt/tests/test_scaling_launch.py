"""Slice 1 tests: Legion spec validation, launch limits, .legion prefix safety, run/archive/manifest."""

from __future__ import annotations

import importlib
import io
import json
import os
import re
import subprocess
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import yaml

from scaling.launch import (
    archive_legion_bundle,
    find_legion_run_dir,
    parse_duration_seconds,
    resolve_spec_and_task,
    snapshot_legion_dirs,
    validate_launch_limits,
)
from scaling.manifest import load_manifest, upsert_manifest_run, validate_manifest_runs
from scaling.schemas import (
    REQUIRED_RUN_FILES,
    ManifestRunEntry,
    MissingRunArtifactError,
    ScalingSchemaError,
    load_run_meta,
    save_run_meta,
)

CUAD_ROOT = Path(__file__).resolve().parents[1]
LEGION_ROOT = CUAD_ROOT.parent / "legion"


def _substitute_yaml_env(text: str, env: dict[str, str]) -> str:
    def _repl(match: re.Match[str]) -> str:
        name = match.group(1)
        default = match.group(2)
        return env.get(name, default if default is not None else "")

    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}", _repl, text)


def _make_export_tar_bytes(export_obj: dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        raw = json.dumps(export_obj).encode("utf-8")
        info = tarfile.TarInfo(name="export.json")
        info.size = len(raw)
        tar.addfile(info, io.BytesIO(raw))
    return buf.getvalue()


@pytest.mark.parametrize(
    ("spec_name", "agents", "expect_msgboard"),
    [
        ("spec-acc-n1.yaml", 1, False),
        ("spec-no-llm.yaml", 4, True),
        ("spec-no-llm.yaml", 16, True),
    ],
)
def test_real_legion_spec_loads_and_checks_across_n(
    spec_name: str, agents: int, expect_msgboard: bool
) -> None:
    env = {
        **os.environ,
        "OPENROUTER_API_KEY": "or-test",
        "CUAD_WORLD_URL": "https://world.example",
        "LEGION_WORLD_TOKEN": "world-tok",
        "MSGBOARD_URL": "https://msgboard.example",
        "MSGBOARD_OPERATOR_TOKEN": "fbt_test",
        "RUN_NAME": f"cuad-scale-n{agents}-s1",
        "AGENT_COUNT": str(agents),
        "BUDGET_USD": "2.0",
        "LOOP_UNTIL": "12h",
        "RUN_TIMEOUT_S": "45000",
        "TRIAL_HOURS": "16",
        "AGENT_MAX_TURNS": "50",
    }
    raw = (CUAD_ROOT / spec_name).read_text(encoding="utf-8")
    doc = yaml.safe_load(_substitute_yaml_env(raw, env))
    assert doc["agents"]["count"] == agents
    assert doc["limits"]["budget_usd"] == 2.0
    assert doc["limits"]["trial_hours"] == 16
    assert doc["limits"]["agent_max_turns"] == 50
    assert doc["limits"]["run_timeout_seconds"] == 45000
    assert ("message_board" in doc["resources"]) is expect_msgboard
    validate_launch_limits(
        agents=doc["agents"]["count"],
        budget_usd=doc["limits"]["budget_usd"],
        world_budget_usd=15.0,
        loop_until=doc["loop"]["while"]["until"],
        run_timeout_s=doc["limits"]["run_timeout_seconds"],
        trial_hours=doc["limits"]["trial_hours"],
        agent_max_turns=doc["limits"]["agent_max_turns"],
    )

    # Also validate through Legion's own Harbor Spec validator when legion's venv is installed.
    legion_py = (
        LEGION_ROOT / ".venv" / "Scripts" / "python.exe"
        if os.name == "nt"
        else LEGION_ROOT / ".venv" / "bin" / "python"
    )
    if legion_py.is_file():
        probe_env = {k: v for k, v in env.items() if k != "VIRTUAL_ENV"}
        proc = subprocess.run(
            [
                str(legion_py),
                "-c",
                (
                    "from pathlib import Path; from legion.harbor.spec import Spec; "
                    f"s = Spec.load(Path({str(CUAD_ROOT / spec_name)!r})); "
                    "assert s.agents.count == "
                    f"{agents}; assert s.limits.trial_hours == 16; assert s.limits.agent_max_turns == 50"
                ),
            ],
            env=probe_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Legion Spec.load failed: {proc.stderr or proc.stdout}"


def test_validate_launch_limits_guardrails() -> None:
    validate_launch_limits(
        agents=1,
        budget_usd=2.0,
        world_budget_usd=15.0,
        loop_until="12h",
        run_timeout_s=45000,
        trial_hours=16.0,
        agent_max_turns=50,
    )
    assert parse_duration_seconds("12h") == 43200.0

    with pytest.raises(ValueError, match="strictly exceed"):
        validate_launch_limits(
            agents=4,
            budget_usd=2.0,
            world_budget_usd=15.0,
            loop_until="12h",
            run_timeout_s=43200,
            trial_hours=16.0,
            agent_max_turns=50,
        )

    with pytest.raises(ValueError, match="24h"):
        validate_launch_limits(
            agents=1,
            budget_usd=2.0,
            world_budget_usd=15.0,
            loop_until="12h",
            run_timeout_s=45000,
            trial_hours=24.0,
            agent_max_turns=50,
        )

    with pytest.raises(ValueError, match="agent_max_turns"):
        validate_launch_limits(
            agents=1,
            budget_usd=2.0,
            world_budget_usd=15.0,
            loop_until="12h",
            run_timeout_s=45000,
            trial_hours=16.0,
            agent_max_turns=0,
        )


def test_resolve_spec_and_task_auto_selects_solo_vs_swarm() -> None:
    spec_n1, task_n1, has_mb_n1 = resolve_spec_and_task(CUAD_ROOT, agents=1, mode="no_llm_accuracy")
    assert spec_n1.name == "spec-acc-n1.yaml"
    assert task_n1.name == "agent-no-llm"
    assert has_mb_n1 is False

    spec_n4, task_n4, has_mb_n4 = resolve_spec_and_task(CUAD_ROOT, agents=4, mode="no_llm_accuracy")
    assert spec_n4.name == "spec-no-llm.yaml"
    assert task_n4.name == "agent-no-llm"
    assert has_mb_n4 is True


def test_archive_legion_bundle_prevents_n1_vs_n10_prefix_collision(tmp_path: Path) -> None:
    legion_root = tmp_path / ".legion"
    d_n10 = legion_root / "cuad-n10-20261201-130000"
    d_n1 = legion_root / "cuad-n1-20261201-120000"
    for d, stop in ((d_n10, "until"), (d_n1, "budget")):
        d.mkdir(parents=True)
        (d / "run.json").write_text(
            json.dumps(
                {
                    "stop_reason": stop,
                    "started_at": "2026-12-01T12:00:00+00:00",
                    "ended_at": "2026-12-01T13:00:00+00:00",
                    "budget": {"stop": "hard"},
                }
            ),
            encoding="utf-8",
        )
        (d / "events.jsonl").write_text('{"type": "turn_ended"}\n', encoding="utf-8")

    # Even though d_n10 is newer, run_id="cuad-n1" MUST match ONLY d_n1.
    out = tmp_path / "runs" / "cuad-n1"
    info = archive_legion_bundle(legion_root, "cuad-n1", out)
    assert info["legion_run_dir"] == "cuad-n1-20261201-120000"
    assert info["stop_reason"] == "budget"
    assert info["budget_stop"] == "hard"
    assert (out / "legion_run.json").is_file()
    assert (out / "legion_events.jsonl").is_file()

    # Missing events.jsonl must fail loudly (hard cutover).
    (d_n1 / "events.jsonl").unlink()
    with pytest.raises(MissingRunArtifactError, match="events.jsonl"):
        archive_legion_bundle(legion_root, "cuad-n1", tmp_path / "runs" / "cuad-n1-fail")


def test_run_py_n1_skips_msgboard_copies_legion_events_and_updates_manifest(tmp_path: Path, monkeypatch) -> None:
    run_mod = importlib.import_module("scripts.run")

    fake_proj = tmp_path / "cuad_proj"
    (fake_proj / "task" / "agent-no-llm" / "environment").mkdir(parents=True)
    (fake_proj / "task" / "agent-no-llm" / "environment" / "pipeline.bundle").write_bytes(b"SOLO_BUNDLE")
    (fake_proj / "spec-acc-n1.yaml").write_text(
        (CUAD_ROOT / "spec-acc-n1.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )

    monkeypatch.setattr(run_mod, "PROJECT_ROOT", fake_proj)
    monkeypatch.setattr(
        run_mod,
        "load_env",
        lambda root=None: {
            "OPENROUTER_API_KEY": "or-test",
            "CUAD_WORLD_URL": "https://world.test",
            "LEGION_WORLD_TOKEN": "w-tok",
            "LEGION_WORLD_ADMIN_TOKEN": "a-tok",
            # Deliberately omit MSGBOARD_URL and MSGBOARD_OPERATOR_TOKEN!
        },
    )
    monkeypatch.setattr(run_mod, "ensure_pipeline_bundle", lambda out_path, ref="HEAD": "abc123")

    def fake_subprocess(cmd, cwd=None, env=None, check=False):
        assert env["TRIAL_HOURS"] == "16.0"
        assert env["AGENT_MAX_TURNS"] == "50"
        assert env["BUDGET_USD"] == "2.0"
        ld = fake_proj / ".legion" / "solo-r1-20261201-120000"
        ld.mkdir(parents=True)
        (ld / "run.json").write_text(
            json.dumps(
                {
                    "stop_reason": "budget",
                    "started_at": "2026-12-01T12:00:00+00:00",
                    "ended_at": "2026-12-01T14:00:00+00:00",
                    "budget": {"stop": "hard"},
                }
            ),
            encoding="utf-8",
        )
        (ld / "events.jsonl").write_text('{"ts": "2026-12-01T12:05:00+00:00", "type": "turn_ended"}\n', encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run_mod.subprocess, "run", fake_subprocess)

    export_bytes = _make_export_tar_bytes(
        {
            "run_id": "solo-r1",
            "mode": "no_llm_accuracy",
            "min_delta_f1": 0.005,
            "dev_leaderboard": [],
            "budget": {"spent_usd": 0.42, "budget_cap_usd": 15.0},
        }
    )
    seen_reset_params: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.startswith("https://world.test/_admin/reset"):
            seen_reset_params.update(dict(request.url.params))
            return httpx.Response(200, json={"ok": True})
        if url == "https://world.test/_admin/eval_split":
            return httpx.Response(200, json={"ok": True, "result": {"candidate_id": "baseline-v0", "combined_f1": 0.5}})
        if url == "https://world.test/_admin/export":
            return httpx.Response(200, content=export_bytes)
        raise AssertionError(f"Unexpected HTTP call: {request.method} {url}")

    transport = httpx.MockTransport(handler)
    orig_client = httpx.Client
    monkeypatch.setattr(run_mod.httpx, "Client", lambda **kw: orig_client(transport=transport, **kw))

    manifest_path = fake_proj / "scaling_manifest.json"
    rc = run_mod.main(
        [
            "--agents",
            "1",
            "--seed",
            "2",
            "--run-id",
            "solo-r1",
            "--agent-budget",
            "2.0",
            "--world-budget",
            "15.0",
            "--manifest",
            str(manifest_path),
        ]
    )
    assert rc == 0
    assert seen_reset_params["mode"] == "no_llm_accuracy"
    assert seen_reset_params["min_delta_f1"] == "0.005"

    run_dir = fake_proj / "runs" / "solo-r1"
    assert (run_dir / "legion_run.json").is_file()
    assert (run_dir / "legion_events.jsonl").is_file()
    meta = load_run_meta(run_dir)
    assert meta.agents == 1
    assert meta.seed == 2
    assert meta.stop_reason == "budget"
    assert meta.budget_stop == "hard"
    assert meta.world_spent_at_exit_usd == 0.42
    assert meta.world_budget_exhausted is False

    manifest = load_manifest(manifest_path)
    assert len(manifest.runs) == 1
    assert manifest.runs[0] == ManifestRunEntry(run_id="solo-r1", agents=1, seed=2)


def test_archive_run_guards_active_run_id_and_copies_legion_events(tmp_path: Path, monkeypatch) -> None:
    arch_mod = importlib.import_module("scripts.archive_run")
    fake_proj = tmp_path / "cuad_proj"
    fake_proj.mkdir()
    monkeypatch.setattr(arch_mod, "PROJECT_ROOT", fake_proj)
    monkeypatch.setattr(
        arch_mod,
        "load_env",
        lambda root=None: {"CUAD_WORLD_URL": "https://world.test", "LEGION_WORLD_ADMIN_TOKEN": "a-tok"},
    )
    monkeypatch.setattr(arch_mod.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))

    active_id = "other-run"
    export_bytes = _make_export_tar_bytes(
        {
            "run_id": "target-run",
            "mode": "no_llm_accuracy",
            "min_delta_f1": 0.005,
            "dev_leaderboard": [],
            "test_leaderboard": [],
            "artifacts": [],
            "budget": {"spent_usd": 1.1, "budget_cap_usd": 15.0},
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://world.test/_admin/state":
            return httpx.Response(200, json={"run_id": active_id})
        if str(request.url) == "https://world.test/_admin/export":
            return httpx.Response(200, content=export_bytes)
        raise AssertionError(f"Unexpected call: {request.url}")

    transport = httpx.MockTransport(handler)
    orig_client = httpx.Client
    monkeypatch.setattr(arch_mod.httpx, "Client", lambda **kw: orig_client(transport=transport, **kw))

    # Mismatch must abort without creating runs/target-run.
    assert arch_mod.main(["target-run"]) == 2
    assert not (fake_proj / "runs" / "target-run").exists()

    # Matching active run succeeds and copies Legion bundle.
    active_id = "target-run"
    ld = fake_proj / ".legion" / "target-run-20261201-120000"
    ld.mkdir(parents=True)
    (ld / "run.json").write_text(json.dumps({"stop_reason": "budget", "budget": {"stop": "hard"}}), encoding="utf-8")
    (ld / "events.jsonl").write_text('{"type": "turn_ended"}\n', encoding="utf-8")
    assert arch_mod.main(["target-run"]) == 0
    assert (fake_proj / "runs" / "target-run" / "legion_events.jsonl").is_file()


def test_manifest_upsert_and_validate_runs(tmp_path: Path) -> None:
    manifest_path = tmp_path / "scaling_manifest.json"
    upsert_manifest_run(manifest_path, ManifestRunEntry(run_id="r-n1-s1", agents=1, seed=1))
    # Idempotent update of same run_id succeeds.
    upsert_manifest_run(manifest_path, ManifestRunEntry(run_id="r-n1-s1", agents=1, seed=1, notes="clean"))
    # Conflicting (agents, seed) under a different run_id fails.
    with pytest.raises(ScalingSchemaError, match="already owned"):
        upsert_manifest_run(manifest_path, ManifestRunEntry(run_id="r-n1-s1-dup", agents=1, seed=1))

    run_dir = tmp_path / "runs" / "r-n1-s1"
    run_dir.mkdir(parents=True)
    for name in REQUIRED_RUN_FILES:
        (run_dir / name).write_text("{}\n", encoding="utf-8")
    from tests.test_scaling_schemas import _sample_run_meta

    save_run_meta(run_dir / "run_meta.json", _sample_run_meta("r-n1-s1", agents=1, seed=1))
    manifest = load_manifest(manifest_path)
    validated = validate_manifest_runs(manifest, manifest_path)
    assert len(validated) == 1
    assert validated[0][2].run_id == "r-n1-s1"
    assert snapshot_legion_dirs(tmp_path / ".legion") == set()


def test_archive_run_filters_post_run_test_spend_ledger_rows(tmp_path: Path, monkeypatch) -> None:
    arch_mod = importlib.import_module("scripts.archive_run")
    from tests.test_scaling_schemas import _sample_run_meta

    fake_proj = tmp_path / "cuad_proj"
    run_dir = fake_proj / "runs" / "r-post-test"
    run_dir.mkdir(parents=True)
    save_run_meta(run_dir / "run_meta.json", _sample_run_meta("r-post-test", agents=1, seed=1))

    monkeypatch.setattr(arch_mod, "PROJECT_ROOT", fake_proj)
    monkeypatch.setattr(
        arch_mod,
        "load_env",
        lambda root=None: {"CUAD_WORLD_URL": "https://world.test", "LEGION_WORLD_ADMIN_TOKEN": "a-tok"},
    )
    monkeypatch.setattr(arch_mod.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))

    # budget.spent_usd includes $12.00 from post-run test-* rows (pushing spent >= $15.00 cap!),
    # while optimization spend_ledger rows sum to only $3.50.
    export_bytes = _make_export_tar_bytes(
        {
            "run_id": "r-post-test",
            "mode": "no_llm_accuracy",
            "min_delta_f1": 0.005,
            "candidates": [
                {"candidate_id": "c1", "split": "dev"},
                {"candidate_id": "test-c1", "split": "test"},
                {"candidate_id": "custom-test-row", "split": "test"},
            ],
            "spend_ledger": [
                {"ts": "2026-12-01T12:10:00+00:00", "eval_id": "c1", "cost_usd": 3.50},
                {"ts": "2026-12-01T13:10:00+00:00", "eval_id": "test-c1", "cost_usd": 6.00},
                {"ts": "2026-12-01T13:15:00+00:00", "eval_id": "custom-test-row", "cost_usd": 6.00},
            ],
            "dev_leaderboard": [],
            "test_leaderboard": [],
            "artifacts": [],
            "budget": {"spent_usd": 15.50, "budget_cap_usd": 15.0},
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://world.test/_admin/state":
            return httpx.Response(200, json={"run_id": "r-post-test"})
        if str(request.url) == "https://world.test/_admin/export":
            return httpx.Response(200, content=export_bytes)
        raise AssertionError(f"Unexpected call: {request.url}")

    transport = httpx.MockTransport(handler)
    orig_client = httpx.Client
    monkeypatch.setattr(arch_mod.httpx, "Client", lambda **kw: orig_client(transport=transport, **kw))

    assert arch_mod.main(["r-post-test"]) == 0
    meta = load_run_meta(run_dir)
    assert meta.world_spent_at_exit_usd == pytest.approx(3.50, abs=1e-6)
    assert meta.world_budget_exhausted is False


def test_find_legion_run_dir_does_not_fall_back_to_preexisting_dirs(tmp_path: Path) -> None:
    legion_root = tmp_path / ".legion"
    old_dir = legion_root / "cuad-n1-20261201-120000"
    old_dir.mkdir(parents=True)
    (old_dir / "run.json").write_text("{}", encoding="utf-8")

    before = snapshot_legion_dirs(legion_root)
    assert find_legion_run_dir(legion_root, "cuad-n1", before_dirs=before) is None
