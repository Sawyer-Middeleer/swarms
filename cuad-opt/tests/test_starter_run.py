"""Unit tests for starter/scripts/run.py: env loading, run.json copying, and dry-run/live dispatch."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

_STARTER_RUN_PATH = Path(__file__).resolve().parents[2] / "starter" / "scripts" / "run.py"
_SPEC = importlib.util.spec_from_file_location("swarms_starter_scripts_run", _STARTER_RUN_PATH)
assert _SPEC is not None and _SPEC.loader is not None
starter_run = importlib.util.module_from_spec(_SPEC)
sys.modules["swarms_starter_scripts_run"] = starter_run
_SPEC.loader.exec_module(starter_run)


def _use_fake_project(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point the launcher at an isolated fake starter project (no Modal, no real endpoints)."""
    project = tmp_path / "starter-proj"
    project.mkdir()
    (project / "spec.yaml").write_text("swarm: test\n", encoding="utf-8")
    monkeypatch.setattr(starter_run, "PROJECT_ROOT", project)
    monkeypatch.setattr(starter_run, "LOCAL_ENV", project / ".env.local")
    monkeypatch.setattr(starter_run, "SHARED_MSGBOARD_ENV", tmp_path / "infra" / ".env.msgboard")
    monkeypatch.setattr(starter_run, "LEGION_ROOT", tmp_path / "legion")
    return project


# --- _load_env() precedence -----------------------------------------------------------


def test_load_env_reads_local_then_shared_env_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _use_fake_project(monkeypatch, tmp_path)
    (project / ".env.local").write_text("KEY_LOCAL=from-local\nKEY_BOTH=from-local\n", encoding="utf-8")
    shared = starter_run.SHARED_MSGBOARD_ENV
    shared.parent.mkdir(parents=True)
    shared.write_text("KEY_SHARED=from-shared\nKEY_BOTH=from-shared\n", encoding="utf-8")

    env = starter_run._load_env()

    assert env["KEY_LOCAL"] == "from-local"
    assert env["KEY_SHARED"] == "from-shared"
    # .env.local is loaded first, so it wins over the shared msgboard env file.
    assert env["KEY_BOTH"] == "from-local"


def test_load_env_never_overwrites_already_exported_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _use_fake_project(monkeypatch, tmp_path)
    (project / ".env.local").write_text("KEY_EXPORTED=from-local\n", encoding="utf-8")
    shared = starter_run.SHARED_MSGBOARD_ENV
    shared.parent.mkdir(parents=True)
    shared.write_text("KEY_EXPORTED=from-shared\n", encoding="utf-8")
    monkeypatch.setenv("KEY_EXPORTED", "from-os-env")

    env = starter_run._load_env()

    assert env["KEY_EXPORTED"] == "from-os-env"


# --- _copy_legion_run_json() ----------------------------------------------------------


def test_copy_legion_run_json_copies_from_most_recently_modified_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _use_fake_project(monkeypatch, tmp_path)
    legion_dir = project / ".legion"
    old_dir = legion_dir / "run1-older"
    new_dir = legion_dir / "run1-newer"
    other_dir = legion_dir / "run99-other"
    for directory in (old_dir, new_dir, other_dir):
        directory.mkdir(parents=True)
    (old_dir / "run.json").write_text('{"n": 1}\n', encoding="utf-8")
    (new_dir / "run.json").write_text('{"n": 2}\n', encoding="utf-8")
    os.utime(old_dir, (1000, 1000))
    os.utime(new_dir, (2000, 2000))
    run_out = project / "runs" / "run1"
    run_out.mkdir(parents=True)

    dst = starter_run._copy_legion_run_json("run1", run_out)

    assert dst == run_out / "run.json"
    assert dst is not None and dst.read_text(encoding="utf-8") == '{"n": 2}\n'


def test_copy_legion_run_json_returns_none_when_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _use_fake_project(monkeypatch, tmp_path)
    run_out = project / "runs" / "run1"
    run_out.mkdir(parents=True)

    # No .legion directory at all.
    assert starter_run._copy_legion_run_json("run1", run_out) is None

    # .legion exists but has no matching directory.
    (project / ".legion" / "run99-other").mkdir(parents=True)
    assert starter_run._copy_legion_run_json("run1", run_out) is None

    # A matching directory exists but contains no run.json.
    (project / ".legion" / "run1-empty").mkdir()
    assert starter_run._copy_legion_run_json("run1", run_out) is None
    assert not (run_out / "run.json").exists()


# --- --dry-run ------------------------------------------------------------------------


def _stub_dry_run_subprocess(
    monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]], returncode: int = 0
) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        calls.append({"cmd": cmd, **kwargs})
        return SimpleNamespace(returncode=returncode, stdout="Spec OK: demo\n", stderr="")

    monkeypatch.setattr(starter_run.subprocess, "run", fake_run)


def test_dry_run_scrubs_virtual_env_and_populates_placeholders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _use_fake_project(monkeypatch, tmp_path)
    calls: list[dict[str, Any]] = []
    _stub_dry_run_subprocess(monkeypatch, calls)
    monkeypatch.setenv("VIRTUAL_ENV", "/some/venv")
    for key in ("OPENROUTER_API_KEY", "MSGBOARD_URL", "MSGBOARD_OPERATOR_TOKEN"):
        monkeypatch.delenv(key, raising=False)

    code = starter_run.main(["--dry-run", "--run-id", "dry1"])

    assert code == 0
    assert len(calls) == 1
    env = calls[0]["env"]
    assert "VIRTUAL_ENV" not in env
    assert env["OPENROUTER_API_KEY"] == "dry-run-placeholder"
    assert env["MSGBOARD_URL"] == "https://example.invalid"
    assert env["MSGBOARD_OPERATOR_TOKEN"] == "fbt_dryrun.placeholder"
    out = capsys.readouterr().out
    assert "Note: set OPENROUTER_API_KEY, MSGBOARD_URL, MSGBOARD_OPERATOR_TOKEN before running live." in out


def test_dry_run_keeps_exported_variables_instead_of_placeholders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _use_fake_project(monkeypatch, tmp_path)
    calls: list[dict[str, Any]] = []
    _stub_dry_run_subprocess(monkeypatch, calls)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-real-key")
    monkeypatch.setenv("MSGBOARD_URL", "https://board.test")
    monkeypatch.setenv("MSGBOARD_OPERATOR_TOKEN", "fbt_real")

    code = starter_run.main(["--dry-run", "--run-id", "dry2"])

    assert code == 0
    env = calls[0]["env"]
    assert env["OPENROUTER_API_KEY"] == "or-real-key"
    assert env["MSGBOARD_URL"] == "https://board.test"
    assert "Note: set" not in capsys.readouterr().out


def test_dry_run_propagates_subprocess_exit_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _use_fake_project(monkeypatch, tmp_path)
    calls: list[dict[str, Any]] = []
    _stub_dry_run_subprocess(monkeypatch, calls, returncode=7)

    code = starter_run.main(["--dry-run", "--run-id", "dry3"])

    assert code == 7


# --- live mode ------------------------------------------------------------------------


class _FakeResponse:
    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return {"ok": True}


def test_live_mode_exits_2_when_openrouter_api_key_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _use_fake_project(monkeypatch, tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    code = starter_run.main(["--run-id", "nokey"])

    assert code == 2
    assert "Missing required env var(s): OPENROUTER_API_KEY" in capsys.readouterr().err


def _install_live_fakes(
    monkeypatch: pytest.MonkeyPatch,
    client_kwargs: list[dict[str, Any]],
    post_calls: list[dict[str, Any]],
    subprocess_calls: list[dict[str, Any]],
    legion_returncode: int = 3,
) -> None:
    class _FakeClient:
        def __init__(self, timeout: float | None = None, follow_redirects: bool | None = None) -> None:
            client_kwargs.append({"timeout": timeout, "follow_redirects": follow_redirects})

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *exc_info: object) -> bool:
            return False

        def post(self, url: str, headers: dict[str, str] | None = None, json: Any = None) -> _FakeResponse:
            post_calls.append({"url": url, "headers": headers, "json": json})
            return _FakeResponse()

    def fake_run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None, check: bool = False) -> SimpleNamespace:
        subprocess_calls.append({"cmd": cmd, "cwd": cwd, "env": env})
        return SimpleNamespace(returncode=legion_returncode)

    monkeypatch.setattr(starter_run, "httpx", SimpleNamespace(Client=_FakeClient))
    monkeypatch.setattr(starter_run.subprocess, "run", fake_run)


def test_live_mode_resets_msgboard_copies_run_json_and_writes_meta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _use_fake_project(monkeypatch, tmp_path)
    run_id = "live1"
    legion_run_dir = project / ".legion" / run_id
    legion_run_dir.mkdir(parents=True)
    (legion_run_dir / "run.json").write_text('{"final": true}\n', encoding="utf-8")
    client_kwargs: list[dict[str, Any]] = []
    post_calls: list[dict[str, Any]] = []
    subprocess_calls: list[dict[str, Any]] = []
    _install_live_fakes(monkeypatch, client_kwargs, post_calls, subprocess_calls, legion_returncode=3)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-live")
    monkeypatch.setenv("MSGBOARD_URL", "https://board.test")
    monkeypatch.setenv("MSGBOARD_OPERATOR_TOKEN", "fbt_live")
    monkeypatch.setenv("VIRTUAL_ENV", "/some/venv")

    code = starter_run.main(
        ["--run-id", run_id, "--agents", "3", "--budget", "1.5", "--timeout", "900", "--loop-until", "20m"]
    )

    # Msgboard reset via POST /_admin/reset with redirects followed.
    assert client_kwargs == [{"timeout": 120.0, "follow_redirects": True}]
    assert len(post_calls) == 1
    assert post_calls[0]["url"] == "https://board.test/_admin/reset"
    assert post_calls[0]["headers"] == {"Authorization": "Bearer fbt_live"}
    assert post_calls[0]["json"] == {"run_id": run_id, "wipe": True}

    # Legion subprocess launched with the scrubbed, populated environment.
    assert len(subprocess_calls) == 1
    assert subprocess_calls[0]["cwd"] == project
    env = subprocess_calls[0]["env"]
    assert env is not None and "VIRTUAL_ENV" not in env
    assert env["RUN_NAME"] == run_id
    assert env["AGENT_COUNT"] == "3"
    assert env["BUDGET_USD"] == "1.5"
    assert env["RUN_TIMEOUT_S"] == "900"
    assert env["LOOP_UNTIL"] == "20m"
    cmd = subprocess_calls[0]["cmd"]
    assert cmd[:4] == ["uv", "run", "--project", str(tmp_path / "legion")]
    assert "legion.controller.localrun" in cmd
    assert str((project / "spec.yaml").resolve()) in cmd

    # run.json copied from .legion and run_meta.json written; Legion's exit code returned.
    assert code == 3
    copied = project / "runs" / run_id / "run.json"
    assert copied.read_text(encoding="utf-8") == '{"final": true}\n'
    meta = json.loads((project / "runs" / run_id / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["run_id"] == run_id
    assert meta["exit_code"] == 3
    assert meta["agents"] == 3
    assert meta["budget_usd"] == 1.5
    assert meta["legion_run_json"] == str(copied)


def test_live_mode_skip_board_reset_skips_reset_and_records_missing_run_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _use_fake_project(monkeypatch, tmp_path)
    run_id = "live2"
    client_kwargs: list[dict[str, Any]] = []
    post_calls: list[dict[str, Any]] = []
    subprocess_calls: list[dict[str, Any]] = []
    _install_live_fakes(monkeypatch, client_kwargs, post_calls, subprocess_calls, legion_returncode=0)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-live")
    monkeypatch.setenv("MSGBOARD_URL", "https://board.test")
    monkeypatch.setenv("MSGBOARD_OPERATOR_TOKEN", "fbt_live")

    code = starter_run.main(["--run-id", run_id, "--skip-board-reset"])

    # No msgboard reset client was ever constructed, and no Legion run.json existed to copy.
    assert client_kwargs == []
    assert post_calls == []
    assert code == 0
    meta = json.loads((project / "runs" / run_id / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["run_id"] == run_id
    assert meta["exit_code"] == 0
    assert meta["legion_run_json"] is None
    assert not (project / "runs" / run_id / "run.json").exists()


def test_live_mode_legion_failure_exit_code_is_returned_and_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _use_fake_project(monkeypatch, tmp_path)
    run_id = "live3"
    client_kwargs: list[dict[str, Any]] = []
    post_calls: list[dict[str, Any]] = []
    subprocess_calls: list[dict[str, Any]] = []
    _install_live_fakes(monkeypatch, client_kwargs, post_calls, subprocess_calls, legion_returncode=17)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-live")
    monkeypatch.delenv("MSGBOARD_URL", raising=False)
    monkeypatch.delenv("MSGBOARD_OPERATOR_TOKEN", raising=False)

    code = starter_run.main(["--run-id", run_id])

    assert code == 17
    meta = json.loads((project / "runs" / run_id / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["exit_code"] == 17
