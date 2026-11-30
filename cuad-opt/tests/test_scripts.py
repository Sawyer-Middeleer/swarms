"""Unit tests for script portability, --task-dir bundle selection, redirects, and sample_train syncing."""

from __future__ import annotations

import importlib
import io
import json
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx

from scripts import prepare_cuad, run_baseline


def _make_export_tar_bytes() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        data = json.dumps({"dev_leaderboard": [], "budget": {"spent_usd": 0.0, "budget_cap_usd": 5.0}}).encode("utf-8")
        info = tarfile.TarInfo(name="export.json")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_cuad_run_imports_portably_uses_task_dir_bundle_and_follows_export_redirects(
    tmp_path: Path, monkeypatch
) -> None:
    cuad_root = Path(__file__).resolve().parents[1]
    scripts_dir = str((cuad_root / "scripts").resolve())
    # Ensure scripts/ is NOT on sys.path so portable `from scripts.run_baseline import ...` is exercised.
    monkeypatch.setattr(sys, "path", [p for p in sys.path if Path(p).resolve() != Path(scripts_dir)])

    run_mod = importlib.import_module("scripts.run")
    importlib.reload(run_mod)

    fake_project = tmp_path / "cuad_proj"
    for td in ("task/agent", "task/agent-no-llm"):
        (fake_project / td / "environment").mkdir(parents=True)
    default_bundle = fake_project / "task" / "agent" / "environment" / "pipeline.bundle"
    target_bundle = fake_project / "task" / "agent-no-llm" / "environment" / "pipeline.bundle"
    default_bundle.write_bytes(b"DEFAULT_AGENT_BUNDLE")
    target_bundle.write_bytes(b"NO_LLM_TASK_BUNDLE")

    monkeypatch.setattr(run_mod, "PROJECT_ROOT", fake_project)
    monkeypatch.setattr(run_mod, "_load_env", lambda: {
        "OPENROUTER_API_KEY": "or-test",
        "MSGBOARD_URL": "https://msgboard.test",
        "MSGBOARD_OPERATOR_TOKEN": "fbt_test",
        "CUAD_WORLD_URL": "https://world.test",
        "LEGION_WORLD_TOKEN": "w-tok",
        "LEGION_WORLD_ADMIN_TOKEN": "a-tok",
    })
    monkeypatch.setattr(run_baseline, "ensure_pipeline_bundle", lambda out_path, ref="HEAD": "deadbeef")
    monkeypatch.setattr(run_mod.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))

    recorded: dict[str, Any] = {}
    export_bytes = _make_export_tar_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).startswith("https://msgboard.test/_admin/reset"):
            return httpx.Response(200, json={"ok": True})
        if str(request.url).startswith("https://world.test/_admin/reset"):
            recorded["reset_body"] = request.content
            return httpx.Response(200, json={"ok": True})
        if str(request.url) == "https://world.test/_admin/export":
            return httpx.Response(303, headers={"Location": "https://world.test/_admin/export/blob"})
        if str(request.url) == "https://world.test/_admin/export/blob":
            recorded["followed_export_redirect"] = True
            return httpx.Response(200, content=export_bytes)
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    transport = httpx.MockTransport(handler)
    orig_client = httpx.Client
    monkeypatch.setattr(run_mod.httpx, "Client", lambda **kw: orig_client(transport=transport, **kw))

    rc = run_mod.main(["--task-dir", "task/agent-no-llm", "--run-id", "test-run-1"])
    assert rc == 0
    assert recorded["reset_body"] == b"NO_LLM_TASK_BUNDLE"
    assert recorded["followed_export_redirect"] is True
    assert (fake_project / "runs" / "test-run-1" / "export.json").is_file()


def test_starter_run_reset_follows_303_redirect(tmp_path: Path, monkeypatch) -> None:
    starter_run_path = Path(__file__).resolve().parents[2] / "starter" / "scripts" / "run.py"
    spec = importlib.util.spec_from_file_location("starter_run_mod", starter_run_path)
    assert spec is not None and spec.loader is not None
    starter_run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(starter_run)

    fake_proj = tmp_path / "starter_proj"
    fake_proj.mkdir()
    spec_file = fake_proj / "spec.yaml"
    spec_file.write_text("name: starter\n", encoding="utf-8")

    monkeypatch.setattr(starter_run, "PROJECT_ROOT", fake_proj)
    monkeypatch.setattr(starter_run, "_load_env", lambda: {
        "OPENROUTER_API_KEY": "or-test",
        "MSGBOARD_URL": "https://msgboard.test",
        "MSGBOARD_OPERATOR_TOKEN": "fbt_test",
    })
    monkeypatch.setattr(starter_run.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))

    seen_redirect = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_redirect
        if str(request.url) == "https://msgboard.test/_admin/reset":
            return httpx.Response(303, headers={"Location": "https://msgboard.test/_admin/reset/done"})
        if str(request.url) == "https://msgboard.test/_admin/reset/done":
            seen_redirect = True
            return httpx.Response(200, json={"ok": True})
        raise AssertionError(f"Unexpected request: {request.url}")

    transport = httpx.MockTransport(handler)
    orig_client = httpx.Client
    monkeypatch.setattr(starter_run.httpx, "Client", lambda **kw: orig_client(transport=transport, **kw))

    rc = starter_run.main(["--run-id", "starter-r1"])
    assert rc == 0
    assert seen_redirect is True


def test_prepare_cuad_syncs_sample_train_to_all_task_dirs(tmp_path: Path) -> None:
    src = tmp_path / "data" / "sample_train"
    (src / "pdfs").mkdir(parents=True)
    (src / "pdfs" / "train_0001.pdf").write_bytes(b"%PDF-1.4")
    (src / "manifest.json").write_text('[{"doc_id": "train_0001"}]', encoding="utf-8")

    task_root = tmp_path / "task"
    for name in ("agent", "agent-no-llm", "agent-acc-n1"):
        env_dir = task_root / name / "environment"
        env_dir.mkdir(parents=True)
        (env_dir / "Dockerfile").write_text("FROM python:3.12-slim\n", encoding="utf-8")
        # Plant a stale file to confirm clean replacement.
        stale = env_dir / "sample_train" / "stale.txt"
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.write_text("stale", encoding="utf-8")

    synced = prepare_cuad.sync_sample_train(src, task_root)
    assert len(synced) == 3
    for name in ("agent", "agent-no-llm", "agent-acc-n1"):
        dst = task_root / name / "environment" / "sample_train"
        assert (dst / "pdfs" / "train_0001.pdf").is_file()
        assert (dst / "manifest.json").is_file()
        assert not (dst / "stale.txt").exists()


def test_make_report_figures_is_portable_and_import_safe(tmp_path: Path, monkeypatch) -> None:
    # Even when ROOT / "reports" / "figures" does not exist, importing must not create it or read runs/.
    from scripts import make_report_figures

    expected_root = Path(__file__).resolve().parents[1]
    assert make_report_figures.ROOT == expected_root
    assert make_report_figures.OUT == expected_root / "reports" / "figures"

    nonexistent_out = tmp_path / "missing" / "figures"
    monkeypatch.setattr(make_report_figures, "OUT", nonexistent_out)
    importlib.reload(make_report_figures)
    assert not nonexistent_out.exists()


def test_run_baseline_does_not_post_redundant_admin_msgboard(tmp_path: Path, monkeypatch) -> None:
    fake_proj = tmp_path / "cuad_proj"
    fake_proj.mkdir()
    bundle = fake_proj / "pipeline.bundle"
    bundle.write_bytes(b"BUNDLE")

    monkeypatch.setattr(run_baseline, "PROJECT_ROOT", fake_proj)
    monkeypatch.setattr(run_baseline, "ensure_pipeline_bundle", lambda out_path, ref="HEAD": "abc1234567")
    monkeypatch.setattr(run_baseline, "_load_env", lambda: {
        "CUAD_WORLD_URL": "https://world.test",
        "LEGION_WORLD_ADMIN_TOKEN": "a-tok",
        "MSGBOARD_URL": "https://msgboard.test",
        "MSGBOARD_OPERATOR_TOKEN": "fbt_op",
    })

    calls: list[tuple[str, str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append((request.method, url, dict(request.headers)))
        if url.startswith("https://msgboard.test/_admin/reset"):
            return httpx.Response(200, json={"ok": True})
        if url == "https://msgboard.test/v1/channels" and request.method == "POST":
            return httpx.Response(201, json={"id": 7})
        if url.startswith("https://msgboard.test/v1/channels") and request.method == "GET":
            return httpx.Response(200, json={"channels": [{"id": 7}]})
        if url == "https://msgboard.test/v1/invites":
            return httpx.Response(201, json={"code": "inv-1"})
        if url == "https://msgboard.test/v1/join":
            return httpx.Response(200, json={"token": "bot-tok-1"})
        if url.startswith("https://world.test/_admin/reset"):
            assert request.headers.get("x-msgboard-url") == "https://msgboard.test"
            assert request.headers.get("x-msgboard-bot-token") == "bot-tok-1"
            assert request.headers.get("x-msgboard-channel-id") == "7"
            return httpx.Response(200, json={"ok": True})
        if url == "https://world.test/_admin/msgboard":
            raise AssertionError("Redundant /_admin/msgboard POST must not be called")
        if url == "https://world.test/_admin/eval_split":
            return httpx.Response(200, json={"ok": True, "result": {
                "candidate_id": "baseline-v0",
                "combined_f1": 0.5,
                "presence_f1": 0.6,
                "span_f1": 0.4,
                "hallucination_rate": 0.0,
                "eval_cost_usd": 0.0,
                "usd_per_1k_docs": 0.0,
                "p50_s": 0.1,
                "p95_s": 0.2,
                "error_count": 0,
                "worst_clauses": [],
                "budget": {"remaining_usd": 5.0},
            }})
        raise AssertionError(f"Unexpected call: {request.method} {url}")

    transport = httpx.MockTransport(handler)
    orig_client = httpx.Client
    monkeypatch.setattr(run_baseline.httpx, "Client", lambda **kw: orig_client(transport=transport, **kw))

    rc = run_baseline.main(["--run-id", "base-r1", "--mode", "no_llm_accuracy", "--bundle-out", str(bundle)])
    assert rc == 0
    assert not any(url.endswith("/_admin/msgboard") for _, url, _ in calls)
