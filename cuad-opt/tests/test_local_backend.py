"""Slice 6 tests: Local Docker backend specs, World/Msgboard ASGI parity, GPU lock, CLI routing."""

from __future__ import annotations

import asyncio
import importlib
import io
import json
import os
import subprocess
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import yaml
from legion.world import Agent
from services.world import DocEvalOutcome
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from local_backend.msgboard_server import (
    LocalMsgboardService,
    build_local_msgboard_asgi,
    generate_operator_token,
)
from local_backend.world_server import (
    LocalWorldService,
    build_local_world_asgi,
    rewrite_container_callback_url,
    stage_train_data_dir,
)
from scaling.launch import (
    check_local_memory_warning,
    detect_local_container_host,
    resolve_local_backend_urls,
    resolve_spec_and_task,
    validate_launch_limits,
)
from scaling.manifest import upsert_manifest_run
from scaling.report import analyze_sweep, render_report_markdown
from scaling.schemas import (
    ManifestRunEntry,
    TestTrajectory,
    TestTrajectoryPoint,
    load_run_meta,
    save_run_meta,
    save_test_trajectory,
)

CUAD_ROOT = Path(__file__).resolve().parents[1]
SWARMS_ROOT = CUAD_ROOT.parent
LEGION_ROOT = SWARMS_ROOT / "legion"


def _make_seed_bundle(tmp_path: Path) -> bytes:
    repo = tmp_path / f"seed_{len(list(tmp_path.iterdir()))}"
    repo.mkdir()
    (repo / "extract.py").write_text("VERSION = 1\n", encoding="utf-8")
    subprocess.run(["git", "init", "-b", "main", str(repo)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "test"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)
    bundle = tmp_path / f"{repo.name}.bundle"
    subprocess.run(["git", "-C", str(repo), "bundle", "create", str(bundle), "refs/heads/main"], check=True, capture_output=True)
    return bundle.read_bytes()


def _make_fake_data(data_root: Path) -> None:
    (data_root / "pdfs").mkdir(parents=True, exist_ok=True)
    (data_root / "txts").mkdir(parents=True, exist_ok=True)
    for split in ("train", "smoke", "dev", "test"):
        doc_id = f"{split}_0000"
        (data_root / "pdfs" / f"{doc_id}.pdf").write_bytes(b"%PDF-1.4\n")
        (data_root / "txts" / f"{doc_id}.txt").write_text("Governed by Delaware law.", encoding="utf-8")
        manifest = [
            {
                "doc_id": doc_id,
                "pdf_rel_path": f"pdfs/{doc_id}.pdf",
                "txt_rel_path": f"txts/{doc_id}.txt",
                "gold": {"Governing Law": ["Governed by Delaware law"]},
            }
        ]
        (data_root / f"{split}_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (data_root / "train_texts.jsonl").write_text(
        json.dumps({"doc_id": "train_0000", "text": "Governed by Delaware law."}) + "\n",
        encoding="utf-8",
    )


def _make_export_tar_bytes(export_obj: dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        raw = json.dumps(export_obj).encode("utf-8")
        info = tarfile.TarInfo(name="export.json")
        info.size = len(raw)
        tar.addfile(info, io.BytesIO(raw))
    return buf.getvalue()


# --------------------------------------------------------------------------- 1. Real Legion Docker Spec Validation
@pytest.mark.parametrize(
    ("spec_name", "agents", "expect_msgboard"),
    [
        ("spec-acc-n1-local.yaml", 1, False),
        ("spec-no-llm-local.yaml", 4, True),
        ("spec-no-llm-local.yaml", 8, True),
    ],
)
def test_real_legion_docker_spec_loads_and_passes_checks(
    spec_name: str, agents: int, expect_msgboard: bool
) -> None:
    env = {
        **os.environ,
        "OPENROUTER_API_KEY": "or-test",
        "CUAD_WORLD_URL": "http://host.docker.internal:8781",
        "LEGION_WORLD_TOKEN": "local-world-tok",
        "MSGBOARD_URL": "http://host.docker.internal:8782",
        "MSGBOARD_OPERATOR_TOKEN": generate_operator_token(),
        "RUN_NAME": f"cuad-local-n{agents}-s1",
        "AGENT_COUNT": str(agents),
        "BUDGET_USD": "2.0",
        "LOOP_UNTIL": "12h",
        "RUN_TIMEOUT_S": "45000",
        "TRIAL_HOURS": "16",
        "AGENT_MAX_TURNS": "50",
    }
    raw_doc = yaml.safe_load((CUAD_ROOT / spec_name).read_text(encoding="utf-8"))
    assert raw_doc["environment"]["backend"] == "docker"
    assert "app_name" not in raw_doc["environment"]
    assert ("message_board" in raw_doc["resources"]) is expect_msgboard
    assert raw_doc["resources"]["world"]["transport"] == "http"
    if expect_msgboard:
        assert raw_doc["resources"]["message_board"]["transport"] == "http"

    # Validate directly with Legion's Harbor Spec.load() + checks() validator when legion's venv is installed.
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
                    "assert s.environment.backend == 'docker'; "
                    "assert s.environment.app_name is None; "
                    f"assert ('message_board' in s.resources) is {expect_msgboard!r}; "
                    f"assert s.agents.count == {agents}; "
                    "s.checks()"
                ),
            ],
            env=probe_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Legion Spec.load/checks failed: {proc.stderr or proc.stdout}"


# --------------------------------------------------------------------------- 2. Local World ASGI Contract Test
async def test_local_world_asgi_contract_http_scheme_and_zero_gpu_cost(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    _make_fake_data(data_root)
    bundle_bytes = _make_seed_bundle(tmp_path)

    def _fake_eval_runner(
        *,
        repo_tar: bytes,
        docs: list[dict[str, Any]],
        clauses: list[dict[str, str]],
        eval_id: str,
        eval_token: str,
        proxy_base_url: str,
        world_base_url: str,
        extra_env: dict[str, str],
    ) -> list[DocEvalOutcome]:
        assert world_base_url.startswith("http://"), f"Expected http:// URL, got {world_base_url!r}"
        return [
            DocEvalOutcome(
                doc_id=d["doc_id"],
                predictions={"Governing Law": ["Governed by Delaware law"]},
                elapsed_s=0.12,
                error="",
            )
            for d in docs
        ]

    def _fake_train_runner(**kwargs: Any) -> dict[str, Any]:
        return {"exit_code": 0, "elapsed_s": 12.5, "stdout_tail": "trained ok", "files": ["train.py", "predict.py"]}

    def _fake_docling(doc_rel_path: str, pages: list[int] | None = None) -> dict[str, Any]:
        return {"markdown": "# Contract", "page_count": 2, "parsed_pages": pages or [1, 2], "elapsed_s": 3.5}

    def _fake_infer(run_id: str, artifact_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        return {"result": {"score": 0.91}, "elapsed_s": 1.25}

    def _fake_http_client_factory(**kw: Any) -> httpx.AsyncClient:
        def _upstream(request: httpx.Request) -> httpx.Response:
            assert "systemone" in str(request.url)
            return httpx.Response(
                200,
                json={"answers": {"q1": 0.9}, "usage": {"input_tokens": 100_000, "output_tokens": 0}},
            )

        return httpx.AsyncClient(transport=httpx.MockTransport(_upstream), **kw)

    def _stub_world_inner(world: Any) -> Starlette:
        async def _manifest(request: Any) -> JSONResponse:
            return JSONResponse({"name": world.name, "run_id": world.run_id})

        return Starlette(routes=[Route("/manifest", _manifest, methods=["GET"])])

    svc = LocalWorldService(
        state_root=tmp_path / "local_state",
        data_root=data_root,
        world_token="local-w-tok",
        admin_token="local-a-tok",
        typesafe_key="ts-key",
        clauses=[{"name": "Governing Law", "description": "Governing law"}],
        eval_runner=_fake_eval_runner,
        train_runner=_fake_train_runner,
        docling_fn=_fake_docling,
        infer_fn=_fake_infer,
        http_client_factory=_fake_http_client_factory,
        world_asgi_factory=_stub_world_inner,
        model_pricing={},
    )
    asgi = build_local_world_asgi(svc)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="http://127.0.0.1:8781") as client:
        # 1) POST /_admin/reset sets http:// public base URL (NOT https://)
        r_reset = await client.post(
            "/_admin/reset",
            params={"run_id": "local-r1", "budget_cap_usd": "10.0", "mode": "no_llm_accuracy", "min_delta_f1": "0.005"},
            headers={"X-World-Token": "local-a-tok"},
            content=bundle_bytes,
        )
        assert r_reset.status_code == 200
        assert r_reset.json()["run_id"] == "local-r1"
        assert svc._world._public_base_url == "http://127.0.0.1:8781"

        # 2) POST /_admin/eval_split succeeds and preserves http://
        r_eval = await client.post(
            "/_admin/eval_split",
            headers={"X-World-Token": "local-a-tok"},
            json={"candidate_id": "baseline-v0", "split": "dev", "patch": "", "parent_id": "main"},
        )
        assert r_eval.status_code == 200
        assert r_eval.json()["result"]["combined_f1"] == pytest.approx(1.0)
        assert svc._world._public_base_url == "http://127.0.0.1:8781"

        # 3) Metered local GPU callbacks + TypeSafe Jev proxy
        eval_tok = svc._world.mint_eval_token("c-gpu-check")
        try:
            r_doc = await client.post(
                "/_gpu/docling",
                headers={"Authorization": f"Bearer {eval_tok}"},
                json={"doc_rel_path": "pdfs/dev_0000.pdf", "doc_id": "dev_0000", "pages": [1]},
            )
            assert r_doc.status_code == 200
            assert r_doc.json()["elapsed_s"] == pytest.approx(3.5)

            r_inf = await client.post(
                "/_gpu/infer",
                headers={"Authorization": f"Bearer {eval_tok}"},
                json={"artifact_name": "clf_v1", "doc_id": "dev_0000", "payload": {"x": 1}},
            )
            assert r_inf.status_code == 200
            assert r_inf.json()["result"] == {"score": 0.91}

            r_jev = await client.post(
                "/proxy/typesafe/v1/systemone",
                headers={"Authorization": f"Bearer {eval_tok}", "X-Cuad-Doc-Id": "dev_0000"},
                json={"model": "jev-latest", "state": "contract", "questions": {"q1": {"type": "noul"}}},
            )
            assert r_jev.status_code == 200
        finally:
            svc._world.revoke_eval_token(eval_tok)

        # 4) Local GPU training job records gpu_seconds > 0 and cost_usd == 0.0
        train_res = svc._world.run_training_job(
            agent=Agent(name="agent-1"),
            artifact_name="clf_v1",
            train_script="print('ok')",
            predict_script="def predict(d, p): return {}",
            use_gpu=True,
        )
        assert train_res["ok"] is True

        # 5) GET /_admin/state verifies GPU spend == $0.00, gpu_seconds > 0, and ONLY Jev increments world_usd!
        r_state = await client.get("/_admin/state", headers={"X-World-Token": "local-a-tok"})
        assert r_state.status_code == 200
        state = r_state.json()
        budget = state["budget"]
        assert budget["gpu_seconds"] == pytest.approx(3.5 + 1.25 + 12.5, abs=0.05)
        assert budget["gpu_usd"] == 0.0
        assert budget["jev_usd"] > 0.0
        assert budget["spent_usd"] == pytest.approx(budget["jev_usd"], abs=1e-6)

        gpu_rows = [row for row in state["spend_ledger"] if row["kind"] in ("gpu_train", "gpu_infer", "gpu_docling")]
        assert {row["kind"] for row in gpu_rows} == {"gpu_train", "gpu_infer", "gpu_docling"}
        assert all(row["gpu_seconds"] > 0.0 and row["cost_usd"] == 0.0 for row in gpu_rows)

        # 6) GET /_admin/export produces valid tar.gz with export.json, events.jsonl, pipeline.bundle
        r_exp = await client.get("/_admin/export", headers={"X-World-Token": "local-a-tok"})
        assert r_exp.status_code == 200
        with tarfile.open(fileobj=io.BytesIO(r_exp.content), mode="r:gz") as tar:
            names = set(tar.getnames())
            assert {"export.json", "events.jsonl", "pipeline.bundle"}.issubset(names)

    svc.close()


# --------------------------------------------------------------------------- 3. GPU Serialization Lock Test
async def test_local_world_gpu_lock_serializes_concurrent_gpu_jobs(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    _make_fake_data(data_root)

    intervals: list[tuple[str, float, float]] = []
    intervals_lock = threading.Lock()

    def _slow_train(**kwargs: Any) -> dict[str, Any]:
        t0 = time.monotonic()
        time.sleep(0.08)
        t1 = time.monotonic()
        with intervals_lock:
            intervals.append((f"train:{kwargs['artifact_name']}", t0, t1))
        return {"exit_code": 0, "elapsed_s": round(t1 - t0, 3), "stdout_tail": "ok", "files": ["train.py"]}

    def _slow_docling(doc_rel_path: str, pages: list[int] | None = None) -> dict[str, Any]:
        t0 = time.monotonic()
        time.sleep(0.08)
        t1 = time.monotonic()
        with intervals_lock:
            intervals.append(("docling", t0, t1))
        return {"markdown": "# doc", "page_count": 1, "parsed_pages": [1], "elapsed_s": round(t1 - t0, 3)}

    def _slow_infer(run_id: str, artifact_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        t0 = time.monotonic()
        time.sleep(0.08)
        t1 = time.monotonic()
        with intervals_lock:
            intervals.append(("infer", t0, t1))
        return {"result": {"ok": True}, "elapsed_s": round(t1 - t0, 3)}

    svc = LocalWorldService(
        state_root=tmp_path / "local_state",
        data_root=data_root,
        world_token="w",
        admin_token="a",
        clauses=[{"name": "Governing Law", "description": "Law"}],
        train_runner=_slow_train,
        docling_fn=_slow_docling,
        infer_fn=_slow_infer,
        world_asgi_factory=lambda world: Starlette(),
        model_pricing={},
    )

    # A) Two concurrent GPU training jobs via ThreadPoolExecutor must NOT overlap.
    def _run_job(name: str) -> dict[str, Any]:
        return svc._world.run_training_job(
            agent=Agent(name="agent-1"),
            artifact_name=name,
            train_script="print(1)",
            use_gpu=True,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_run_job, "gpu-job-1")
        f2 = pool.submit(_run_job, "gpu-job-2")
        assert f1.result()["ok"] is True
        assert f2.result()["ok"] is True

    # B) Concurrent async /_gpu/docling and /_gpu/infer calls must ALSO NOT overlap.
    asgi = build_local_world_asgi(svc)
    eval_tok = svc._world.mint_eval_token("c-conc")
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="http://127.0.0.1:8781") as client:
            r_doc, r_inf = await asyncio.gather(
                client.post(
                    "/_gpu/docling",
                    headers={"Authorization": f"Bearer {eval_tok}"},
                    json={"doc_rel_path": "pdfs/dev_0000.pdf", "doc_id": "dev_0000"},
                ),
                client.post(
                    "/_gpu/infer",
                    headers={"Authorization": f"Bearer {eval_tok}"},
                    json={"artifact_name": "gpu-job-1", "doc_id": "dev_0000", "payload": {}},
                ),
            )
            assert r_doc.status_code == 200
            assert r_inf.status_code == 200
    finally:
        svc._world.revoke_eval_token(eval_tok)
        svc.close()

    assert len(intervals) == 4
    ordered = sorted(intervals, key=lambda x: x[1])
    for (_, _, end_a), (_, start_b, _) in zip(ordered, ordered[1:], strict=False):
        assert start_b >= end_a - 1e-4, f"Overlapping GPU intervals detected: {ordered}"


# --------------------------------------------------------------------------- 4. Local Msgboard ASGI Test
async def test_local_msgboard_asgi_reset_channels_and_messages(tmp_path: Path) -> None:
    op_token = generate_operator_token()
    svc = LocalMsgboardService(state_root=tmp_path / "local_state", operator_token=op_token)
    asgi = build_local_msgboard_asgi(svc)

    # Simulate ASGI lifespan startup/shutdown around real msgboard FastAPI app.
    svc._inner_lifespan = svc._inner.router.lifespan_context(svc._inner)
    await svc._inner_lifespan.__aenter__()
    try:
        hdrs = {"Authorization": f"Bearer {op_token}"}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="http://127.0.0.1:8782") as client:
            r_reset = await client.post("/_admin/reset", headers=hdrs, json={"run_id": "local-mb-r1", "wipe": True})
            assert r_reset.status_code == 200
            assert r_reset.json() == {"ok": True, "run_id": "local-mb-r1"}

            r_health = await client.get("/v1/health")
            assert r_health.status_code == 200

            r_ch = await client.post(
                "/v1/channels",
                headers=hdrs,
                json={"name": "experiments", "description": "local sweep", "private": False},
            )
            assert r_ch.status_code in (200, 201)
            ch_id = int(r_ch.json()["id"])

            r_msg = await client.post(
                f"/v1/channels/{ch_id}/messages",
                headers={**hdrs, "Idempotency-Key": "local-test-msg-1"},
                json={"body": "hello from local msgboard"},
            )
            assert r_msg.status_code in (200, 201), r_msg.text

            r_list = await client.get(f"/v1/channels/{ch_id}/messages", headers=hdrs)
            assert r_list.status_code == 200
            bodies = [m["body"] for m in r_list.json().get("messages", [])]
            assert "hello from local msgboard" in bodies
    finally:
        if svc._inner_lifespan is not None:
            await svc._inner_lifespan.__aexit__(None, None, None)
            svc._inner_lifespan = None
        svc.close()


# --------------------------------------------------------------------------- 5. Launcher `--backend local` Routing Test
def test_launcher_backend_local_routing_dry_run_live_and_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_mod = importlib.import_module("scripts.run")
    fake_proj = tmp_path / "cuad_proj"
    (fake_proj / "task" / "agent-no-llm" / "environment").mkdir(parents=True)
    (fake_proj / "task" / "agent-no-llm" / "environment" / "pipeline.bundle").write_bytes(b"LOCAL_BUNDLE")
    (fake_proj / "task" / "agent-no-llm" / "task.toml").write_text(
        "[environment]\ncpus = 1\nmemory_mb = 4096\n", encoding="utf-8"
    )
    for spec_name in ("spec-acc-n1-local.yaml", "spec-no-llm-local.yaml"):
        (fake_proj / spec_name).write_text((CUAD_ROOT / spec_name).read_text(encoding="utf-8"), encoding="utf-8")

    # Verify spec auto-selection & 24h limit skip on local backend.
    sp1, _, mb1 = resolve_spec_and_task(fake_proj, agents=1, backend="local")
    assert sp1.name == "spec-acc-n1-local.yaml"
    assert mb1 is False
    sp4, _, mb4 = resolve_spec_and_task(fake_proj, agents=4, backend="local")
    assert sp4.name == "spec-no-llm-local.yaml"
    assert mb4 is True

    # Local backend skips Modal's 24h cap, while still enforcing run_timeout_s > loop_until.
    validate_launch_limits(
        agents=4,
        budget_usd=2.0,
        world_budget_usd=15.0,
        loop_until="12h",
        run_timeout_s=45000,
        trial_hours=48.0,
        agent_max_turns=50,
        backend="local",
    )
    with pytest.raises(ValueError, match="strictly exceed"):
        validate_launch_limits(
            agents=4,
            budget_usd=2.0,
            world_budget_usd=15.0,
            loop_until="12h",
            run_timeout_s=43200,
            trial_hours=48.0,
            agent_max_turns=50,
            backend="local",
        )

    # RAM warning triggers for agents >= 6 when memory_mb * agents > host RAM.
    warn = check_local_memory_warning(8, fake_proj / "task" / "agent-no-llm", host_ram_mb=16384)
    assert warn is not None and "memory_mb = 2048" in warn
    assert check_local_memory_warning(4, fake_proj / "task" / "agent-no-llm", host_ram_mb=8192) is None

    monkeypatch.setattr(run_mod, "PROJECT_ROOT", fake_proj)
    monkeypatch.setattr(
        run_mod,
        "load_env",
        lambda root=None: {
            "OPENROUTER_API_KEY": "or-test",
            "CUAD_WORLD_URL": "https://stale-modal.modal.run",
            "LEGION_WORLD_TOKEN": "local-w-tok",
            "LEGION_WORLD_ADMIN_TOKEN": "local-a-tok",
            "MSGBOARD_URL": "https://stale-mb.modal.run",
            "MSGBOARD_OPERATOR_TOKEN": generate_operator_token(),
        },
    )
    monkeypatch.setattr(run_mod, "ensure_pipeline_bundle", lambda out_path, ref="HEAD": "abc123")

    # A) --backend local --agents 4 --dry-run
    captured_dry_env: dict[str, str] = {}

    def _fake_dry_sub(cmd, env=None, **kw):
        captured_dry_env.update(env or {})
        return SimpleNamespace(returncode=0, stdout="Spec OK", stderr="")

    monkeypatch.setattr(run_mod.subprocess, "run", _fake_dry_sub)
    rc_dry = run_mod.main(["--backend", "local", "--agents", "4", "--dry-run"])
    assert rc_dry == 0
    out_dry = capsys.readouterr().out
    assert "backend=local" in out_dry
    assert "spec=spec-no-llm-local.yaml" in out_dry
    assert captured_dry_env["CUAD_WORLD_URL"] == "http://host.docker.internal:8781"
    assert captured_dry_env["MSGBOARD_URL"] == "http://host.docker.internal:8782"

    # B) Live --backend local run keeps host admin HTTP on 127.0.0.1, passes host.docker.internal to Legion,
    #    and writes backend="local" into RunMeta.
    captured_live_env: dict[str, str] = {}
    seen_urls: list[str] = []

    def _fake_live_sub(cmd, cwd=None, env=None, check=False):
        captured_live_env.update(env or {})
        ld = fake_proj / ".legion" / "local-n4-s1-20261201-120000"
        ld.mkdir(parents=True)
        (ld / "run.json").write_text(
            json.dumps(
                {
                    "stop_reason": "budget",
                    "started_at": "2026-12-01T12:00:00+00:00",
                    "ended_at": "2026-12-01T13:00:00+00:00",
                    "budget": {"stop": "hard"},
                }
            ),
            encoding="utf-8",
        )
        (ld / "events.jsonl").write_text('{"ts": "2026-12-01T12:05:00+00:00", "type": "turn_ended"}\n', encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run_mod.subprocess, "run", _fake_live_sub)
    export_bytes = _make_export_tar_bytes(
        {
            "run_id": "local-n4-s1",
            "mode": "no_llm_accuracy",
            "min_delta_f1": 0.005,
            "dev_leaderboard": [],
            "budget": {"spent_usd": 0.05, "budget_cap_usd": 15.0},
        }
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen_urls.append(url)
        if url == "http://127.0.0.1:8782/_admin/reset":
            return httpx.Response(200, json={"ok": True})
        if url == "http://127.0.0.1:8782/v1/channels" and request.method == "POST":
            return httpx.Response(201, json={"id": 3})
        if url.startswith("http://127.0.0.1:8782/v1/channels") and request.method == "GET":
            return httpx.Response(200, json={"channels": [{"id": 3}]})
        if url == "http://127.0.0.1:8782/v1/invites":
            return httpx.Response(201, json={"code": "inv-local"})
        if url == "http://127.0.0.1:8782/v1/join":
            return httpx.Response(200, json={"token": "bot-local-tok"})
        if url.startswith("http://127.0.0.1:8781/_admin/reset"):
            assert request.headers.get("x-msgboard-url") == "http://127.0.0.1:8782"
            return httpx.Response(200, json={"ok": True})
        if url == "http://127.0.0.1:8781/_admin/eval_split":
            return httpx.Response(200, json={"ok": True, "result": {"candidate_id": "baseline-v0", "combined_f1": 0.5}})
        if url == "http://127.0.0.1:8781/_admin/export":
            return httpx.Response(200, content=export_bytes)
        raise AssertionError(f"Unexpected host HTTP call: {request.method} {url}")

    transport = httpx.MockTransport(_handler)
    orig_client = httpx.Client
    monkeypatch.setattr(run_mod.httpx, "Client", lambda **kw: orig_client(transport=transport, **kw))

    rc_live = run_mod.main(["--backend", "local", "--agents", "4", "--seed", "1", "--run-id", "local-n4-s1"])
    assert rc_live == 0
    assert all(u.startswith("http://127.0.0.1:") for u in seen_urls)
    assert captured_live_env["CUAD_WORLD_URL"] == "http://host.docker.internal:8781"
    assert captured_live_env["MSGBOARD_URL"] == "http://host.docker.internal:8782"

    meta = load_run_meta(fake_proj / "runs" / "local-n4-s1")
    assert meta.backend == "local"
    assert meta.spec_path == "spec-no-llm-local.yaml"


# --------------------------------------------------------------------------- 6. Helpers, Archive/Eval Auto-Detect & Mixed-Backend Report Warning
def test_container_callback_url_rewrite_and_train_staging_isolation(tmp_path: Path) -> None:
    assert rewrite_container_callback_url("http://127.0.0.1:8781", world_port=8781) == "http://host.docker.internal:8781"
    assert (
        rewrite_container_callback_url("http://localhost:8781/proxy/v1", world_port=8781)
        == "http://host.docker.internal:8781/proxy/v1"
    )
    assert (
        rewrite_container_callback_url("http://host.docker.internal:8781", world_port=8781)
        == "http://host.docker.internal:8781"
    )

    data_root = tmp_path / "data"
    _make_fake_data(data_root)
    stage = stage_train_data_dir(data_root, tmp_path / "train_stage")
    staged_files = {p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file()}
    assert staged_files == {"train_manifest.json", "train_texts.jsonl", "pdfs/train_0000.pdf"}


def test_archive_run_and_eval_test_auto_detect_local_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.test_scaling_schemas import _sample_run_meta

    arch_mod = importlib.import_module("scripts.archive_run")
    eval_mod = importlib.import_module("scripts.eval_test")

    fake_proj = tmp_path / "cuad_proj"
    run_dir = fake_proj / "runs" / "r-loc"
    run_dir.mkdir(parents=True)
    save_run_meta(run_dir / "run_meta.json", _sample_run_meta("r-loc", agents=1, seed=1).model_copy(update={"backend": "local"}))

    # Stage local_tokens.json and local artifact source file
    (fake_proj / "local_state" / "artifacts" / "r-loc" / "clf-v1").mkdir(parents=True)
    (fake_proj / "local_state" / "artifacts" / "r-loc" / "clf-v1" / "train.py").write_text("# train\n", encoding="utf-8")
    (fake_proj / "local_state" / "local_tokens.json").write_text(
        json.dumps({"LEGION_WORLD_ADMIN_TOKEN": "local-tok-file", "LEGION_WORLD_TOKEN": "w", "MSGBOARD_OPERATOR_TOKEN": "m"}),
        encoding="utf-8",
    )
    monkeypatch.delenv("LEGION_WORLD_ADMIN_TOKEN", raising=False)

    monkeypatch.setattr(arch_mod, "PROJECT_ROOT", fake_proj)
    monkeypatch.setattr(eval_mod, "PROJECT_ROOT", fake_proj)
    # Even if .env.local has stale Modal creds, local_tokens.json + 127.0.0.1 must win!
    stale_modal_env = {"CUAD_WORLD_URL": "https://modal.invalid", "LEGION_WORLD_ADMIN_TOKEN": "modal-stale"}
    monkeypatch.setattr(arch_mod, "load_env", lambda root=None, **kw: dict(stale_modal_env))
    monkeypatch.setattr(eval_mod, "load_env", lambda root=None, **kw: dict(stale_modal_env))
    monkeypatch.setattr(
        arch_mod.subprocess,
        "run",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("modal volume get must not run for local backend")),
    )

    export_bytes = _make_export_tar_bytes(
        {
            "run_id": "r-loc",
            "mode": "no_llm_accuracy",
            "min_delta_f1": 0.005,
            "dev_leaderboard": [],
            "test_leaderboard": [],
            "artifacts": [{"artifact_name": "clf-v1", "files": ["train.py", "weights.pt"]}],
            "budget": {"spent_usd": 0.0, "budget_cap_usd": 15.0},
        }
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url).startswith("http://127.0.0.1:8781/")
        assert request.headers.get("x-world-token") == "local-tok-file"
        if request.url.path == "/_admin/state":
            return httpx.Response(
                200,
                json={
                    "run_id": "r-loc",
                    "mode": "no_llm_accuracy",
                    "min_delta_f1": 0.005,
                    "budget": {"remaining_usd": 15.0},
                    "candidates": [
                        {
                            "candidate_id": "baseline-v0",
                            "split": "dev",
                            "ts": "2026-12-01T12:00:00+00:00",
                            "agent": "baseline",
                            "parent_id": "main",
                            "commit_sha": "abc123",
                            "note": "base",
                            "promoted": 0,
                            "combined_f1": 0.5,
                            "presence_f1": 0.6,
                            "span_f1": 0.4,
                        }
                    ],
                },
            )
        if request.url.path == "/_admin/export":
            return httpx.Response(200, content=export_bytes)
        raise AssertionError(f"Unexpected path: {request.url}")

    transport = httpx.MockTransport(_handler)
    orig_client = httpx.Client
    monkeypatch.setattr(arch_mod.httpx, "Client", lambda **kw: orig_client(transport=transport, **kw))
    monkeypatch.setattr(eval_mod.httpx, "Client", lambda **kw: orig_client(transport=transport, **kw))

    assert eval_mod.main(["--run-id", "r-loc", "--dry-run"]) == 0
    assert arch_mod.main(["r-loc"]) == 0
    assert (run_dir / "artifacts_src" / "clf-v1" / "train.py").read_text(encoding="utf-8") == "# train\n"


def test_scaling_report_surfaces_backend_and_warns_on_mixed_backends(tmp_path: Path) -> None:
    from tests.test_scaling_schemas import _sample_run_meta

    manifest_path = tmp_path / "scaling_manifest.json"
    bundle_bytes = _make_seed_bundle(tmp_path)

    for run_id, agents, seed, backend in (
        ("r-modal-n1-s1", 1, 1, "modal"),
        ("r-local-n4-s1", 4, 1, "local"),
    ):
        rdir = tmp_path / "runs" / run_id
        rdir.mkdir(parents=True)
        meta = _sample_run_meta(run_id, agents=agents, seed=seed).model_copy(update={"backend": backend})
        save_run_meta(rdir / "run_meta.json", meta)
        (rdir / "pipeline.bundle").write_bytes(bundle_bytes)
        (rdir / "events.jsonl").write_text("", encoding="utf-8")
        (rdir / "export.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "mode": "no_llm_accuracy",
                    "min_delta_f1": 0.005,
                    "candidates": [
                        {
                            "candidate_id": "baseline-v0",
                            "split": "dev",
                            "ts": "2026-12-01T12:01:00+00:00",
                            "agent": "baseline",
                            "parent_id": "main",
                            "commit_sha": "abc123",
                            "note": "base",
                            "promoted": 0,
                            "combined_f1": 0.5,
                        }
                    ],
                    "artifacts": [],
                    "spend_ledger": [],
                    "budget": {"spent_usd": 0.0, "budget_cap_usd": 15.0},
                }
            ),
            encoding="utf-8",
        )
        (rdir / "legion_run.json").write_text(
            json.dumps(
                {
                    "started_at": "2026-12-01T12:00:00+00:00",
                    "ended_at": "2026-12-01T13:00:00+00:00",
                    "stop_reason": "budget",
                    "pricing": {"m": [0.10, 0.40, 0.015]},
                    "tokens": {"input": 1000000, "output": 0, "cached": 0, "cache_write": 0},
                    "cost_usd": 0.10,
                }
            ),
            encoding="utf-8",
        )
        (rdir / "legion_events.jsonl").write_text(
            json.dumps({"ts": "2026-12-01T12:00:00+00:00", "type": "turn_started", "agent": "a1"})
            + "\n"
            + json.dumps(
                {
                    "ts": "2026-12-01T12:30:00+00:00",
                    "type": "turn_ended",
                    "agent": "a1",
                    "model": "m",
                    "usage": {"input": 1000000, "output": 0, "cached": 0, "cache_write": 0},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        save_test_trajectory(
            rdir / "test_trajectory.json",
            TestTrajectory(
                run_id=run_id,
                mode="no_llm_accuracy",
                min_delta_f1=0.005,
                evaluated_at="2026-12-01T13:05:00+00:00",
                test_eval_spend_usd=0.0,
                points=(
                    TestTrajectoryPoint(
                        order=0,
                        dev_candidate_id="baseline-v0",
                        test_candidate_id="test-baseline-v0",
                        dev_ts="2026-12-01T12:01:00+00:00",
                        agent="baseline",
                        parent_id="main",
                        commit_sha="abc123",
                        note="base",
                        is_baseline=True,
                        is_promoted=False,
                        is_dev_best=True,
                        dev_combined_f1=0.5,
                        dev_presence_f1=0.6,
                        dev_span_f1=0.4,
                        test_combined_f1=0.48,
                        test_presence_f1=0.58,
                        test_span_f1=0.38,
                        test_micro_presence_f1=0.58,
                        test_micro_span_f1=0.38,
                        test_hallucination_rate=0.0,
                        test_eval_cost_usd=0.0,
                        test_usd_per_1k_docs=0.0,
                        test_p50_s=0.1,
                        test_p95_s=0.2,
                        n_docs=60,
                        error_count=0,
                        cached=False,
                    ),
                ),
            ),
        )
        upsert_manifest_run(manifest_path, ManifestRunEntry(run_id=run_id, agents=agents, seed=seed))

    report = analyze_sweep(manifest_path, n_boot=20)
    assert any("mixes execution backends" in w and "local" in w and "modal" in w for w in report["preflight_warnings"])
    by_id = {r["run_id"]: r for r in report["runs"]}
    assert by_id["r-modal-n1-s1"]["backend"] == "modal"
    assert by_id["r-local-n4-s1"]["backend"] == "local"

    md = render_report_markdown(report)
    assert "| Run ID | N | Seed | Backend |" in md
    assert "`local`" in md
    assert "`modal`" in md
    assert "mixes execution backends" in md


def test_local_stack_tokens_and_worker_entry_json_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    local_stack = importlib.import_module("scripts.local_stack")

    state_root = tmp_path / "local_state"
    toks1 = local_stack.load_or_create_local_tokens(state_root, {})
    assert toks1["MSGBOARD_OPERATOR_TOKEN"].startswith("fbt_")
    assert toks1["LEGION_WORLD_TOKEN"].startswith("local-world-")
    assert toks1["LEGION_WORLD_ADMIN_TOKEN"].startswith("local-admin-")
    # Subsequent call reuses persisted tokens idempotently.
    assert local_stack.load_or_create_local_tokens(state_root, {}) == toks1
    # Explicit env override wins without mutating other keys.
    toks_ov = local_stack.load_or_create_local_tokens(state_root, {"LEGION_WORLD_TOKEN": "custom-tok"})
    assert toks_ov["LEGION_WORLD_TOKEN"] == "custom-tok"
    assert toks_ov["LEGION_WORLD_ADMIN_TOKEN"] == toks1["LEGION_WORLD_ADMIN_TOKEN"]

    # Verify worker_entry.py `train` + `infer` isolate noisy print() statements from JSON stdout.
    artifacts_root = tmp_path / "artifacts"
    train_data_root = tmp_path / "train_data"
    train_data_root.mkdir(parents=True)
    (train_data_root / "train_manifest.json").write_text("[]", encoding="utf-8")
    (train_data_root / "train_texts.jsonl").write_text("", encoding="utf-8")

    entry_script = CUAD_ROOT / "local_backend" / "worker_entry.py"
    train_proc = subprocess.run(
        [os.sys.executable, str(entry_script), "train"],
        input=json.dumps(
            {
                "run_id": "r-entry",
                "artifact_name": "art_1",
                "train_script": (
                    "import os, pathlib\n"
                    "print('noisy stdout from training')\n"
                    "assert os.environ['CUAD_DATA_DIR'].endswith('train_data')\n"
                    "pathlib.Path(os.environ['CUAD_ARTIFACT_DIR'], 'weights.txt').write_text('ok')\n"
                ),
                "predict_script": (
                    "def predict(art_dir, payload):\n"
                    "    print('noisy stdout from predict')\n"
                    "    return {'echo': payload.get('k'), 'w': (art_dir / 'weights.txt').read_text()}\n"
                ),
                "artifacts_root": str(artifacts_root),
                "train_data_root": str(train_data_root),
            }
        ),
        capture_output=True,
        text=True,
        check=True,
    )
    train_out = json.loads(train_proc.stdout)
    assert train_out["exit_code"] == 0
    assert "weights.txt" in train_out["files"]

    infer_proc = subprocess.run(
        [os.sys.executable, str(entry_script), "infer"],
        input=json.dumps(
            {
                "run_id": "r-entry",
                "artifact_name": "art_1",
                "payload": {"k": 42},
                "artifacts_root": str(artifacts_root),
            }
        ),
        capture_output=True,
        text=True,
        check=True,
    )
    infer_out = json.loads(infer_proc.stdout)
    assert infer_out["result"] == {"echo": 42, "w": "ok"}
    assert "noisy stdout from predict" in infer_proc.stderr


async def test_local_world_service_boots_with_real_legion_world_create_app(tmp_path: Path) -> None:
    """Ensure LocalWorldService boots with real `legion.world.server.create_app` on Windows & POSIX."""
    data_root = tmp_path / "data"
    _make_fake_data(data_root)
    svc = LocalWorldService(
        state_root=tmp_path / "local_state",
        data_root=data_root,
        world_token="real-world-tok",
        admin_token="real-admin-tok",
        clauses=[{"name": "Governing Law", "description": "Law"}],
        model_pricing={},
    )
    asgi = build_local_world_asgi(svc)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="http://127.0.0.1:8781") as client:
            r = await client.get("/manifest", headers={"X-World-Token": "real-world-tok"})
            assert r.status_code == 200
            body = r.json()
            assert body["name"] == "cuad-opt"
            assert any(t["name"] == "evaluate_candidate" for t in body["tools"])
    finally:
        svc.close()


def test_detect_local_container_host_uses_wsl_ip_and_respects_override(monkeypatch: pytest.MonkeyPatch) -> None:
    import scaling.launch as launch_mod

    class _FakeSock:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def connect(self, addr):
            self._addr = addr

        def getsockname(self):
            return ("172.21.217.98", 12345)

    monkeypatch.setattr(launch_mod.sys, "platform", "linux")
    monkeypatch.setattr(launch_mod.platform, "release", lambda: "6.18.58-microsoft-standard-WSL2")
    monkeypatch.setattr(launch_mod.socket, "socket", lambda *a, **kw: _FakeSock())
    assert detect_local_container_host() == "172.21.217.98"

    urls = resolve_local_backend_urls(world_port=8781, msgboard_port=8782)
    assert urls["container_world_url"] == "http://172.21.217.98:8781"
    assert urls["host_world_url"] == "http://127.0.0.1:8781"

    override_urls = resolve_local_backend_urls(container_host="host.docker.internal")
    assert override_urls["container_world_url"] == "http://host.docker.internal:8781"


def test_ensure_pipeline_bundle_normalizes_crlf_to_lf(tmp_path: Path) -> None:
    """Starter pipeline bundles must store LF text blobs even when checked out with CRLF on Windows."""
    from scripts._common import ensure_pipeline_bundle

    pipe_dir = tmp_path / "pipeline"
    (pipe_dir / "cuad_pipeline").mkdir(parents=True)
    (pipe_dir / "pyproject.toml").write_bytes(b"[project]\r\nname = 'cuad-pipeline'\r\n")
    (pipe_dir / "cuad_pipeline" / "extract.py").write_bytes(
        b'"""v0 baseline."""\r\ndef extract():\r\n    return {}\r\n'
    )
    bin_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
    (pipe_dir / "cuad_pipeline" / "asset.bin").write_bytes(bin_bytes)

    bundle = tmp_path / "pipeline.bundle"
    sha = ensure_pipeline_bundle(bundle, pipeline_dir=pipe_dir)
    assert len(sha) == 40

    clone = tmp_path / "clone"
    subprocess.run(
        ["git", "clone", "-b", "main", "-c", "core.autocrlf=false", str(bundle), str(clone)],
        check=True,
        capture_output=True,
    )

    py_blob = subprocess.run(
        ["git", "-C", str(clone), "show", "HEAD:cuad_pipeline/extract.py"],
        check=True,
        capture_output=True,
    ).stdout
    assert b"\r" not in py_blob
    assert py_blob == b'"""v0 baseline."""\ndef extract():\n    return {}\n'

    bin_blob = subprocess.run(
        ["git", "-C", str(clone), "show", "HEAD:cuad_pipeline/asset.bin"],
        check=True,
        capture_output=True,
    ).stdout
    assert bin_blob == bin_bytes

    lf_patch = (
        "diff --git a/cuad_pipeline/extract.py b/cuad_pipeline/extract.py\n"
        "--- a/cuad_pipeline/extract.py\n"
        "+++ b/cuad_pipeline/extract.py\n"
        "@@ -1,3 +1,3 @@\n"
        ' """v0 baseline."""\n'
        " def extract():\n"
        "-    return {}\n"
        '+    return {"ok": True}\n'
    )
    chk = subprocess.run(
        ["git", "-C", str(clone), "apply", "--check", "-"],
        input=lf_patch.encode("utf-8"),
        capture_output=True,
        check=False,
    )
    assert chk.returncode == 0, chk.stderr.decode("utf-8", errors="replace")


