"""Unit tests for WorldService ASGI hardening: path validation, budget concurrency, and reset/dispatch sync."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from services import modal_app
from services.world import CuadOptWorld, DocEvalOutcome
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route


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
    for split in ("smoke", "dev", "test"):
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


class _StubWorldService:
    def __init__(
        self,
        tmp_path: Path,
        *,
        budget_cap_usd: float = 5.0,
        mode: str = "pareto",
        eval_runner: Any = None,
    ) -> None:
        self.world_token = "world-tok"
        self.admin_token = "admin-tok"
        self.openrouter_key = "or-key"
        self.typesafe_key = "ts-key"
        self._model_pricing: dict[str, tuple[float, float, float]] = {}
        self.vol_root = tmp_path / "vol_world"
        self.local_root = tmp_path / "local_world"
        self.data_root = tmp_path / "data"
        self.artifacts_root = tmp_path / "artifacts"
        self.vol_root.mkdir(parents=True, exist_ok=True)
        self.local_root.mkdir(parents=True, exist_ok=True)
        _make_fake_data(self.data_root)
        self.clauses = [{"name": "Governing Law", "description": "Governing law"}]
        self._run_id = "run-initial"
        self._budget_cap_usd = budget_cap_usd
        self._mode = mode
        self._min_delta_f1 = 0.0
        self._msgboard_cfg: dict[str, Any] = {}
        self._eval_runner = eval_runner
        self._rwlock = modal_app.AsyncRWLock()
        self._world = self._make_world(self._run_id, budget_cap_usd, mode, 0.0)
        self._inner = self._build_world_asgi(self._world)

    def _persist_to_vol(self) -> None:
        pass

    def _write_active_meta(self, *args: Any, **kwargs: Any) -> None:
        pass

    def _make_world(self, run_id: str, budget_cap_usd: float, mode: str = "pareto", min_delta_f1: float = 0.0):
        return CuadOptWorld(
            work_root=self.local_root,
            data_root=self.data_root,
            artifacts_root=self.artifacts_root,
            run_id=run_id,
            clauses=self.clauses,
            budget_cap_usd=budget_cap_usd,
            mode=mode,
            min_delta_f1=min_delta_f1,
            eval_runner=self._eval_runner,
        )

    def _build_world_asgi(self, world: CuadOptWorld):
        async def _health(request):
            return JSONResponse({"ok": True, "run_id": world.run_id})

        async def _eval_tool(request):
            body = await request.json()
            res = await asyncio.to_thread(
                world.evaluate_internal,
                patch=str(body.get("patch", "")),
                split=str(body.get("split", "smoke")),
                parent_id=str(body.get("parent_id", "main")),
                agent_name=str(body.get("agent_name", "agent-1")),
                note=str(body.get("note", "")),
                explicit_id=body.get("candidate_id"),
            )
            return JSONResponse({"ok": True, "result": res})

        return Starlette(
            routes=[
                Route("/healthz", _health, methods=["GET"]),
                Route("/tools/evaluate_candidate", _eval_tool, methods=["POST"]),
            ]
        )


def test_validate_artifact_name_and_doc_rel_path(tmp_path: Path) -> None:
    assert modal_app.validate_artifact_name("router_v1-beta") == "router_v1-beta"
    for bad_name in ("", " ", "../escape", "a/b", "a\\b", "a.b", "a\x00b", None, 123):
        with pytest.raises(ValueError):
            modal_app.validate_artifact_name(bad_name)

    data_root = tmp_path / "data"
    (data_root / "pdfs").mkdir(parents=True)
    (data_root / "pdfs" / "dev_0000.pdf").write_bytes(b"%PDF")
    assert modal_app.validate_doc_rel_path("pdfs/dev_0000.pdf", data_root) == "pdfs/dev_0000.pdf"

    for bad_rel in (
        "",
        " ",
        None,
        123,
        "/etc/passwd",
        "C:/Windows/win.ini",
        "pdfs\\dev_0000.pdf",
        "../secret.pdf",
        "pdfs/../../secret.pdf",
        ".",
        "pdfs/bad\x00.pdf",
    ):
        with pytest.raises(ValueError):
            modal_app.validate_doc_rel_path(bad_rel, data_root)

    # Also verify symlink escaping data_root is rejected when symlinks are supported.
    outside = tmp_path / "outside.pdf"
    outside.write_bytes(b"secret")
    link_path = data_root / "pdfs" / "escape.pdf"
    try:
        link_path.symlink_to(outside)
    except OSError:
        pass
    else:
        with pytest.raises(ValueError):
            modal_app.validate_doc_rel_path("pdfs/escape.pdf", data_root)

    # Direct Modal function wrappers also enforce validation before any volume/import work.
    with pytest.raises(ValueError):
        modal_app.parse_pdf_docling_gpu.local("../etc/passwd")
    with pytest.raises(ValueError):
        modal_app.infer_artifact_gpu.local("run-1", "../evil", {})


async def test_gpu_endpoints_reject_traversal_and_bad_json(tmp_path: Path) -> None:
    svc = _StubWorldService(tmp_path)
    eval_tok = svc._world.mint_eval_token("eval-1")
    called = {"docling": 0, "infer": 0}

    async def fake_docling(rel: str, pages: Any) -> dict[str, Any]:
        called["docling"] += 1
        return {"markdown": f"ok:{rel}", "page_count": 1, "parsed_pages": [1], "elapsed_s": 0.9}

    async def fake_infer(run_id: str, artifact_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        called["infer"] += 1
        return {"result": {"artifact": artifact_name, "echo": payload}, "elapsed_s": 0.45}

    asgi = modal_app.build_world_asgi(svc, docling_fn=fake_docling, infer_fn=fake_infer)
    headers = {"Authorization": f"Bearer {eval_tok}"}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="https://test") as client:
        for bad in ("../secret.pdf", "/etc/passwd", "pdfs\\a.pdf", "pdfs/a\x00b.pdf", ""):
            r = await client.post("/_gpu/docling", headers=headers, json={"doc_rel_path": bad})
            assert r.status_code == 400

        r_bad_json = await client.post(
            "/_gpu/docling",
            headers={**headers, "Content-Type": "application/json"},
            content=b"{not-json",
        )
        assert r_bad_json.status_code == 400

        for bad_art in ("../evil", "a/b", "a.b", ""):
            r = await client.post("/_gpu/infer", headers=headers, json={"artifact_name": bad_art, "payload": {}})
            assert r.status_code == 400

        r_bad_payload = await client.post(
            "/_gpu/infer",
            headers=headers,
            json={"artifact_name": "good_art", "payload": ["not", "dict"]},
        )
        assert r_bad_payload.status_code == 400
        assert called == {"docling": 0, "infer": 0}

        ok_doc = await client.post("/_gpu/docling", headers=headers, json={"doc_rel_path": "pdfs/dev_0000.pdf"})
        assert ok_doc.status_code == 200
        assert ok_doc.json()["markdown"] == "ok:pdfs/dev_0000.pdf"

        ok_inf = await client.post(
            "/_gpu/infer",
            headers=headers,
            json={"artifact_name": "good_art-1", "payload": {"k": "v"}},
        )
        assert ok_inf.status_code == 200
        assert ok_inf.json()["result"]["artifact"] == "good_art-1"
        assert called == {"docling": 1, "infer": 1}
        assert svc._world.budget_summary()["reserved_usd"] == 0.0


async def test_concurrent_proxy_and_gpu_budget_cap_enforced(tmp_path: Path) -> None:
    # Cap = $0.03 -> OPENROUTER_MIN_RESERVE_USD = $0.01 allows at most 3 concurrent calls.
    svc = _StubWorldService(tmp_path, budget_cap_usd=0.03)
    eval_tok = svc._world.mint_eval_token("eval-conc")

    in_flight = 0
    max_in_flight = 0
    total_upstream_calls = 0

    class _FakeResp:
        def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
            self._payload = payload
            self.status_code = status_code
            self.content = json.dumps(payload).encode("utf-8")
            self.headers = {"content-type": "application/json"}
            self.text = json.dumps(payload)

        def json(self) -> dict[str, Any]:
            return self._payload

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: Any) -> None:
            pass

        async def request(self, *args: Any, **kwargs: Any):
            nonlocal in_flight, max_in_flight, total_upstream_calls
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            total_upstream_calls += 1
            try:
                await asyncio.sleep(0.05)
                return _FakeResp({"usage": {"prompt_tokens": 500, "completion_tokens": 100, "cost": 0.01}})
            finally:
                in_flight -= 1

        async def post(self, *args: Any, **kwargs: Any):
            raise RuntimeError("simulated upstream failure")

    asgi = modal_app.build_world_asgi(svc, http_client_factory=_FakeClient)
    headers = {"Authorization": f"Bearer {eval_tok}"}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="https://test") as client:
        responses = await asyncio.gather(
            *[
                client.post(
                    "/proxy/v1/chat/completions",
                    headers=headers,
                    json={"model": "google/gemini-2.5-flash", "messages": [{"role": "user", "content": "hi"}]},
                )
                for _ in range(10)
            ]
        )

    codes = [r.status_code for r in responses]
    assert codes.count(200) == 3
    assert codes.count(402) == 7
    assert max_in_flight <= 3
    assert total_upstream_calls == 3
    summary = svc._world.budget_summary()
    assert summary["spent_usd"] == pytest.approx(0.03)
    assert summary["reserved_usd"] == pytest.approx(0.0)

    # Also verify upstream exception releases reservation cleanly (no leaked reserved budget).
    svc2 = _StubWorldService(tmp_path / "err", budget_cap_usd=0.05)
    tok2 = svc2._world.mint_eval_token("eval-err")
    asgi2 = modal_app.build_world_asgi(svc2, http_client_factory=_FakeClient)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi2), base_url="https://test") as client:
        with pytest.raises(RuntimeError, match="simulated upstream failure"):
            await client.post(
                "/proxy/typesafe/v1/systemone",
                headers={"Authorization": f"Bearer {tok2}"},
                json={"model": "jev-latest", "state": "hello", "questions": {}},
            )
    assert svc2._world.budget_summary()["reserved_usd"] == pytest.approx(0.0)

    # Concurrent /_gpu/docling and /_gpu/infer respect reservation caps under asyncio.gather.
    svc3 = _StubWorldService(tmp_path / "gpu_conc", budget_cap_usd=0.01)
    tok3 = svc3._world.mint_eval_token("eval-gpu")

    async def slow_docling(rel: str, pages: Any) -> dict[str, Any]:
        await asyncio.sleep(0.05)
        return {"markdown": "ok", "page_count": 1, "parsed_pages": [1], "elapsed_s": 0.9}

    async def slow_infer(run_id: str, artifact_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(0.05)
        return {"result": {}, "elapsed_s": 0.9}

    asgi3 = modal_app.build_world_asgi(svc3, docling_fn=slow_docling, infer_fn=slow_infer)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi3), base_url="https://test") as client:
        # DOCLING_MIN_RESERVE_USD = 0.005 -> at most 2 concurrent on $0.01 cap.
        doc_resps = await asyncio.gather(
            *[
                client.post(
                    "/_gpu/docling",
                    headers={"Authorization": f"Bearer {tok3}"},
                    json={"doc_rel_path": "pdfs/dev_0000.pdf"},
                )
                for _ in range(6)
            ]
        )
        assert [r.status_code for r in doc_resps].count(200) == 2
        assert [r.status_code for r in doc_resps].count(402) == 4
        assert svc3._world.budget_summary()["reserved_usd"] == pytest.approx(0.0)

        # INFER_MIN_RESERVE_USD = 0.002 -> remaining ~$0.0096 allows at most 4 concurrent.
        inf_resps = await asyncio.gather(
            *[
                client.post(
                    "/_gpu/infer",
                    headers={"Authorization": f"Bearer {tok3}"},
                    json={"artifact_name": "clf_v1", "payload": {}},
                )
                for _ in range(8)
            ]
        )
        assert [r.status_code for r in inf_resps].count(200) == 4
        assert [r.status_code for r in inf_resps].count(402) == 4
        assert svc3._world.budget_summary()["reserved_usd"] == pytest.approx(0.0)


async def test_reset_waits_for_inflight_eval_without_callback_deadlock(tmp_path: Path) -> None:
    eval_started = threading.Event()
    allow_eval_finish = threading.Event()
    observed_eval_token: dict[str, str] = {}

    def blocking_eval_runner(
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
        observed_eval_token["tok"] = eval_token
        eval_started.set()
        assert allow_eval_finish.wait(timeout=5.0), "timed out waiting for callback completion"
        return [
            DocEvalOutcome(
                doc_id=docs[0]["doc_id"],
                predictions={"Governing Law": ["Governed by Delaware law"]},
                elapsed_s=0.1,
            )
        ]

    svc = _StubWorldService(tmp_path, eval_runner=blocking_eval_runner)
    seed_bundle = _make_seed_bundle(tmp_path)
    svc._world.seed_from_bundle_bytes(seed_bundle)

    async def fake_docling(rel: str, pages: Any) -> dict[str, Any]:
        return {"markdown": "Delaware law", "page_count": 1, "parsed_pages": [1], "elapsed_s": 0.1}

    asgi = modal_app.build_world_asgi(svc, docling_fn=fake_docling)
    admin_headers = {"X-World-Token": svc.admin_token}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="https://test") as client:
        eval_task = asyncio.create_task(
            client.post(
                "/_admin/eval_split",
                headers=admin_headers,
                json={"candidate_id": "cand-old", "patch": "", "split": "smoke", "parent_id": "main"},
            )
        )
        while not eval_started.is_set():
            await asyncio.sleep(0.01)

        # Queue /_admin/reset while eval_split is in-flight; reset must wait for eval_split.
        reset_task = asyncio.create_task(
            client.post(
                "/_admin/reset",
                params={"run_id": "run-next", "budget_cap_usd": "4.0"},
                headers=admin_headers,
                content=seed_bundle,
            )
        )
        await asyncio.sleep(0.05)
        assert not reset_task.done(), "/_admin/reset mutated world before in-flight eval finished"
        assert svc._world.run_id == "run-initial"

        # Queue a normal /_admin/state reader: write-preferring RWLock holds it behind reset.
        state_task = asyncio.create_task(client.get("/_admin/state", headers=admin_headers))
        await asyncio.sleep(0.02)
        assert not state_task.done()

        # Callback carrying active eval_token MUST bypass writer_waiting and succeed without deadlocking!
        cb_resp = await client.post(
            "/_gpu/docling",
            headers={"Authorization": f"Bearer {observed_eval_token['tok']}"},
            json={"doc_rel_path": "pdfs/smoke_0000.pdf"},
        )
        assert cb_resp.status_code == 200

        # Let eval_split finish -> reset completes -> queued state_task sees the NEW run.
        allow_eval_finish.set()
        eval_resp = await eval_task
        reset_resp = await reset_task
        state_resp = await state_task

        assert eval_resp.status_code == 200
        assert eval_resp.json()["result"]["candidate_id"] == "cand-old"
        assert reset_resp.status_code == 200
        assert reset_resp.json()["run_id"] == "run-next"
        assert state_resp.status_code == 200
        assert state_resp.json()["run_id"] == "run-next"

        # Old eval_token is invalid against the reset world.
        stale_cb = await client.post(
            "/_gpu/docling",
            headers={"Authorization": f"Bearer {observed_eval_token['tok']}"},
            json={"doc_rel_path": "pdfs/smoke_0000.pdf"},
        )
        assert stale_cb.status_code == 401


async def test_failed_reset_preserves_live_world_and_inner(tmp_path: Path) -> None:
    svc = _StubWorldService(tmp_path)
    seed_bundle = _make_seed_bundle(tmp_path)
    orig_head = svc._world.seed_from_bundle_bytes(seed_bundle)
    orig_world = svc._world
    orig_inner = svc._inner

    asgi = modal_app.build_world_asgi(svc)
    admin_headers = {"X-World-Token": svc.admin_token}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="https://test") as client:
        # 1. Failed reset to a different run_id must not mutate _world, _inner, or metadata.
        with pytest.raises(subprocess.CalledProcessError):
            await client.post(
                "/_admin/reset",
                params={"run_id": "broken-run", "budget_cap_usd": "9.0", "mode": "accuracy", "min_delta_f1": "0.02"},
                headers={
                    **admin_headers,
                    "X-Msgboard-Url": "https://msgboard.test",
                    "X-Msgboard-Bot-Token": "bot-tok",
                    "X-Msgboard-Channel-Id": "7",
                },
                content=b"not-a-valid-git-bundle",
            )

        assert svc._world is orig_world
        assert svc._inner is orig_inner
        assert svc._run_id == "run-initial"
        assert svc._budget_cap_usd == 5.0
        assert svc._mode == "pareto"
        assert svc._min_delta_f1 == 0.0
        assert svc._msgboard_cfg == {}
        assert not (svc.local_root / "runs" / "broken-run").exists()

        health = await client.get("/healthz")
        state = await client.get("/_admin/state", headers=admin_headers)
        assert health.status_code == 200 and health.json()["run_id"] == "run-initial"
        assert state.status_code == 200 and state.json()["run_id"] == "run-initial"

        # 2. Failed reset targeting the SAME run_id must restore local run directory & keep serving cleanly.
        with pytest.raises(subprocess.CalledProcessError):
            await client.post(
                "/_admin/reset",
                params={"run_id": "run-initial", "budget_cap_usd": "12.0"},
                headers=admin_headers,
                content=b"still-invalid-bundle",
            )

        assert svc._world is orig_world
        assert svc._inner is orig_inner
        assert svc._world._head_sha("refs/heads/main") == orig_head
        health2 = await client.get("/healthz")
        state2 = await client.get("/_admin/state", headers=admin_headers)
        assert health2.status_code == 200 and health2.json()["run_id"] == "run-initial"
        assert state2.status_code == 200 and state2.json()["run_id"] == "run-initial"


async def test_openrouter_proxy_rejects_streaming_handles_non_json_and_bool_max_tokens(tmp_path: Path) -> None:
    pricing = {"anthropic/claude-opus-4": (3.0 / 1_000_000.0, 15.0 / 1_000_000.0, 0.75 / 1_000_000.0)}
    raw = b'{"model": "anthropic/claude-opus-4", "messages": [{"role": "user", "content": "hi"}]}'
    est_default = modal_app.estimate_openrouter_reservation(pricing, "anthropic/claude-opus-4", {}, raw)
    est_bool_true = modal_app.estimate_openrouter_reservation(
        pricing, "anthropic/claude-opus-4", {"max_tokens": True}, raw
    )
    est_bool_comp = modal_app.estimate_openrouter_reservation(
        pricing, "anthropic/claude-opus-4", {"max_completion_tokens": True, "max_tokens": 8192}, raw
    )
    est_one_tok = modal_app.estimate_openrouter_reservation(
        pricing, "anthropic/claude-opus-4", {"max_tokens": 1}, raw
    )
    assert est_bool_true == pytest.approx(est_default)
    assert est_bool_true > est_one_tok
    assert est_bool_comp > est_default

    svc = _StubWorldService(tmp_path, budget_cap_usd=1.0)
    eval_tok = svc._world.mint_eval_token("eval-stream")
    upstream_calls = 0
    next_mode = "html_200"

    class _FakeRawResp:
        def __init__(self, status_code: int, content: bytes, headers: dict[str, str]) -> None:
            self.status_code = status_code
            self.content = content
            self.headers = headers
            self.text = content.decode("utf-8", errors="replace")

        def json(self) -> Any:
            return json.loads(self.text)

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: Any) -> None:
            pass

        async def request(self, *args: Any, **kwargs: Any):
            nonlocal upstream_calls
            upstream_calls += 1
            if next_mode == "html_200":
                return _FakeRawResp(200, b"<html>oops</html>", {"content-type": "text/html"})
            if next_mode == "html_500":
                return _FakeRawResp(500, b"<html>upstream error</html>", {"content-type": "text/html"})
            sse_body = (
                b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                b'data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":50,"cost":0.02}}\n\n'
                b"data: [DONE]\n\n"
            )
            return _FakeRawResp(200, sse_body, {"content-type": "text/event-stream"})

    asgi = modal_app.build_world_asgi(svc, http_client_factory=_FakeClient)
    headers = {"Authorization": f"Bearer {eval_tok}"}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="https://test") as client:
        # 1. stream: true must be rejected with 400 before calling upstream or spending budget.
        r_stream = await client.post(
            "/proxy/v1/chat/completions",
            headers=headers,
            json={"model": "google/gemini-2.5-flash", "stream": True, "messages": []},
        )
        assert r_stream.status_code == 400
        assert upstream_calls == 0
        assert svc._world.budget_summary()["spent_usd"] == 0.0
        assert svc._world.budget_summary()["reserved_usd"] == 0.0

        # 2. Non-JSON 200 upstream response returns 502 and releases reservation.
        next_mode = "html_200"
        r_html_200 = await client.post(
            "/proxy/v1/chat/completions",
            headers=headers,
            json={"model": "google/gemini-2.5-flash", "messages": []},
        )
        assert r_html_200.status_code == 502
        assert svc._world.budget_summary()["reserved_usd"] == 0.0
        assert svc._world.budget_summary()["spent_usd"] == 0.0

        # 3. Non-JSON 500 upstream response passes through 500 safely and releases reservation.
        next_mode = "html_500"
        r_html_500 = await client.post(
            "/proxy/v1/chat/completions",
            headers=headers,
            json={"model": "google/gemini-2.5-flash", "messages": []},
        )
        assert r_html_500.status_code == 500
        assert svc._world.budget_summary()["reserved_usd"] == 0.0
        assert svc._world.budget_summary()["spent_usd"] == 0.0

        # 4. Unexpected SSE 200 upstream response still meters usage rather than $0.00.
        next_mode = "sse_200"
        r_sse = await client.post(
            "/proxy/v1/chat/completions",
            headers=headers,
            json={"model": "google/gemini-2.5-flash", "messages": []},
        )
        assert r_sse.status_code == 200
        assert svc._world.budget_summary()["spent_usd"] == pytest.approx(0.02)
        assert svc._world.budget_summary()["reserved_usd"] == 0.0


async def test_gpu_docling_rejects_invalid_pages_elements(tmp_path: Path) -> None:
    svc = _StubWorldService(tmp_path)
    eval_tok = svc._world.mint_eval_token("eval-pages")
    called = 0

    async def fake_docling(rel: str, pages: Any) -> dict[str, Any]:
        nonlocal called
        called += 1
        return {"markdown": "ok", "page_count": 3, "parsed_pages": pages or [1, 2, 3], "elapsed_s": 0.5}

    asgi = modal_app.build_world_asgi(svc, docling_fn=fake_docling)
    headers = {"Authorization": f"Bearer {eval_tok}"}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="https://test") as client:
        for bad_pages in (["bad"], [None], ["1"], [True], [False], [0], [-1], [1.5], [], "1", 1):
            r = await client.post(
                "/_gpu/docling",
                headers=headers,
                json={"doc_rel_path": "pdfs/dev_0000.pdf", "pages": bad_pages},
            )
            assert r.status_code == 400, f"expected 400 for pages={bad_pages!r}, got {r.status_code}"
        assert called == 0
        assert svc._world.budget_summary()["reserved_usd"] == 0.0

        r_ok = await client.post(
            "/_gpu/docling",
            headers=headers,
            json={"doc_rel_path": "pdfs/dev_0000.pdf", "pages": [1, 2]},
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["parsed_pages"] == [1, 2]
        assert called == 1

    for bad_direct in (["bad"], [None], ["1"], [True], [0], []):
        with pytest.raises(ValueError):
            modal_app.parse_pdf_docling_gpu.local("pdfs/dev_0000.pdf", pages=bad_direct)  # type: ignore[arg-type]


async def test_concurrent_world_resets_serialize_and_preserve_live_world_on_failure(tmp_path: Path) -> None:
    eval_started = threading.Event()
    allow_eval_finish = threading.Event()

    def blocking_eval_runner(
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
        eval_started.set()
        assert allow_eval_finish.wait(timeout=5.0), "timed out waiting for eval gate"
        return [
            DocEvalOutcome(
                doc_id=docs[0]["doc_id"],
                predictions={"Governing Law": ["Governed by Delaware law"]},
                elapsed_s=0.1,
            )
        ]

    svc = _StubWorldService(tmp_path, eval_runner=blocking_eval_runner)
    seed_bundle = _make_seed_bundle(tmp_path)
    svc._world.seed_from_bundle_bytes(seed_bundle)
    asgi = modal_app.build_world_asgi(svc)
    admin_headers = {"X-World-Token": svc.admin_token}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="https://test") as client:
        # 1. Both concurrent resets succeed (run-initial -> run-2 -> run-3).
        eval_started.clear()
        allow_eval_finish.clear()
        eval_task = asyncio.create_task(
            client.post(
                "/_admin/eval_split",
                headers=admin_headers,
                json={"candidate_id": "cand-1", "patch": "", "split": "smoke", "parent_id": "main"},
            )
        )
        while not eval_started.is_set():
            await asyncio.sleep(0.01)

        r_a = asyncio.create_task(
            client.post("/_admin/reset", params={"run_id": "run-2"}, headers=admin_headers, content=seed_bundle)
        )
        r_b = asyncio.create_task(
            client.post("/_admin/reset", params={"run_id": "run-3"}, headers=admin_headers, content=seed_bundle)
        )
        await asyncio.sleep(0.05)
        assert svc._rwlock._writers_waiting == 2

        allow_eval_finish.set()
        eval_resp, resp_a, resp_b = await asyncio.gather(eval_task, r_a, r_b)
        assert eval_resp.status_code == 200
        assert resp_a.status_code == 200 and resp_a.json()["run_id"] == "run-2"
        assert resp_b.status_code == 200 and resp_b.json()["run_id"] == "run-3"
        assert svc._world.run_id == "run-3"
        assert (await client.get("/healthz")).json()["run_id"] == "run-3"
        assert (await client.get("/_admin/state", headers=admin_headers)).json()["run_id"] == "run-3"

        # 2. First concurrent reset succeeds (run-4), second fails on new run_id (broken-run).
        eval_started.clear()
        allow_eval_finish.clear()
        eval_task_2 = asyncio.create_task(
            client.post(
                "/_admin/eval_split",
                headers=admin_headers,
                json={"candidate_id": "cand-2", "patch": "", "split": "smoke", "parent_id": "main"},
            )
        )
        while not eval_started.is_set():
            await asyncio.sleep(0.01)

        r_ok = asyncio.create_task(
            client.post("/_admin/reset", params={"run_id": "run-4"}, headers=admin_headers, content=seed_bundle)
        )
        r_bad = asyncio.create_task(
            client.post(
                "/_admin/reset",
                params={"run_id": "broken-run"},
                headers=admin_headers,
                content=b"not-a-valid-git-bundle",
            )
        )
        await asyncio.sleep(0.05)
        assert svc._rwlock._writers_waiting == 2

        allow_eval_finish.set()
        eval_resp_2, resp_ok = await asyncio.gather(eval_task_2, r_ok)
        assert eval_resp_2.status_code == 200
        assert resp_ok.status_code == 200 and resp_ok.json()["run_id"] == "run-4"
        with pytest.raises(subprocess.CalledProcessError):
            await r_bad
        assert svc._world.run_id == "run-4"
        assert (await client.get("/healthz")).json()["run_id"] == "run-4"
        assert (await client.get("/_admin/state", headers=admin_headers)).json()["run_id"] == "run-4"

        # 3. First concurrent reset succeeds (run-5), second fails targeting the SAME run_id (run-5).
        eval_started.clear()
        allow_eval_finish.clear()
        eval_task_3 = asyncio.create_task(
            client.post(
                "/_admin/eval_split",
                headers=admin_headers,
                json={"candidate_id": "cand-3", "patch": "", "split": "smoke", "parent_id": "main"},
            )
        )
        while not eval_started.is_set():
            await asyncio.sleep(0.01)

        r_ok_same = asyncio.create_task(
            client.post("/_admin/reset", params={"run_id": "run-5"}, headers=admin_headers, content=seed_bundle)
        )
        r_bad_same = asyncio.create_task(
            client.post(
                "/_admin/reset",
                params={"run_id": "run-5"},
                headers=admin_headers,
                content=b"not-a-valid-git-bundle",
            )
        )
        await asyncio.sleep(0.05)
        assert svc._rwlock._writers_waiting == 2

        allow_eval_finish.set()
        eval_resp_3, resp_ok_same = await asyncio.gather(eval_task_3, r_ok_same)
        assert eval_resp_3.status_code == 200
        assert resp_ok_same.status_code == 200 and resp_ok_same.json()["run_id"] == "run-5"
        with pytest.raises(subprocess.CalledProcessError):
            await r_bad_same
        assert svc._world.run_id == "run-5"
        assert svc._rwlock._writer_active is False
        assert svc._rwlock._writers_waiting == 0
        assert (await client.get("/healthz")).json()["run_id"] == "run-5"
        assert (await client.get("/_admin/state", headers=admin_headers)).json()["run_id"] == "run-5"


async def test_proxy_rejects_empty_200_upstream_responses_and_releases_reservation(tmp_path: Path) -> None:
    svc = _StubWorldService(tmp_path, budget_cap_usd=1.0)
    eval_tok = svc._world.mint_eval_token("eval-empty-200")
    next_status = 200

    class _EmptyResp:
        def __init__(self, status_code: int) -> None:
            self.status_code = status_code
            self.content = b""
            self.headers = {"content-type": "application/json"}
            self.text = ""

        def json(self) -> Any:
            raise json.JSONDecodeError("Expecting value", "", 0)

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: Any) -> None:
            pass

        async def request(self, *args: Any, **kwargs: Any):
            return _EmptyResp(next_status)

        async def post(self, *args: Any, **kwargs: Any):
            return _EmptyResp(next_status)

    asgi = modal_app.build_world_asgi(svc, http_client_factory=_FakeClient)
    headers = {"Authorization": f"Bearer {eval_tok}"}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="https://test") as client:
        r_or = await client.post(
            "/proxy/v1/chat/completions",
            headers=headers,
            json={"model": "google/gemini-2.5-flash", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_or.status_code == 502
        assert r_or.json()["error"]["code"] == "invalid_upstream_response"
        assert svc._world.budget_summary()["reserved_usd"] == 0.0
        assert svc._world.budget_summary()["spent_usd"] == 0.0

        r_jev = await client.post(
            "/proxy/typesafe/v1/systemone",
            headers=headers,
            json={"model": "jev-latest", "state": "hello", "questions": {}},
        )
        assert r_jev.status_code == 502
        assert r_jev.json()["error"]["code"] == "invalid_upstream_response"
        assert svc._world.budget_summary()["reserved_usd"] == 0.0
        assert svc._world.budget_summary()["spent_usd"] == 0.0

        # 204 No Content on OpenRouter proxy passes through cleanly.
        next_status = 204
        r_204 = await client.post(
            "/proxy/v1/chat/completions",
            headers=headers,
            json={"model": "google/gemini-2.5-flash", "messages": []},
        )
        assert r_204.status_code == 204
        assert svc._world.budget_summary()["reserved_usd"] == 0.0


def test_world_service_persist_and_restore_with_readonly_git_pack_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world_cls = modal_app.WorldService._get_user_cls()
    svc = world_cls.__new__(world_cls)
    svc.vol_root = tmp_path / "vol_world"
    svc.local_root = tmp_path / "local_world"
    svc._run_id = "run-pack"
    svc._sync_lock = threading.RLock()

    monkeypatch.setattr(modal_app, "world_private_vol", SimpleNamespace(commit=lambda: None, reload=lambda: None))

    run_local = svc.local_root / "runs" / "run-pack"
    pack_dir = run_local / "pipeline.git" / "objects" / "pack"
    pack_dir.mkdir(parents=True, exist_ok=True)
    pack_file = pack_dir / "pack-test.pack"
    idx_file = pack_dir / "pack-test.idx"
    pack_file.write_bytes(b"PACKv1")
    idx_file.write_bytes(b"IDXV1")
    os.chmod(pack_file, 0o444)
    os.chmod(idx_file, 0o444)

    # Persisting twice must overwrite read-only pack files in vol_root without PermissionError.
    svc._persist_to_vol()
    os.chmod(pack_file, 0o644)
    pack_file.write_bytes(b"PACKv2")
    os.chmod(pack_file, 0o444)
    svc._persist_to_vol()

    vol_pack = svc.vol_root / "runs" / "run-pack" / "pipeline.git" / "objects" / "pack" / "pack-test.pack"
    assert vol_pack.read_bytes() == b"PACKv2"

    # Restoring over existing local_root containing read-only pack files must also succeed cleanly.
    svc._restore_local()
    assert pack_file.read_bytes() == b"PACKv2"

    # Clear read-only attributes so tmp_path cleanup succeeds cleanly on all platforms.
    for p in (svc.local_root, svc.vol_root):
        for child in p.rglob("*"):
            if child.is_file():
                os.chmod(child, 0o700)


def test_http_app_has_zero_top_level_modal_import() -> None:
    import ast

    http_app_path = Path(__file__).resolve().parents[1] / "services" / "http_app.py"
    tree = ast.parse(http_app_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert all(alias.name != "modal" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "modal"


async def test_http_app_validation_allowlist_and_removed_msgboard(tmp_path: Path) -> None:
    svc = _StubWorldService(tmp_path, budget_cap_usd=1.0)
    eval_tok = svc._world.mint_eval_token("eval-allowlist")
    seed_bundle = _make_seed_bundle(tmp_path)
    svc._world.seed_from_bundle_bytes(seed_bundle)

    asgi = modal_app.build_world_asgi(svc)
    admin_hdrs = {"X-World-Token": svc.admin_token}
    eval_hdrs = {"Authorization": f"Bearer {eval_tok}"}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="https://test") as client:
        # Invalid mode on /_admin/reset returns 400.
        r_bad_mode = await client.post(
            "/_admin/reset",
            params={"run_id": "bad-mode-run", "mode": "bogus_mode"},
            headers=admin_hdrs,
            content=seed_bundle,
        )
        assert r_bad_mode.status_code == 400
        assert "invalid mode" in r_bad_mode.json()["error"]

        # Removed /_admin/msgboard returns 404.
        r_mb = await client.post(
            "/_admin/msgboard",
            headers=admin_hdrs,
            json={"url": "https://mb.test", "bot_token": "tok", "channel_id": 1},
        )
        assert r_mb.status_code == 404

        # Non-allowlisted /proxy/v1/* subpaths return 404.
        for bad_sub in ("/proxy/v1/models", "/proxy/v1/auth/key"):
            r_get = await client.get(bad_sub, headers=eval_hdrs)
            r_post = await client.post(bad_sub, headers=eval_hdrs, json={})
            assert r_get.status_code == 404
            assert r_post.status_code == 404

        # Non-POST on allowlisted /proxy/v1/chat/completions returns 405 with Allow: POST.
        for bad_method in ("GET", "DELETE"):
            r_meth = await client.request(bad_method, "/proxy/v1/chat/completions", headers=eval_hdrs)
            assert r_meth.status_code == 405
            assert r_meth.headers.get("allow") == "POST"

        # /_gpu/docling rejects non-pdfs paths (private_data/, world/, bare pdfs).
        for non_pdf in ("private_data/dev_manifest.json", "world/world.db", "pdfs"):
            r_doc = await client.post("/_gpu/docling", headers=eval_hdrs, json={"doc_rel_path": non_pdf})
            assert r_doc.status_code == 400


def test_make_eval_runner_handles_starmap_exceptions_with_return_exceptions(monkeypatch: pytest.MonkeyPatch) -> None:
    world_cls = modal_app.WorldService._get_user_cls()
    svc = world_cls.__new__(world_cls)
    svc._run_id = "r-starmap"

    captured_kwargs: dict[str, Any] = {}

    class _FakeFn:
        def starmap(self, call_args: list[Any], **kwargs: Any):
            captured_kwargs.update(kwargs)
            assert len(call_args) == 2
            return iter(
                [
                    {"doc_id": "d1", "predictions": {"Governing Law": ["NY"]}, "elapsed_s": 0.4, "error": ""},
                    RuntimeError("worker OOM"),
                ]
            )

    monkeypatch.setattr(modal_app.modal.Function, "from_name", staticmethod(lambda app, name: _FakeFn()))
    runner = svc._make_eval_runner()
    outcomes = runner(
        repo_tar=b"tar",
        docs=[{"doc_id": "d1", "pdf_rel_path": "pdfs/d1.pdf"}, {"doc_id": "d2", "pdf_rel_path": "pdfs/d2.pdf"}],
        clauses=[{"name": "Governing Law", "description": "Law"}],
        eval_id="ev-1",
        eval_token="tok-1",
        proxy_base_url="https://w/proxy/v1",
        world_base_url="https://w",
        extra_env={},
    )
    assert captured_kwargs.get("return_exceptions") is True
    assert captured_kwargs.get("order_outputs") is True
    assert len(outcomes) == 2
    assert outcomes[0].doc_id == "d1" and outcomes[0].error == "" and outcomes[0].predictions == {"Governing Law": ["NY"]}
    assert outcomes[1].doc_id == "d2"
    assert "RuntimeError: worker OOM" in outcomes[1].error
    assert outcomes[1].predictions == {"Governing Law": []}


def test_run_training_impl_cleans_dirty_art_dir_on_failure_and_sets_train_env(tmp_path: Path) -> None:
    artifacts_root = tmp_path / "artifacts"
    train_data_root = tmp_path / "train_data"
    train_data_root.mkdir(parents=True)
    commits = 0

    def fake_commit() -> None:
        nonlocal commits
        commits += 1

    fail_res = modal_app._run_training_impl(
        "run-1",
        "bad-art",
        "import pathlib; pathlib.Path('partial.bin').write_text('dirty'); raise SystemExit(1)",
        "def predict(d, p): return {}",
        artifacts_root=artifacts_root,
        train_data_root=train_data_root,
        reload_fn=lambda: None,
        commit_fn=fake_commit,
    )
    assert fail_res["exit_code"] == 1
    assert fail_res["files"] == []
    assert commits == 0
    assert not (artifacts_root / "run-1" / "bad-art").exists()

    ok_res = modal_app._run_training_impl(
        "run-1",
        "good-art",
        (
            "import json, os, pathlib\n"
            "info = {\n"
            "  'data_dir': os.environ['CUAD_DATA_DIR'],\n"
            "  'manifest': os.environ['CUAD_TRAIN_MANIFEST'],\n"
            "  'texts': os.environ['CUAD_TRAIN_TEXTS'],\n"
            "}\n"
            "pathlib.Path('env.json').write_text(json.dumps(info))\n"
        ),
        "def predict(d, p): return {'ok': True}",
        artifacts_root=artifacts_root,
        train_data_root=train_data_root,
        reload_fn=lambda: None,
        commit_fn=fake_commit,
    )
    assert ok_res["exit_code"] == 0
    assert commits == 1
    assert "env.json" in ok_res["files"]
    env_info = json.loads((artifacts_root / "run-1" / "good-art" / "env.json").read_text(encoding="utf-8"))
    assert env_info["data_dir"] == str(train_data_root)
    assert env_info["manifest"] == str(train_data_root / "train_manifest.json")
    assert env_info["texts"] == str(train_data_root / "train_texts.jsonl")


def test_eval_doc_worker_cleans_sys_path_and_modules_on_exception(tmp_path: Path) -> None:
    import io
    import sys
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, content in {
            "cuad_pipeline/__init__.py": b"",
            "cuad_pipeline/contract.py": (
                b"class ClauseSpec:\n    def __init__(self, name, description=''):\n        self.name = name\n"
                b"class RuntimeContext:\n    def __init__(self, **kw):\n        pass\n"
            ),
            "cuad_pipeline/extract.py": b"def extract(pdf_path, clauses, ctx):\n    raise RuntimeError('boom')\n",
        }.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))

    vol_root = tmp_path / "vol"
    (vol_root / "pdfs").mkdir(parents=True)
    (vol_root / "pdfs" / "doc1.pdf").write_bytes(b"%PDF-1.4")
    before_path = list(sys.path)

    out = modal_app.eval_doc_worker.local(
        buf.getvalue(),
        "pdfs/doc1.pdf",
        "doc1",
        [{"name": "Governing Law", "description": ""}],
        "run-1",
        "https://proxy",
        "https://world",
        "tok",
        {},
        vol_root=vol_root,
    )
    assert "RuntimeError: boom" in out["error"]
    assert sys.path == before_path
    assert not any(m == "cuad_pipeline" or m.startswith("cuad_pipeline.") for m in sys.modules)


def test_docling_parser_and_artifact_infer_caching_and_conditional_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import types

    import pymupdf as fitz

    # Create a tiny valid PDF.
    vol_root = tmp_path / "vol"
    (vol_root / "pdfs").mkdir(parents=True)
    pdf_file = vol_root / "pdfs" / "d1.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(str(pdf_file))
    doc.close()

    hf_cache_dir = tmp_path / "hf_cache"
    hf_cache_dir.mkdir(parents=True)
    hf_commits = 0
    hf_reloads = 0
    converter_inits = 0

    class _FakeDoc:
        def export_to_markdown(self) -> str:
            return "# Parsed Contract"

    class _FakeConverter:
        def __init__(self) -> None:
            nonlocal converter_inits
            converter_inits += 1

        def convert(self, path: str) -> Any:
            # First call simulates writing model weights into hf_cache; second call leaves cache unchanged.
            marker = hf_cache_dir / "model.bin"
            if not marker.exists():
                marker.write_bytes(b"weights-v1")
            return SimpleNamespace(document=_FakeDoc())

    fake_docling = types.ModuleType("docling")
    fake_dc = types.ModuleType("docling.document_converter")
    fake_dc.DocumentConverter = _FakeConverter  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "docling", fake_docling)
    monkeypatch.setitem(sys.modules, "docling.document_converter", fake_dc)

    monkeypatch.setattr(
        modal_app,
        "hf_cache_vol",
        SimpleNamespace(
            reload=lambda: _inc_hf_reload(),
            commit=lambda: _inc_hf_commit(),
        ),
    )
    monkeypatch.setattr(modal_app, "pdfs_vol", SimpleNamespace(reload=lambda: None))
    monkeypatch.setattr(modal_app.modal, "is_local", lambda: False)

    def _inc_hf_reload() -> None:
        nonlocal hf_reloads
        hf_reloads += 1

    def _inc_hf_commit() -> None:
        nonlocal hf_commits
        hf_commits += 1

    parser_cls = modal_app.DoclingParser._get_user_cls()
    parser = parser_cls()
    parser._pdfs_root = vol_root
    parser._hf_cache_root = hf_cache_dir
    parser.startup()
    assert converter_inits == 1
    assert hf_reloads == 1
    assert hf_commits == 0

    # First parse populates hf_cache -> commits once; reuses cached converter.
    r1 = parser.parse("pdfs/d1.pdf")
    assert r1["markdown"] == "# Parsed Contract"
    assert converter_inits == 1
    assert hf_commits == 1

    # Second parse leaves hf_cache unchanged -> zero additional commit!
    r2 = parser.parse("pdfs/d1.pdf")
    assert r2["markdown"] == "# Parsed Contract"
    assert converter_inits == 1
    assert hf_commits == 1

    # ArtifactInfer caches imported predict.py module across calls when mtime is unchanged.
    art_root = tmp_path / "artifacts"
    art_dir = art_root / "run-1" / "clf_v1"
    art_dir.mkdir(parents=True)
    predict_py = art_dir / "predict.py"
    predict_py.write_text(
        "LOADS = 0\n"
        "def predict(artifact_dir, payload):\n"
        "    global LOADS\n"
        "    LOADS += 1\n"
        "    return {'calls': LOADS, 'echo': payload}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(modal_app, "artifacts_vol", SimpleNamespace(reload=lambda: None))
    infer_cls = modal_app.ArtifactInfer._get_user_cls()
    infer_obj = infer_cls()
    infer_obj._artifacts_root = art_root
    infer_obj.startup()

    res_a = infer_obj.infer("run-1", "clf_v1", {"x": 1})
    res_b = infer_obj.infer("run-1", "clf_v1", {"x": 2})
    assert res_a["result"] == {"calls": 1, "echo": {"x": 1}}
    assert res_b["result"] == {"calls": 2, "echo": {"x": 2}}


def test_world_service_persist_to_vol_uses_incremental_git_push_mirror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world_cls = modal_app.WorldService._get_user_cls()
    svc = world_cls.__new__(world_cls)
    svc.vol_root = tmp_path / "vol_world"
    svc.local_root = tmp_path / "local_world"
    svc.data_root = tmp_path / "data"
    svc.artifacts_root = tmp_path / "artifacts"
    _make_fake_data(svc.data_root)
    svc._run_id = "run-mirror"
    svc._sync_lock = threading.RLock()

    monkeypatch.setattr(modal_app, "world_private_vol", SimpleNamespace(commit=lambda: None, reload=lambda: None))

    world = CuadOptWorld(
        work_root=svc.local_root,
        data_root=svc.data_root,
        artifacts_root=svc.artifacts_root,
        run_id="run-mirror",
        clauses=[{"name": "Governing Law", "description": "Law"}],
    )
    svc._world = world
    head1 = world.seed_from_bundle_bytes(_make_seed_bundle(tmp_path))

    svc._persist_to_vol()
    vol_git = svc.vol_root / "runs" / "run-mirror" / "pipeline.git"
    assert (vol_git / "HEAD").is_file()
    vol_main_1 = subprocess.run(
        ["git", "-C", str(vol_git), "rev-parse", "refs/heads/main"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert vol_main_1 == head1

    # Add a candidate commit & promote main, then persist again incrementally.
    patch = (
        "diff --git a/extract.py b/extract.py\n"
        "--- a/extract.py\n"
        "+++ b/extract.py\n"
        "@@ -1 +1 @@\n"
        "-VERSION = 1\n"
        "+VERSION = 2\n"
    )
    sha2, _ = world._create_candidate_commit("main", patch, "agent-1", "v2", "cand-v2")
    subprocess.run(["git", "-C", str(world.bare_repo), "update-ref", "refs/heads/main", sha2], check=True)

    svc._persist_to_vol()
    vol_main_2 = subprocess.run(
        ["git", "-C", str(vol_git), "rev-parse", "refs/heads/main"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    vol_cand_2 = subprocess.run(
        ["git", "-C", str(vol_git), "rev-parse", "refs/candidates/cand-v2"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert vol_main_2 == sha2
    assert vol_cand_2 == sha2


def test_modal_volume_isolation_and_resource_specs() -> None:
    import inspect

    from modal._utils.async_utils import synchronizer

    def _fn(modal_obj: Any) -> Any:
        return synchronizer._translate_in(modal_obj)

    def _cls_fn(modal_cls: Any) -> Any:
        return synchronizer._translate_in(modal_cls._get_class_service_function())

    def _vol_map(fn_obj: Any) -> dict[str, tuple[str, bool]]:
        return {mount: (v.name, bool(v.read_only)) for mount, v in fn_obj._function_info.volumes.items()}

    def _autoscaler(fn_obj: Any) -> Any:
        return inspect.getclosurevars(fn_obj._load).nonlocals["autoscaler_settings"]

    eval_fn = _fn(modal_app.eval_doc_worker)
    assert _vol_map(eval_fn) == {
        "/vol/pdfs": ("cuad-opt-pdfs", True),
        "/vol/artifacts": ("cuad-opt-artifacts", True),
    }
    assert _autoscaler(eval_fn).scaledown_window == 60

    docling_fn = _cls_fn(modal_app.DoclingParser)
    assert _vol_map(docling_fn) == {
        "/vol/pdfs": ("cuad-opt-pdfs", True),
        "/vol/hf_cache": ("cuad-opt-hf-cache", False),
    }
    assert _autoscaler(docling_fn).max_containers == 2
    assert _autoscaler(docling_fn).scaledown_window == 60

    train_gpu_fn = _fn(modal_app.run_training_gpu)
    assert _vol_map(train_gpu_fn) == {
        "/vol/train_data": ("cuad-opt-train-data", True),
        "/vol/artifacts": ("cuad-opt-artifacts", False),
        "/vol/hf_cache": ("cuad-opt-hf-cache", False),
    }
    assert _autoscaler(train_gpu_fn).max_containers == 2
    assert _autoscaler(train_gpu_fn).scaledown_window == 30

    train_cpu_fn = _fn(modal_app.run_training_cpu)
    assert _vol_map(train_cpu_fn) == {
        "/vol/train_data": ("cuad-opt-train-data", True),
        "/vol/artifacts": ("cuad-opt-artifacts", False),
    }
    assert _autoscaler(train_cpu_fn).max_containers == 2
    assert _autoscaler(train_cpu_fn).scaledown_window == 60

    infer_fn = _cls_fn(modal_app.ArtifactInfer)
    assert _vol_map(infer_fn) == {
        "/vol/artifacts": ("cuad-opt-artifacts", True),
        "/vol/hf_cache": ("cuad-opt-hf-cache", False),
    }
    assert _autoscaler(infer_fn).max_containers == 2
    assert _autoscaler(infer_fn).scaledown_window == 60

    ws_fn = _cls_fn(modal_app.WorldService)
    assert _vol_map(ws_fn) == {
        "/vol/private": ("cuad-opt-world-private", False),
        "/vol/artifacts": ("cuad-opt-artifacts", False),
    }
    assert ws_fn._function_info.cpu == pytest.approx(1.0)
    assert ws_fn._function_info.memory_mib == 1024
    assert _autoscaler(ws_fn).max_containers == 1
    assert _autoscaler(ws_fn).scaledown_window == 90


def test_modal_app_imports_without_world_only_dependencies() -> None:
    """`modal deploy` locally and non-World containers (eval, docling, gpu_ml) lack `legion` and web deps."""
    import sys

    project_root = Path(__file__).resolve().parents[1]
    script = """
import sys

BLOCKED = frozenset({"legion", "rapidfuzz", "fastapi", "httpx", "starlette"})


class _Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in BLOCKED:
            raise ModuleNotFoundError(f"blocked in test: {fullname}")
        return None


sys.meta_path.insert(0, _Blocker())
import services.http_app
import services.modal_app
assert services.modal_app.APP_NAME == "cuad-opt-services"
assert "legion" not in sys.modules
assert "services.world" not in sys.modules
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(project_root)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(project_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_all_modal_images_set_pythonpath_app() -> None:
    """Every Modal container image that mounts `/app/services` must set `PYTHONPATH=/app`."""
    import inspect

    from modal._utils.async_utils import synchronizer

    for name in ("_base_world_image", "_base_eval_image", "_base_docling_image", "_base_gpu_ml_image"):
        img = synchronizer._translate_in(getattr(modal_app, name))
        df_fn = inspect.getclosurevars(img._load).nonlocals["dockerfile_function"]
        env_vars = inspect.getclosurevars(df_fn).nonlocals["vars"]
        assert env_vars.get("PYTHONPATH") == "/app", f"{name} missing PYTHONPATH=/app: {env_vars}"
