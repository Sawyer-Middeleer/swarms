"""Unit tests for WorldService ASGI hardening: path validation, budget concurrency, and reset/dispatch sync."""

from __future__ import annotations

import asyncio
import json
import subprocess
import threading
from pathlib import Path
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
