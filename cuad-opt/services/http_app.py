"""ASGI wrapper, request validation, RWLock, and metered proxy routes for WorldService."""

from __future__ import annotations

import asyncio
import hmac
import io
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from services.common import (
    VALID_MODES,
    BudgetExceededError,
    _rmtree_force,
    _sqlite_backup,
)
from services.pricing import (
    DOCLING_MIN_RESERVE_USD,
    INFER_MIN_RESERVE_USD,
    JEV_INPUT_USD_PER_TOKEN,
    JEV_MIN_RESERVE_USD,
    L4_USD_PER_SECOND,
    OPENROUTER_BASE,
    TYPESAFE_SYSTEMONE_URL,
    _extract_openrouter_usage,
    compute_cold_openrouter_cost,
    estimate_openrouter_reservation,
)

_ARTIFACT_NAME_RE = re.compile(r"[A-Za-z0-9_-]+")
_RUN_ID_RE = re.compile(r"[A-Za-z0-9._-]+")

OPENROUTER_ALLOWED_PATHS = frozenset({"chat/completions", "completions", "embeddings"})


def validate_artifact_name(name: Any) -> str:
    """Validate artifact names so they cannot escape `/vol/artifacts/<run_id>/`."""
    if not isinstance(name, str) or not _ARTIFACT_NAME_RE.fullmatch(name):
        raise ValueError("artifact_name must match [A-Za-z0-9_-]+")
    return name


def validate_doc_rel_path(rel: Any, data_root: Path = Path("/vol")) -> str:
    """Validate that `doc_rel_path` is a clean relative path strictly inside `data_root`."""
    if not isinstance(rel, str) or not rel.strip():
        raise ValueError("doc_rel_path must be a non-empty relative path string")
    if "\x00" in rel or "\\" in rel:
        raise ValueError("doc_rel_path contains invalid characters")
    posix_path = PurePosixPath(rel)
    if rel.startswith("/") or posix_path.is_absolute() or PureWindowsPath(rel).drive:
        raise ValueError("doc_rel_path must be relative")
    if any(part in ("", ".", "..") for part in posix_path.parts):
        raise ValueError("doc_rel_path must not contain '..' or '.' segments")
    root_resolved = data_root.resolve()
    candidate = (root_resolved / posix_path).resolve()
    if candidate == root_resolved or not candidate.is_relative_to(root_resolved):
        raise ValueError("doc_rel_path must stay within data_root")
    return posix_path.as_posix()


def validate_pages(pages: Any) -> list[int] | None:
    """Validate optional 1-indexed page list for Docling parsing."""
    if pages is None:
        return None
    if not isinstance(pages, list) or not pages:
        raise ValueError("pages must be a non-empty list of positive integers or null")
    for p in pages:
        if not isinstance(p, int) or isinstance(p, bool) or p < 1:
            raise ValueError("each page in pages must be an integer >= 1")
    return list(pages)


class AsyncRWLock:
    """Async reader/writer lock lazily bound to the active event loop.

    Write-preferring by default (`writer_waiting` blocks new readers) so `/_admin/reset`
    does not starve. Re-entrant `eval_token` callbacks can pass `bypass_waiting=True`
    so in-flight `/tools/evaluate_candidate` or `/_admin/eval_split` requests waiting on
    `eval_doc_worker` callbacks never deadlock against a queued `/_admin/reset`.
    """

    def __init__(self) -> None:
        self._readers = 0
        self._writer_active = False
        self._writers_waiting = 0
        self._cond: asyncio.Condition | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def _ensure_cond(self) -> asyncio.Condition:
        loop = asyncio.get_running_loop()
        if self._cond is None or self._loop is not loop:
            self._cond = asyncio.Condition()
            self._loop = loop
        return self._cond

    @asynccontextmanager
    async def reader(self, *, bypass_waiting: bool = False):
        cond = self._ensure_cond()
        async with cond:
            while self._writer_active or (not bypass_waiting and self._writers_waiting > 0):
                await cond.wait()
            self._readers += 1
        try:
            yield
        finally:
            async with cond:
                self._readers -= 1
                if self._readers == 0:
                    cond.notify_all()

    @asynccontextmanager
    async def writer(self):
        cond = self._ensure_cond()
        async with cond:
            self._writers_waiting += 1
            try:
                while self._writer_active or self._readers > 0:
                    await cond.wait()
                self._writer_active = True
            finally:
                self._writers_waiting -= 1
                if self._writers_waiting == 0 and not self._writer_active:
                    cond.notify_all()
        try:
            yield
        finally:
            async with cond:
                self._writer_active = False
                cond.notify_all()


def build_world_asgi(
    service: Any,
    *,
    docling_fn: Any = None,
    infer_fn: Any = None,
    http_client_factory: Any = None,
    app_name: str = "cuad-opt-services",
):
    import httpx
    from starlette.requests import Request
    from starlette.responses import JSONResponse, Response

    if http_client_factory is None:
        http_client_factory = httpx.AsyncClient

    rwlock = getattr(service, "_rwlock", None)
    if rwlock is None:
        rwlock = AsyncRWLock()
        service._rwlock = rwlock

    def _check_admin(request: Request) -> bool:
        got = request.headers.get("x-world-token", "").strip()
        return bool(service.admin_token) and hmac.compare_digest(got, service.admin_token)

    def _capture_public_url(request: Request, world: Any) -> None:
        proto = request.headers.get("x-forwarded-proto") or request.url.scheme or "https"
        host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
        if host and world is not None:
            world.set_public_base_url(f"{proto}://{host}")

    def _resolve_eval_auth(request: Request, world: Any) -> str | None:
        tok = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        if not tok or world is None:
            return None
        return world.resolve_eval_token(tok)

    def _has_active_eval_token(scope: dict[str, Any]) -> bool:
        headers = dict(scope.get("headers") or [])
        auth_val = headers.get(b"authorization", b"").decode("latin-1")
        tok = auth_val.removeprefix("Bearer ").strip()
        world = getattr(service, "_world", None)
        return bool(tok and world is not None and world.resolve_eval_token(tok))

    async def asgi(scope, receive, send):
        if scope["type"] == "lifespan":
            async with rwlock.reader():
                inner = service._inner
            await inner(scope, receive, send)
            return

        if scope["type"] != "http":
            async with rwlock.reader():
                inner = service._inner
                await inner(scope, receive, send)
            return

        path = scope.get("path", "")
        method = scope.get("method", "GET")

        # 4. Admin: Reset & Seed Run (/_admin/reset) — exclusive writer lock
        if path == "/_admin/reset" and method == "POST":
            request = Request(scope, receive)
            if not _check_admin(request):
                await JSONResponse({"ok": False, "error": "unauthorized"}, status_code=401)(scope, receive, send)
                return
            run_id = request.query_params.get("run_id", "").strip() or f"cuad-{int(time.time())}"
            if not _RUN_ID_RE.fullmatch(run_id) or run_id in (".", ".."):
                await JSONResponse({"ok": False, "error": "invalid run_id"}, status_code=400)(scope, receive, send)
                return
            try:
                budget_cap = float(request.query_params.get("budget_cap_usd", "5.0"))
                min_delta_f1 = max(0.0, float(request.query_params.get("min_delta_f1", "0.0")))
            except ValueError:
                await JSONResponse({"ok": False, "error": "invalid numeric query parameter"}, status_code=400)(
                    scope, receive, send
                )
                return
            mode = request.query_params.get("mode", "pareto").strip() or "pareto"
            if mode not in VALID_MODES:
                await JSONResponse(
                    {"ok": False, "error": f"invalid mode {mode!r}; expected one of {sorted(VALID_MODES)}"},
                    status_code=400,
                )(scope, receive, send)
                return
            bundle_bytes = await request.body()
            if not bundle_bytes:
                await JSONResponse({"ok": False, "error": "empty git bundle body"}, status_code=400)(
                    scope, receive, send
                )
                return
            mb_url = request.headers.get("x-msgboard-url", "").strip()
            mb_bot = request.headers.get("x-msgboard-bot-token", "").strip()
            mb_ch = request.headers.get("x-msgboard-channel-id", "").strip()
            msgboard_cfg = (
                {"url": mb_url, "bot_token": mb_bot, "channel_id": int(mb_ch)}
                if mb_url and mb_bot and mb_ch.isdigit()
                else {}
            )

            def _do_reset() -> str:
                service._persist_to_vol()
                local_dir = service.local_root / "runs" / run_id
                vol_dir = service.vol_root / "runs" / run_id
                with tempfile.TemporaryDirectory(prefix="cuad-reset-backup-") as backup_tmp:
                    backup_local = Path(backup_tmp) / "local_run"
                    had_local = local_dir.exists()
                    if had_local:
                        shutil.copytree(
                            local_dir,
                            backup_local,
                            dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("world.db", "world.db-wal", "world.db-shm"),
                        )
                        if (local_dir / "world.db").exists():
                            _sqlite_backup(local_dir / "world.db", backup_local / "world.db")
                    try:
                        _rmtree_force(local_dir)
                        new_world = service._make_world(run_id, budget_cap, mode, min_delta_f1)
                        _capture_public_url(request, new_world)
                        head_sha = new_world.seed_from_bundle_bytes(bundle_bytes)
                        new_inner = service._build_world_asgi(new_world)
                    except Exception:
                        _rmtree_force(local_dir)
                        if had_local and backup_local.exists():
                            shutil.copytree(backup_local, local_dir, dirs_exist_ok=True)
                        raise

                    _rmtree_force(vol_dir)
                    service._write_active_meta(run_id, budget_cap, msgboard_cfg, mode, min_delta_f1)
                    service._run_id = run_id
                    service._budget_cap_usd = budget_cap
                    service._mode = mode
                    service._min_delta_f1 = min_delta_f1
                    service._msgboard_cfg = msgboard_cfg
                    service._world = new_world
                    service._inner = new_inner
                    service._persist_to_vol()
                    return head_sha

            async with rwlock.writer():
                head_sha = await asyncio.to_thread(_do_reset)

            await JSONResponse(
                {
                    "ok": True,
                    "run_id": run_id,
                    "head_sha": head_sha,
                    "budget_cap_usd": budget_cap,
                    "mode": mode,
                    "min_delta_f1": min_delta_f1,
                }
            )(scope, receive, send)
            return

        # Allow callbacks from active eval_doc_worker runs to bypass queued resets so they cannot deadlock.
        bypass_waiting = (path.startswith("/proxy/") or path.startswith("/_gpu/")) and _has_active_eval_token(scope)

        async with rwlock.reader(bypass_waiting=bypass_waiting):
            world = service._world
            inner = service._inner

            # Always remember our own public URL from incoming requests so eval workers can call back.
            if path.startswith("/tools/") or path.startswith("/_admin/"):
                headers = dict(scope.get("headers") or [])
                host_b = headers.get(b"x-forwarded-host") or headers.get(b"host")
                proto_b = headers.get(b"x-forwarded-proto") or b"https"
                if host_b and world is not None:
                    world.set_public_base_url(f"{proto_b.decode()}://{host_b.decode()}")

            # 1a. Metered TypeSafe AI Jev Proxy (/proxy/typesafe/v1/systemone)
            if path == "/proxy/typesafe/v1/systemone" and method == "POST":
                request = Request(scope, receive)
                eval_id = _resolve_eval_auth(request, world)
                if not eval_id:
                    await JSONResponse({"error": {"message": "unauthorized proxy token"}}, status_code=401)(
                        scope, receive, send
                    )
                    return
                if not service.typesafe_key:
                    await JSONResponse(
                        {"error": {"message": "TYPESAFE_API_KEY not configured on WorldService"}}, status_code=503
                    )(scope, receive, send)
                    return
                raw_body = await request.body()
                model_name = "jev-latest"
                try:
                    req_json = json.loads(raw_body) if raw_body else {}
                    if isinstance(req_json, dict):
                        model_name = str(req_json.get("model") or "jev-latest")
                except Exception:
                    pass
                est_tokens = max(1000, len(raw_body) // 2)
                est_jev_cost = max(JEV_MIN_RESERVE_USD, est_tokens * JEV_INPUT_USD_PER_TOKEN)
                try:
                    res_id: str | None = await asyncio.to_thread(world.reserve_budget, est_jev_cost)
                except BudgetExceededError as exc:
                    await JSONResponse({"error": {"message": str(exc), "code": "budget_exceeded"}}, status_code=402)(
                        scope, receive, send
                    )
                    return

                try:
                    up_headers = {
                        "Authorization": f"Bearer {service.typesafe_key}",
                        "Content-Type": "application/json",
                    }
                    if request.headers.get("typesafe-danger-zone-long-context"):
                        up_headers["TypeSafe-Danger-Zone-Long-Context"] = request.headers[
                            "typesafe-danger-zone-long-context"
                        ]
                    doc_id = request.headers.get("x-cuad-doc-id", "")
                    t0 = time.monotonic()
                    async with http_client_factory(timeout=120.0) as client:
                        up = await client.post(TYPESAFE_SYSTEMONE_URL, headers=up_headers, content=raw_body)
                    if up.status_code >= 400:
                        print(f"[cuad-world] TypeSafe upstream {up.status_code}: {up.text[:240]}", flush=True)
                    latency_ms = (time.monotonic() - t0) * 1000.0
                    in_toks = 0
                    out_toks = 0
                    parsed_ok = False
                    try:
                        payload = up.json()
                        if isinstance(payload, dict):
                            parsed_ok = True
                            usage = payload.get("usage") or {}
                            in_toks = int(usage.get("input_tokens") or 0)
                            out_toks = int(usage.get("output_tokens") or 0)
                    except Exception:
                        pass
                    if not parsed_ok and up.status_code < 400:
                        await JSONResponse(
                            {
                                "error": {
                                    "code": "invalid_upstream_response",
                                    "message": "Upstream returned non-JSON response",
                                }
                            },
                            status_code=502,
                        )(scope, receive, send)
                        return
                    jev_cost = in_toks * JEV_INPUT_USD_PER_TOKEN
                    if jev_cost > 0 or in_toks > 0:
                        await asyncio.to_thread(
                            world.settle_spend,
                            res_id,
                            eval_id=eval_id,
                            doc_id=doc_id,
                            kind="jev",
                            model=model_name,
                            cost_usd=jev_cost,
                            cold_cost_usd=jev_cost,
                            prompt_tokens=in_toks,
                            completion_tokens=out_toks,
                            latency_ms=latency_ms,
                        )
                        res_id = None
                    await Response(
                        content=up.content,
                        status_code=up.status_code,
                        media_type=up.headers.get("content-type", "application/json"),
                    )(scope, receive, send)
                    return
                finally:
                    if res_id is not None:
                        await asyncio.shield(asyncio.to_thread(world.release_budget, res_id))

            # 1b. Metered OpenRouter Proxy (POST only on allowlisted paths)
            if path.startswith("/proxy/v1/"):
                upstream_sub = path.removeprefix("/proxy/v1/")
                if upstream_sub not in OPENROUTER_ALLOWED_PATHS:
                    await JSONResponse(
                        {"error": {"code": "unsupported_endpoint", "message": f"Unsupported proxy endpoint: {path}"}},
                        status_code=404,
                    )(scope, receive, send)
                    return
                if method != "POST":
                    await JSONResponse(
                        {"error": {"code": "method_not_allowed", "message": "Only POST is supported on /proxy/v1/*"}},
                        status_code=405,
                        headers={"Allow": "POST"},
                    )(scope, receive, send)
                    return

                request = Request(scope, receive)
                cur_mode = world.mode if world is not None else getattr(service, "_mode", "pareto")
                if cur_mode in ("accuracy", "no_llm_accuracy"):
                    await JSONResponse(
                        {
                            "error": {
                                "code": "endpoint_unavailable",
                                "message": "OpenRouter proxy is not enabled for this run. Use ctx.jev_query(), trained GPU/CPU models, Docling, or local NLP.",
                            }
                        },
                        status_code=403,
                    )(scope, receive, send)
                    return
                eval_id = _resolve_eval_auth(request, world)
                if not eval_id:
                    await JSONResponse({"error": {"message": "unauthorized proxy token"}}, status_code=401)(
                        scope, receive, send
                    )
                    return

                raw_body = await request.body()
                model_name = ""
                req_json: Any = {}
                if raw_body:
                    try:
                        req_json = json.loads(raw_body)
                    except Exception:
                        await JSONResponse(
                            {"error": {"code": "invalid_json", "message": "request body must be valid JSON"}},
                            status_code=400,
                        )(scope, receive, send)
                        return
                if isinstance(req_json, dict):
                    if req_json.get("stream"):
                        await JSONResponse(
                            {
                                "error": {
                                    "code": "streaming_unsupported",
                                    "message": "Streaming is not supported by the metered proxy",
                                }
                            },
                            status_code=400,
                        )(scope, receive, send)
                        return
                    model_name = str(req_json.get("model", ""))
                    if upstream_sub == "chat/completions":
                        req_json.setdefault("usage", {"include": True})
                        raw_body = json.dumps(req_json).encode("utf-8")

                est_cost = estimate_openrouter_reservation(service._model_pricing, model_name, req_json, raw_body)
                try:
                    res_id = await asyncio.to_thread(world.reserve_budget, est_cost)
                except BudgetExceededError as exc:
                    await JSONResponse({"error": {"message": str(exc), "code": "budget_exceeded"}}, status_code=402)(
                        scope, receive, send
                    )
                    return

                try:
                    doc_id = request.headers.get("x-cuad-doc-id", "")
                    t0 = time.monotonic()
                    async with http_client_factory(timeout=180.0) as client:
                        up = await client.request(
                            method=method,
                            url=f"{OPENROUTER_BASE}/{upstream_sub}",
                            headers={
                                "Authorization": f"Bearer {service.openrouter_key}",
                                "Content-Type": "application/json",
                                "HTTP-Referer": "https://github.com/Sawyer-Middeleer/cuad-opt",
                                "X-Title": "cuad-opt",
                            },
                            content=raw_body,
                        )
                    latency_ms = (time.monotonic() - t0) * 1000.0
                    prompt_tokens = 0
                    completion_tokens = 0
                    cached_tokens = 0
                    cost_usd = 0.0
                    cold_cost_usd = 0.0
                    usage, parsed_ok = _extract_openrouter_usage(up)
                    if not parsed_ok and up.status_code < 400 and up.status_code != 204:
                        await JSONResponse(
                            {
                                "error": {
                                    "code": "invalid_upstream_response",
                                    "message": "Upstream returned non-JSON response",
                                }
                            },
                            status_code=502,
                        )(scope, receive, send)
                        return
                    if usage:
                        try:
                            prompt_tokens = int(usage.get("prompt_tokens") or 0)
                            completion_tokens = int(usage.get("completion_tokens") or 0)
                            pt_details = usage.get("prompt_tokens_details") or {}
                            cached_tokens = int(pt_details.get("cached_tokens") or 0)
                            doc_call_idx = await asyncio.to_thread(world.next_doc_call_index, eval_id, doc_id)
                            cold_cost_usd = compute_cold_openrouter_cost(
                                service._model_pricing,
                                model_name,
                                prompt_tokens,
                                completion_tokens,
                                cached_tokens=cached_tokens,
                                doc_call_index=doc_call_idx,
                            )
                            if usage.get("cost") is not None:
                                cost_usd = float(usage["cost"])
                            elif prompt_tokens or completion_tokens:
                                cost_usd = cold_cost_usd
                        except Exception:
                            pass

                    if cost_usd > 0 or cold_cost_usd > 0 or prompt_tokens > 0:
                        await asyncio.to_thread(
                            world.settle_spend,
                            res_id,
                            eval_id=eval_id,
                            doc_id=doc_id,
                            kind="openrouter",
                            model=model_name,
                            cost_usd=cost_usd,
                            cold_cost_usd=cold_cost_usd,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            cached_tokens=cached_tokens,
                            latency_ms=latency_ms,
                        )
                        res_id = None
                    await Response(
                        content=up.content,
                        status_code=up.status_code,
                        media_type=up.headers.get("content-type", "application/json"),
                    )(scope, receive, send)
                    return
                finally:
                    if res_id is not None:
                        await asyncio.shield(asyncio.to_thread(world.release_budget, res_id))

            # 2. Metered GPU Docling Callback (/_gpu/docling)
            if path == "/_gpu/docling" and method == "POST":
                request = Request(scope, receive)
                eval_id = _resolve_eval_auth(request, world)
                if not eval_id:
                    await JSONResponse({"ok": False, "error": "unauthorized"}, status_code=401)(scope, receive, send)
                    return
                try:
                    body = await request.json()
                except Exception:
                    await JSONResponse({"ok": False, "error": "invalid json"}, status_code=400)(scope, receive, send)
                    return
                if not isinstance(body, dict):
                    await JSONResponse({"ok": False, "error": "request body must be a JSON object"}, status_code=400)(
                        scope, receive, send
                    )
                    return
                try:
                    clean_rel = validate_doc_rel_path(body.get("doc_rel_path"), Path("/vol"))
                    parts = PurePosixPath(clean_rel).parts
                    if len(parts) < 2 or parts[0] != "pdfs":
                        raise ValueError("doc_rel_path must stay within pdfs/")
                except ValueError as exc:
                    await JSONResponse({"ok": False, "error": str(exc)}, status_code=400)(scope, receive, send)
                    return
                try:
                    pages = validate_pages(body.get("pages"))
                except ValueError as exc:
                    await JSONResponse({"ok": False, "error": str(exc)}, status_code=400)(scope, receive, send)
                    return
                est_docling = max(DOCLING_MIN_RESERVE_USD, 0.002 * len(pages)) if pages else DOCLING_MIN_RESERVE_USD
                try:
                    res_id = await asyncio.to_thread(world.reserve_budget, est_docling)
                except BudgetExceededError as exc:
                    await JSONResponse({"ok": False, "error": str(exc)}, status_code=402)(scope, receive, send)
                    return

                try:
                    if docling_fn is not None:
                        res = await docling_fn(clean_rel, pages)
                    else:
                        import modal

                        fn = modal.Cls.from_name(app_name, "DoclingParser")().parse
                        res = await fn.remote.aio(clean_rel, pages)
                    elapsed_s = float(res.get("elapsed_s", 0.0))
                    await asyncio.to_thread(
                        world.settle_spend,
                        res_id,
                        eval_id=eval_id,
                        doc_id=str(body.get("doc_id", "")),
                        kind="gpu_docling",
                        model="docling-l4",
                        cost_usd=elapsed_s * L4_USD_PER_SECOND,
                        gpu_seconds=elapsed_s,
                        latency_ms=elapsed_s * 1000.0,
                    )
                    res_id = None
                    await JSONResponse(res)(scope, receive, send)
                    return
                finally:
                    if res_id is not None:
                        await asyncio.shield(asyncio.to_thread(world.release_budget, res_id))

            # 3. Metered GPU Artifact Inference Callback (/_gpu/infer)
            if path == "/_gpu/infer" and method == "POST":
                request = Request(scope, receive)
                eval_id = _resolve_eval_auth(request, world)
                if not eval_id:
                    await JSONResponse({"ok": False, "error": "unauthorized"}, status_code=401)(scope, receive, send)
                    return
                try:
                    body = await request.json()
                except Exception:
                    await JSONResponse({"ok": False, "error": "invalid json"}, status_code=400)(scope, receive, send)
                    return
                if not isinstance(body, dict):
                    await JSONResponse({"ok": False, "error": "request body must be a JSON object"}, status_code=400)(
                        scope, receive, send
                    )
                    return
                try:
                    clean_artifact = validate_artifact_name(body.get("artifact_name"))
                except ValueError as exc:
                    await JSONResponse({"ok": False, "error": str(exc)}, status_code=400)(scope, receive, send)
                    return
                payload = body.get("payload")
                if payload is None:
                    payload = {}
                elif not isinstance(payload, dict):
                    await JSONResponse({"ok": False, "error": "payload must be a JSON object"}, status_code=400)(
                        scope, receive, send
                    )
                    return
                payload_bytes = len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
                est_infer = max(INFER_MIN_RESERVE_USD, INFER_MIN_RESERVE_USD + (payload_bytes // 100_000) * 0.001)
                try:
                    res_id = await asyncio.to_thread(world.reserve_budget, est_infer)
                except BudgetExceededError as exc:
                    await JSONResponse({"ok": False, "error": str(exc)}, status_code=402)(scope, receive, send)
                    return

                try:
                    if infer_fn is not None:
                        res = await infer_fn(service._run_id, clean_artifact, payload)
                    else:
                        import modal

                        fn = modal.Cls.from_name(app_name, "ArtifactInfer")().infer
                        res = await fn.remote.aio(service._run_id, clean_artifact, payload)
                    elapsed_s = float(res.get("elapsed_s", 0.0))
                    await asyncio.to_thread(
                        world.settle_spend,
                        res_id,
                        eval_id=eval_id,
                        doc_id=str(body.get("doc_id", "")),
                        kind="gpu_infer",
                        model=f"artifact:{clean_artifact}",
                        cost_usd=elapsed_s * L4_USD_PER_SECOND,
                        gpu_seconds=elapsed_s,
                        latency_ms=elapsed_s * 1000.0,
                    )
                    res_id = None
                    await JSONResponse(res)(scope, receive, send)
                    return
                finally:
                    if res_id is not None:
                        await asyncio.shield(asyncio.to_thread(world.release_budget, res_id))

            # 5. Admin: Direct Split Evaluation (used by run_baseline.py & eval_test.py)
            if path == "/_admin/eval_split" and method == "POST":
                request = Request(scope, receive)
                if not _check_admin(request):
                    await JSONResponse({"ok": False, "error": "unauthorized"}, status_code=401)(scope, receive, send)
                    return
                _capture_public_url(request, world)
                try:
                    body = await request.json()
                except Exception:
                    await JSONResponse({"ok": False, "error": "invalid json"}, status_code=400)(scope, receive, send)
                    return
                if body.get("bump_budget_usd"):
                    bump = float(body["bump_budget_usd"])

                    def _apply_budget_bump() -> None:
                        new_cap = world.bump_budget(bump, min_base=service._budget_cap_usd)
                        service._budget_cap_usd = new_cap
                        service._write_active_meta(service._run_id, service._budget_cap_usd)

                    await asyncio.to_thread(_apply_budget_bump)

                res = await asyncio.to_thread(
                    world.evaluate_internal,
                    patch=str(body.get("patch", "")),
                    split=str(body.get("split", "dev")),
                    parent_id=str(body.get("parent_id", "main")),
                    agent_name=str(body.get("agent_name", "operator")),
                    note=str(body.get("note", "admin eval")),
                    promote_if_pareto=bool(body.get("promote_if_pareto", False)),
                    extra_env=dict(body.get("extra_env") or {}),
                    explicit_id=body.get("candidate_id"),
                )
                await JSONResponse({"ok": True, "result": res})(scope, receive, send)
                return

            # 6a. Admin: Fast Read-Only State Snapshot for Live Dashboard (/_admin/state)
            if path == "/_admin/state" and method == "GET":
                request = Request(scope, receive)
                if not _check_admin(request):
                    await JSONResponse({"ok": False, "error": "unauthorized"}, status_code=401)(scope, receive, send)
                    return

                state_obj = await asyncio.to_thread(world.export_state)
                await JSONResponse(state_obj)(scope, receive, send)
                return

            # 6b. Admin: Export Artifacts (/_admin/export)
            if path == "/_admin/export" and method == "GET":
                request = Request(scope, receive)
                if not _check_admin(request):
                    await JSONResponse({"ok": False, "error": "unauthorized"}, status_code=401)(scope, receive, send)
                    return

                def _build_export_tar() -> bytes:
                    service._persist_to_vol()
                    buf = io.BytesIO()
                    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
                        if world.bare_repo.exists():
                            with tempfile.TemporaryDirectory(prefix="cuad-export-") as tmpdir:
                                bundle_path = Path(tmpdir) / "pipeline.bundle"
                                subprocess.run(
                                    ["git", "-C", str(world.bare_repo), "bundle", "create", str(bundle_path), "--all"],
                                    check=True,
                                    capture_output=True,
                                )
                                tar.add(str(bundle_path), arcname="pipeline.bundle")
                        if world.events_path.exists():
                            tar.add(str(world.events_path), arcname="events.jsonl")
                        exported = json.dumps(world.export_state(), indent=2).encode("utf-8")
                        info = tarfile.TarInfo(name="export.json")
                        info.size = len(exported)
                        tar.addfile(info, io.BytesIO(exported))
                    return buf.getvalue()

                payload = await asyncio.to_thread(_build_export_tar)
                await Response(content=payload, media_type="application/gzip")(scope, receive, send)
                return

            await inner(scope, receive, send)

    return asgi
