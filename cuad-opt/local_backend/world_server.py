"""Local `CuadOptWorld` ASGI host and Docker CPU/GPU worker pool (Slice 6).

Zero edits to `services/modal_app.py`, `services/world.py`, `services/http_app.py`,
or `legion/`. Local GPU executions are serialized behind a single `threading.Lock`
and billed at `$0.00` in `spend_ledger` while still recording real `gpu_seconds`.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import os
import secrets
import shutil
import subprocess
import sys
import threading
import types
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import yaml
from services.common import _copy2_force, _rmtree_force, _sqlite_backup
from services.http_app import AsyncRWLock, build_world_asgi
from services.pricing import _load_openrouter_pricing
from services.world import CuadOptWorld, DocEvalOutcome

DEFAULT_WORLD_PORT = 8781
EVAL_IMAGE_NAME = "cuad-local-eval"
GPU_IMAGE_NAME = "cuad-local-gpu"

_LOCAL_HOSTNAMES = frozenset({"127.0.0.1", "localhost", "0.0.0.0", "::1"})


def rewrite_container_callback_url(
    url: str,
    *,
    world_port: int = DEFAULT_WORLD_PORT,
    container_host: str = "host.docker.internal",
) -> str:
    """Rewrite loopback host URLs so Docker workers call back into the host World server."""
    clean = (url or "").strip()
    if not clean:
        return f"http://{container_host}:{world_port}"
    parsed = urlsplit(clean)
    hostname = (parsed.hostname or "").lower()
    if hostname not in _LOCAL_HOSTNAMES:
        return clean
    port = parsed.port or world_port
    scheme = parsed.scheme or "http"
    netloc = f"{container_host}:{port}"
    return urlunsplit((scheme, netloc, parsed.path, parsed.query, parsed.fragment))


def stage_train_data_dir(data_root: Path, stage_dir: Path) -> Path:
    """Create a train-only directory for Docker worker mounts (no dev/test labels or txts)."""
    data_root = Path(data_root)
    stage_dir = Path(stage_dir)
    stage_pdfs = stage_dir / "pdfs"
    stage_pdfs.mkdir(parents=True, exist_ok=True)

    train_manifest = data_root / "train_manifest.json"
    if train_manifest.is_file():
        shutil.copy2(train_manifest, stage_dir / "train_manifest.json")
        entries = json.loads(train_manifest.read_text(encoding="utf-8"))
        for entry in entries:
            rel = str(entry.get("pdf_rel_path") or "")
            if not rel:
                continue
            src = data_root / rel
            if not src.is_file():
                continue
            dst = stage_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                continue
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)

    train_texts = data_root / "train_texts.jsonl"
    if train_texts.is_file():
        shutil.copy2(train_texts, stage_dir / "train_texts.jsonl")

    return stage_dir


def _ensure_resource_compat() -> None:
    """Provide a minimal Windows shim for Unix-only `resource.getrusage` used by `legion.world.server`."""
    try:
        import resource  # noqa: F401

        return
    except ModuleNotFoundError:
        pass

    shim = types.ModuleType("resource")
    shim.RUSAGE_SELF = 0  # type: ignore[attr-defined]
    shim.RUSAGE_CHILDREN = -1  # type: ignore[attr-defined]
    shim.getrusage = lambda _who: types.SimpleNamespace(ru_maxrss=0)  # type: ignore[attr-defined]
    sys.modules["resource"] = shim


class LocalCuadOptWorld(CuadOptWorld):
    """`CuadOptWorld` subclass that records real local `gpu_seconds` at `$0.00` USD."""

    _LOCAL_GPU_KINDS = frozenset({"gpu_train", "gpu_infer", "gpu_docling"})

    def settle_spend(
        self,
        reservation_id: str | None,
        *,
        eval_id: str,
        doc_id: str = "",
        kind: str,
        model: str = "",
        cost_usd: float,
        cold_cost_usd: float | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached_tokens: int = 0,
        gpu_seconds: float = 0.0,
        latency_ms: float = 0.0,
    ) -> dict[str, Any]:
        if kind in self._LOCAL_GPU_KINDS:
            cost_usd = 0.0
            cold_cost_usd = 0.0
        return super().settle_spend(
            reservation_id,
            eval_id=eval_id,
            doc_id=doc_id,
            kind=kind,
            model=model,
            cost_usd=cost_usd,
            cold_cost_usd=cold_cost_usd,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            gpu_seconds=gpu_seconds,
            latency_ms=latency_ms,
        )


class DockerWorkerPool:
    """Manages persistent warm `cuad-local-eval` and `cuad-local-gpu` Docker containers."""

    def __init__(
        self,
        *,
        data_root: Path,
        artifacts_root: Path,
        hf_cache_root: Path,
        train_stage_root: Path,
        world_port: int = DEFAULT_WORLD_PORT,
        eval_workers: int = 6,
        no_gpu: bool = False,
        eval_image: str = EVAL_IMAGE_NAME,
        gpu_image: str = GPU_IMAGE_NAME,
        container_host: str = "host.docker.internal",
    ) -> None:
        self.data_root = Path(data_root).resolve()
        self.artifacts_root = Path(artifacts_root).resolve()
        self.hf_cache_root = Path(hf_cache_root).resolve()
        self.train_stage_root = Path(train_stage_root).resolve()
        self.world_port = int(world_port)
        self.eval_workers = max(1, int(eval_workers))
        self.no_gpu = bool(no_gpu)
        self.eval_image = eval_image
        self.gpu_image = gpu_image
        self.container_host = container_host

        tag = secrets.token_hex(4)
        self.eval_container = f"cuad-local-eval-{tag}"
        self.gpu_container = f"cuad-local-gpu-{tag}"
        self._started: list[str] = []
        self._closed = False

    def start(self) -> None:
        self.artifacts_root.mkdir(parents=True, exist_ok=True)
        self.hf_cache_root.mkdir(parents=True, exist_ok=True)
        pdfs_dir = self.data_root / "pdfs"
        pdfs_dir.mkdir(parents=True, exist_ok=True)
        stage_train_data_dir(self.data_root, self.train_stage_root)

        eval_cmd = [
            "docker",
            "run",
            "-d",
            "--rm",
            "--name",
            self.eval_container,
            "--add-host",
            "host.docker.internal:host-gateway",
            "-v",
            f"{pdfs_dir}:/vol/pdfs:ro",
            "-v",
            f"{self.train_stage_root}:/vol/train_data:ro",
            "-v",
            f"{self.train_stage_root}:/vol/data:ro",
            "-v",
            f"{self.artifacts_root}:/vol/artifacts:rw",
            self.eval_image,
        ]
        subprocess.run(eval_cmd, check=True, capture_output=True, text=True)
        self._started.append(self.eval_container)

        gpu_cmd = [
            "docker",
            "run",
            "-d",
            "--rm",
            "--name",
            self.gpu_container,
            "--add-host",
            "host.docker.internal:host-gateway",
            *([] if self.no_gpu else ["--gpus", "all"]),
            "-v",
            f"{pdfs_dir}:/vol/pdfs:ro",
            "-v",
            f"{self.train_stage_root}:/vol/train_data:ro",
            "-v",
            f"{self.train_stage_root}:/vol/data:ro",
            "-v",
            f"{self.artifacts_root}:/vol/artifacts:rw",
            "-v",
            f"{self.hf_cache_root}:/vol/hf_cache:rw",
            self.gpu_image,
        ]
        try:
            subprocess.run(gpu_cmd, check=True, capture_output=True, text=True)
            self._started.append(self.gpu_container)
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for name in reversed(self._started):
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, text=True, check=False)
        self._started.clear()

    def _exec_json(self, container: str, command: str, payload: dict[str, Any], *, timeout_s: float) -> dict[str, Any]:
        proc = subprocess.run(
            ["docker", "exec", "-i", container, "python", "/app/worker_entry.py", command],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()[-1500:]
            raise RuntimeError(f"Docker worker {container} ({command}) failed (exit={proc.returncode}): {err}")
        return json.loads(proc.stdout)

    def run_eval(
        self,
        *,
        run_id: str,
        repo_tar: bytes,
        docs: list[dict[str, Any]],
        clauses: list[dict[str, str]],
        eval_id: str,
        eval_token: str,
        proxy_base_url: str,
        world_base_url: str,
        extra_env: dict[str, str],
    ) -> list[DocEvalOutcome]:
        del eval_id  # token already binds callbacks to eval_id
        repo_b64 = base64.b64encode(repo_tar).decode("ascii")
        cb_world = rewrite_container_callback_url(
            world_base_url, world_port=self.world_port, container_host=self.container_host
        )
        cb_proxy = rewrite_container_callback_url(
            proxy_base_url or f"{cb_world}/proxy/v1",
            world_port=self.world_port,
            container_host=self.container_host,
        )

        def _one(doc: dict[str, Any]) -> DocEvalOutcome:
            try:
                raw = self._exec_json(
                    self.eval_container,
                    "eval",
                    {
                        "repo_tar_b64": repo_b64,
                        "doc_rel_path": doc["pdf_rel_path"],
                        "doc_id": doc["doc_id"],
                        "clauses_dicts": clauses,
                        "run_id": run_id,
                        "proxy_base_url": cb_proxy,
                        "world_base_url": cb_world,
                        "eval_token": eval_token,
                        "extra_env": extra_env,
                    },
                    timeout_s=300.0,
                )
                return DocEvalOutcome(
                    doc_id=str(raw["doc_id"]),
                    predictions=raw["predictions"],
                    elapsed_s=float(raw["elapsed_s"]),
                    error=str(raw.get("error", "")),
                )
            except Exception as exc:
                return DocEvalOutcome(
                    doc_id=str(doc["doc_id"]),
                    predictions={c["name"]: [] for c in clauses},
                    elapsed_s=0.0,
                    error=f"{type(exc).__name__}: {exc}",
                )

        with ThreadPoolExecutor(max_workers=self.eval_workers, thread_name_prefix="cuad-local-eval") as pool:
            return list(pool.map(_one, docs))

    def run_train(
        self,
        *,
        run_id: str,
        artifact_name: str,
        train_script: str,
        predict_script: str,
        use_gpu: bool,
    ) -> dict[str, Any]:
        container = self.gpu_container if use_gpu else self.eval_container
        timeout_s = 900.0 if use_gpu else 600.0
        return self._exec_json(
            container,
            "train",
            {
                "run_id": run_id,
                "artifact_name": artifact_name,
                "train_script": train_script,
                "predict_script": predict_script,
            },
            timeout_s=timeout_s,
        )

    def run_docling(self, doc_rel_path: str, pages: list[int] | None = None) -> dict[str, Any]:
        return self._exec_json(
            self.gpu_container,
            "docling",
            {"doc_rel_path": doc_rel_path, "pages": pages},
            timeout_s=300.0,
        )

    def run_infer(self, run_id: str, artifact_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self._exec_json(
            self.gpu_container,
            "infer",
            {"run_id": run_id, "artifact_name": artifact_name, "payload": payload},
            timeout_s=180.0,
        )


def _ensure_http_proto_middleware(app: Any) -> Any:
    """Inject `x-forwarded-proto` from ASGI scope scheme when absent so plain HTTP stays `http://`."""

    async def _wrapper(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http":
            headers = list(scope.get("headers") or [])
            if not any(k.lower() == b"x-forwarded-proto" for k, _ in headers):
                scheme = str(scope.get("scheme") or "http").encode("latin-1")
                headers.append((b"x-forwarded-proto", scheme))
                scope = {**scope, "headers": headers}
        await app(scope, receive, send)

    return _wrapper


def build_local_world_asgi(
    local_service: LocalWorldService,
    *,
    docling_fn: Any = None,
    infer_fn: Any = None,
    http_client_factory: Any = None,
) -> Any:
    """Build the local World ASGI app by wrapping `services.http_app.build_world_asgi`."""
    resolved_docling = local_service.make_docling_fn(docling_fn)
    resolved_infer = local_service.make_infer_fn(infer_fn)
    inner = build_world_asgi(
        local_service,
        docling_fn=resolved_docling,
        infer_fn=resolved_infer,
        http_client_factory=http_client_factory or local_service._http_client_factory,
    )
    return _ensure_http_proto_middleware(inner)


class LocalWorldService:
    """Host-side local WorldService duck-typing Modal `WorldService` for `build_world_asgi`."""

    def __init__(
        self,
        *,
        state_root: Path,
        data_root: Path,
        world_token: str,
        admin_token: str,
        openrouter_key: str = "",
        typesafe_key: str = "",
        clauses: list[dict[str, str]] | None = None,
        clauses_path: Path | None = None,
        world_port: int = DEFAULT_WORLD_PORT,
        worker_pool: DockerWorkerPool | None = None,
        eval_runner: Callable[..., list[DocEvalOutcome]] | None = None,
        train_runner: Callable[..., dict[str, Any]] | None = None,
        docling_fn: Callable[..., Any] | None = None,
        infer_fn: Callable[..., Any] | None = None,
        http_client_factory: Any = None,
        world_asgi_factory: Callable[[CuadOptWorld], Any] | None = None,
        model_pricing: dict[str, tuple[float, float, float]] | None = None,
        load_remote_pricing: bool = True,
    ) -> None:
        self.state_root = Path(state_root).resolve()
        self.data_root = Path(data_root).resolve()
        self.world_token = world_token.strip()
        self.admin_token = admin_token.strip()
        self.openrouter_key = openrouter_key.strip()
        self.typesafe_key = typesafe_key.strip()
        self.world_port = int(world_port)

        if model_pricing is not None:
            self._model_pricing = dict(model_pricing)
        elif load_remote_pricing:
            self._model_pricing = _load_openrouter_pricing()
        else:
            self._model_pricing = {}

        # Distinct local_root and vol_root match build_world_asgi's /_admin/reset backup/rmtree contract.
        self.local_root = self.state_root / "world_work"
        self.vol_root = self.state_root / "world_vol"
        self.artifacts_root = self.state_root / "artifacts"
        self.local_root.mkdir(parents=True, exist_ok=True)
        self.vol_root.mkdir(parents=True, exist_ok=True)
        self.artifacts_root.mkdir(parents=True, exist_ok=True)

        self._sync_lock = threading.RLock()
        self._gpu_lock = threading.Lock()
        self._rwlock = AsyncRWLock()

        self._worker_pool = worker_pool
        self._custom_eval_runner = eval_runner
        self._custom_train_runner = train_runner
        self._custom_docling_fn = docling_fn
        self._custom_infer_fn = infer_fn
        self._http_client_factory = http_client_factory
        self._world_asgi_factory = world_asgi_factory

        if clauses is not None:
            self.clauses = list(clauses)
        else:
            cfg_path = clauses_path or (Path(__file__).resolve().parents[1] / "config" / "clauses.yaml")
            clauses_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            preset = clauses_cfg.get("default_preset", "core_15")
            self.clauses = list(clauses_cfg["presets"][preset])

        self._run_id, self._budget_cap_usd, self._msgboard_cfg, self._mode, self._min_delta_f1 = (
            self._read_active_meta()
        )
        self._restore_local()
        self._world = self._make_world(self._run_id, self._budget_cap_usd, self._mode, self._min_delta_f1)
        self._inner = self._build_world_asgi(self._world)

    def _read_active_meta(self) -> tuple[str, float, dict[str, Any], str, float]:
        marker = self.vol_root / "active_run.json"
        if marker.is_file():
            data = json.loads(marker.read_text(encoding="utf-8"))
            return (
                str(data.get("run_id") or "default"),
                float(data.get("budget_cap_usd", 15.0)),
                dict(data.get("msgboard") or {}),
                str(data.get("mode") or "no_llm_accuracy"),
                float(data.get("min_delta_f1", 0.005)),
            )
        return "default", 15.0, {}, "no_llm_accuracy", 0.005

    def _write_active_meta(
        self,
        run_id: str,
        budget_cap_usd: float,
        msgboard_cfg: dict[str, Any] | None = None,
        mode: str | None = None,
        min_delta_f1: float | None = None,
    ) -> None:
        marker = self.vol_root / "active_run.json"
        marker.parent.mkdir(parents=True, exist_ok=True)
        cfg = self._msgboard_cfg if msgboard_cfg is None else msgboard_cfg
        m = self._mode if mode is None else mode
        md = self._min_delta_f1 if min_delta_f1 is None else float(min_delta_f1)
        marker.write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "budget_cap_usd": budget_cap_usd,
                    "msgboard": cfg,
                    "mode": m,
                    "min_delta_f1": md,
                }
            ),
            encoding="utf-8",
        )

    def _restore_local(self) -> None:
        src = self.vol_root / "runs" / self._run_id
        dst = self.local_root / "runs" / self._run_id
        if src.exists():
            if dst.exists():
                _rmtree_force(dst)
            shutil.copytree(src, dst)

    def _persist_to_vol(self) -> None:
        with self._sync_lock:
            run_local = self.local_root / "runs" / self._run_id
            run_vol = self.vol_root / "runs" / self._run_id
            world = getattr(self, "_world", None)
            db_lock = getattr(world, "_db_lock", None) if world is not None else None
            git_lock = getattr(world, "_git_lock", None) if world is not None else None

            if (run_local / "world.db").exists():
                if db_lock is not None:
                    with db_lock:
                        _sqlite_backup(run_local / "world.db", run_vol / "world.db")
                else:
                    _sqlite_backup(run_local / "world.db", run_vol / "world.db")

            local_git = run_local / "pipeline.git"
            if local_git.exists():
                vol_git = run_vol / "pipeline.git"

                def _sync_git() -> None:
                    if (local_git / "HEAD").is_file():
                        if not (vol_git / "HEAD").is_file():
                            _rmtree_force(vol_git)
                            vol_git.parent.mkdir(parents=True, exist_ok=True)
                            subprocess.run(["git", "init", "--bare", str(vol_git)], check=True, capture_output=True)
                            subprocess.run(
                                ["git", "-C", str(vol_git), "symbolic-ref", "HEAD", "refs/heads/main"],
                                check=True,
                                capture_output=True,
                            )
                        subprocess.run(
                            ["git", "-C", str(local_git), "push", "--mirror", str(vol_git)],
                            check=True,
                            capture_output=True,
                        )
                    else:
                        shutil.copytree(
                            local_git,
                            vol_git,
                            dirs_exist_ok=True,
                            copy_function=_copy2_force,
                        )

                if git_lock is not None:
                    with git_lock:
                        _sync_git()
                else:
                    _sync_git()

            if (run_local / "events.jsonl").exists():
                run_vol.mkdir(parents=True, exist_ok=True)
                shutil.copy2(run_local / "events.jsonl", run_vol / "events.jsonl")

    def _make_eval_runner(self):
        if self._custom_eval_runner is not None:
            return self._custom_eval_runner
        if self._worker_pool is None:
            return None
        pool = self._worker_pool

        def _run_eval(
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
            return pool.run_eval(
                run_id=self._run_id,
                repo_tar=repo_tar,
                docs=docs,
                clauses=clauses,
                eval_id=eval_id,
                eval_token=eval_token,
                proxy_base_url=proxy_base_url,
                world_base_url=world_base_url,
                extra_env=extra_env,
            )

        return _run_eval

    def _make_train_runner(self):
        raw_runner: Callable[..., dict[str, Any]] | None
        if self._custom_train_runner is not None:
            raw_runner = self._custom_train_runner
        elif self._worker_pool is not None:
            raw_runner = self._worker_pool.run_train
        else:
            return None

        def _serialized_train(
            *,
            run_id: str,
            artifact_name: str,
            train_script: str,
            predict_script: str,
            use_gpu: bool,
        ) -> dict[str, Any]:
            if use_gpu:
                with self._gpu_lock:
                    return raw_runner(
                        run_id=run_id,
                        artifact_name=artifact_name,
                        train_script=train_script,
                        predict_script=predict_script,
                        use_gpu=True,
                    )
            return raw_runner(
                run_id=run_id,
                artifact_name=artifact_name,
                train_script=train_script,
                predict_script=predict_script,
                use_gpu=False,
            )

        return _serialized_train

    def make_docling_fn(self, override: Callable[..., Any] | None = None):
        raw_fn = override if override is not None else self._custom_docling_fn
        if raw_fn is None and self._worker_pool is not None:
            raw_fn = self._worker_pool.run_docling
        if raw_fn is None:

            async def _unconfigured_docling(doc_rel_path: str, pages: list[int] | None = None) -> dict[str, Any]:
                raise RuntimeError("Local GPU worker pool is not configured for Docling parsing")

            return _unconfigured_docling

        async def _serialized_docling(doc_rel_path: str, pages: list[int] | None = None) -> dict[str, Any]:
            if inspect.iscoroutinefunction(raw_fn):
                await asyncio.to_thread(self._gpu_lock.acquire)
                try:
                    return await raw_fn(doc_rel_path, pages)
                finally:
                    self._gpu_lock.release()

            def _call_sync() -> dict[str, Any]:
                with self._gpu_lock:
                    return raw_fn(doc_rel_path, pages)

            return await asyncio.to_thread(_call_sync)

        return _serialized_docling

    def make_infer_fn(self, override: Callable[..., Any] | None = None):
        raw_fn = override if override is not None else self._custom_infer_fn
        if raw_fn is None and self._worker_pool is not None:
            raw_fn = self._worker_pool.run_infer
        if raw_fn is None:

            async def _unconfigured_infer(run_id: str, artifact_name: str, payload: dict[str, Any]) -> dict[str, Any]:
                raise RuntimeError("Local GPU worker pool is not configured for artifact inference")

            return _unconfigured_infer

        async def _serialized_infer(run_id: str, artifact_name: str, payload: dict[str, Any]) -> dict[str, Any]:
            if inspect.iscoroutinefunction(raw_fn):
                await asyncio.to_thread(self._gpu_lock.acquire)
                try:
                    return await raw_fn(run_id, artifact_name, payload)
                finally:
                    self._gpu_lock.release()

            def _call_sync() -> dict[str, Any]:
                with self._gpu_lock:
                    return raw_fn(run_id, artifact_name, payload)

            return await asyncio.to_thread(_call_sync)

        return _serialized_infer

    def _make_pareto_notifier(self):
        import httpx

        def _notify(res: dict[str, Any]) -> None:
            cfg = self._msgboard_cfg or {}
            base_url = str(cfg.get("url") or "").rstrip("/")
            bot_token = str(cfg.get("bot_token") or "").strip()
            channel_id = cfg.get("channel_id")
            if not base_url or not bot_token or not channel_id:
                return
            worst = ", ".join(
                f"{w['clause']} ({w['combined_f1']:.2f})" for w in (res.get("worst_clauses") or [])[:3]
            )
            b = res.get("budget") or {}
            promo = " [promoted -> main]" if res.get("promoted_to_main") else ""
            headline = (
                "NEW #1 DEV ACCURACY RECORD"
                if self._mode in ("accuracy", "no_llm_accuracy")
                else "NEW DEV PARETO WINNER"
            )
            body = (
                f"{headline}: `{res['candidate_id']}` by **{res.get('agent', '?')}** "
                f"(parent `{res.get('parent_id', 'main')}`){promo}\n"
                f"- Metrics: `combined_f1={res['combined_f1']:.4f}` "
                f"(`pres={res['presence_f1']:.4f}`, `span={res['span_f1']:.4f}`, `hall={res['hallucination_rate']:.3f}`), "
                f"`${res['usd_per_1k_docs']:.2f}/1k docs`, `p95={res['p95_s']:.1f}s`\n"
                f"- Note: {res.get('note', '')}\n"
                f"- Hardest 3 clauses left: {worst}\n"
                f"- Budget remaining: `${b.get('remaining_usd', 0):.2f} / ${b.get('budget_cap_usd', 0):.2f}` "
                f"(Jev=`${b.get('jev_usd', 0):.3f}`, GPU=`${b.get('gpu_usd', 0):.3f}`) — "
                f'branch with `world.get_repo_bundle(ref="{res["candidate_id"]}")` or `parent_id="{res["candidate_id"]}"`.'
            )
            with httpx.Client(timeout=15.0, follow_redirects=True) as client:
                r = client.post(
                    f"{base_url}/v1/channels/{channel_id}/messages",
                    headers={
                        "Authorization": f"Bearer {bot_token}",
                        "Idempotency-Key": f"pareto-{res['candidate_id']}",
                    },
                    json={"body": body},
                )
                r.raise_for_status()

        return _notify

    def _make_world(
        self, run_id: str, budget_cap_usd: float, mode: str = "no_llm_accuracy", min_delta_f1: float = 0.005
    ) -> LocalCuadOptWorld:
        return LocalCuadOptWorld(
            work_root=self.local_root,
            data_root=self.data_root,
            artifacts_root=self.artifacts_root,
            run_id=run_id,
            clauses=self.clauses,
            budget_cap_usd=budget_cap_usd,
            mode=mode,
            min_delta_f1=min_delta_f1,
            eval_runner=self._make_eval_runner(),
            train_runner=self._make_train_runner(),
            on_persist=self._persist_to_vol,
            on_pareto_win=self._make_pareto_notifier(),
        )

    def _build_world_asgi(self, world: CuadOptWorld) -> Any:
        if self._world_asgi_factory is not None:
            return self._world_asgi_factory(world)
        _ensure_resource_compat()
        from legion.world.server import create_app

        return create_app(world, token=self.world_token)

    def build_asgi(self) -> Any:
        return build_local_world_asgi(self)

    def close(self) -> None:
        self._persist_to_vol()
        if self._worker_pool is not None:
            self._worker_pool.close()
