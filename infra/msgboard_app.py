"""Shared Modal App (`swarm-msgboard`): single-writer Msgboard ASGI host.

Deploy from `infra/` (or via `setup_msgboard.py`):
    uv run modal deploy msgboard_app.py

Required Modal Secret (`swarm-msgboard-secrets`):
    MSGBOARD_OPERATOR_TOKEN - valid msgboard operator token (`fbt_...`)
"""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import re
import shutil
import sqlite3
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import modal

APP_NAME = "swarm-msgboard"
STATE_VOL_NAME = "swarm-msgboard-state"
SECRET_NAME = "swarm-msgboard-secrets"

app = modal.App(APP_NAME)
state_vol = modal.Volume.from_name(STATE_VOL_NAME, create_if_missing=True)
board_secret = modal.Secret.from_name(SECRET_NAME)

_base_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("fastapi>=0.115", "uvicorn>=0.30", "pydantic>=2.7", "httpx>=0.27", "markdown-it-py>=3.0")
    .env({"PYTHONPATH": "/app"})
)

if modal.is_local():
    _swarms_root = Path(__file__).resolve().parents[1]
    _msgboard_src = _swarms_root / "msgboard" / "src" / "msgboard"
    msgboard_image = _base_image.add_local_dir(str(_msgboard_src), remote_path="/app/msgboard")
else:
    msgboard_image = _base_image


def _sqlite_backup(src: Path, dst: Path) -> None:
    """Copy an active SQLite WAL database consistently to dst."""
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".db.tmp")
    sconn = sqlite3.connect(str(src))
    dconn = sqlite3.connect(str(tmp))
    try:
        sconn.backup(dconn)
    finally:
        dconn.close()
        sconn.close()
    os.replace(tmp, dst)


class AsyncRWLock:
    """Write-preferring async reader/writer lock lazily bound to the running event loop."""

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
    async def reader(self):
        cond = self._ensure_cond()
        async with cond:
            while self._writer_active or self._writers_waiting > 0:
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


_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def build_msgboard_asgi(
    service: Any,
    *,
    ensure_board_fn: Any = None,
    board_cls: Any = None,
    create_app_fn: Any = None,
    commit_fn: Any = None,
):
    from starlette.requests import Request
    from starlette.responses import JSONResponse

    if ensure_board_fn is None or board_cls is None or create_app_fn is None:
        from msgboard.server import Board, create_app
        from msgboard.space.app import ensure_board

        ensure_board_fn = ensure_board_fn or ensure_board
        board_cls = board_cls or Board
        create_app_fn = create_app_fn or create_app
    if commit_fn is None:
        commit_fn = state_vol.commit

    rwlock = getattr(service, "_rwlock", None)
    if rwlock is None:
        rwlock = AsyncRWLock()
        service._rwlock = rwlock

    async def asgi(scope, receive, send):
        if scope["type"] == "lifespan":
            while True:
                msg = await receive()
                if msg["type"] == "lifespan.startup":
                    async with rwlock.writer():
                        service._inner_lifespan = service._inner.router.lifespan_context(service._inner)
                        await service._inner_lifespan.__aenter__()
                    await send({"type": "lifespan.startup.complete"})
                elif msg["type"] == "lifespan.shutdown":
                    async with rwlock.writer():
                        if service._inner_lifespan is not None:
                            await service._inner_lifespan.__aexit__(None, None, None)
                            service._inner_lifespan = None
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        if scope["type"] == "http" and scope.get("path") == "/_admin/reset" and scope.get("method") == "POST":
            request = Request(scope, receive)
            token = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
            if not hmac.compare_digest(token, service.operator_token):
                await JSONResponse({"ok": False, "error": "unauthorized"}, status_code=401)(scope, receive, send)
                return
            raw = await request.body()
            try:
                body = json.loads(raw) if raw else {}
            except Exception:
                await JSONResponse({"ok": False, "error": "invalid json"}, status_code=400)(scope, receive, send)
                return
            if not isinstance(body, dict):
                await JSONResponse({"ok": False, "error": "request body must be a JSON object"}, status_code=400)(
                    scope, receive, send
                )
                return
            new_run = str(body.get("run_id") or f"run-{int(time.time())}").strip()
            if not re.fullmatch(r"[A-Za-z0-9._-]+", new_run) or new_run in (".", ".."):
                await JSONResponse({"ok": False, "error": "invalid run_id"}, status_code=400)(scope, receive, send)
                return
            wipe = bool(body.get("wipe", True))

            async with rwlock.writer():
                prev_run = service._run_id
                prev_board = service._board
                prev_inner = service._inner
                prev_lifespan = service._inner_lifespan

                if new_run != prev_run:
                    with tempfile.TemporaryDirectory(prefix="msgboard-reset-backup-") as backup_tmp:
                        backup_vol = Path(backup_tmp) / "vol"
                        backup_local = Path(backup_tmp) / "local"
                        vol_dir = service.vol_root / new_run
                        local_dir = service.local_root / new_run
                        had_vol = False
                        had_local = False
                        prev_closed = False

                        def _restore_new_dirs() -> None:
                            if local_dir.exists():
                                shutil.rmtree(local_dir, ignore_errors=True)
                            if had_local and backup_local.exists():
                                shutil.copytree(backup_local, local_dir, dirs_exist_ok=True)
                            if vol_dir.exists():
                                shutil.rmtree(vol_dir, ignore_errors=True)
                            if had_vol and backup_vol.exists():
                                shutil.copytree(backup_vol, vol_dir, dirs_exist_ok=True)

                        def _prepare_new() -> tuple[Any, Any]:
                            nonlocal had_vol, had_local
                            with service._lock:
                                had_vol = vol_dir.exists()
                                had_local = local_dir.exists()
                                if had_vol:
                                    shutil.copytree(vol_dir, backup_vol, dirs_exist_ok=True)
                                if had_local:
                                    shutil.copytree(local_dir, backup_local, dirs_exist_ok=True)
                                try:
                                    if wipe and vol_dir.exists():
                                        shutil.rmtree(vol_dir)
                                    service._run_id = new_run
                                    service._restore_and_open(ensure_board_fn, board_cls, create_app_fn)
                                    new_board = service._board
                                    new_inner = service._inner
                                    return new_board, new_inner
                                except Exception:
                                    cand_board = service._board
                                    if cand_board is not None and cand_board is not prev_board:
                                        try:
                                            cand_board.close()
                                        except Exception:
                                            pass
                                    _restore_new_dirs()
                                    raise
                                finally:
                                    service._run_id = prev_run
                                    service._board = prev_board
                                    service._inner = prev_inner

                        def _finalize_prev(new_board: Any, new_inner: Any) -> None:
                            nonlocal prev_closed
                            with service._lock:
                                service._run_id = prev_run
                                service._board = prev_board
                                service._snapshot()
                                snap_cond = getattr(service, "_snap_cond", None)
                                if snap_cond is not None:
                                    with snap_cond:
                                        service._dirty = False
                                if prev_board is not None:
                                    prev_board.close()
                                    prev_closed = True
                                service._run_id = new_run
                                service._board = new_board
                                service._inner = new_inner
                                (service.vol_root / "active_run.txt").write_text(new_run, encoding="utf-8")
                                commit_fn()

                        new_board, new_inner = await asyncio.to_thread(_prepare_new)
                        if prev_lifespan is not None:
                            try:
                                await prev_lifespan.__aexit__(None, None, None)
                            except Exception:

                                def _cleanup_new_on_exit_err() -> None:
                                    with service._lock:
                                        if new_board is not None and new_board is not prev_board:
                                            try:
                                                new_board.close()
                                            except Exception:
                                                pass
                                        _restore_new_dirs()

                                await asyncio.to_thread(_cleanup_new_on_exit_err)
                                raise
                            finally:
                                service._inner_lifespan = None
                        try:
                            await asyncio.to_thread(_finalize_prev, new_board, new_inner)
                            new_lifespan = new_inner.router.lifespan_context(new_inner)
                            await new_lifespan.__aenter__()
                        except Exception:

                            def _rollback_after_lifespan() -> None:
                                with service._lock:
                                    if new_board is not None and new_board is not prev_board:
                                        try:
                                            new_board.close()
                                        except Exception:
                                            pass
                                    _restore_new_dirs()
                                    service._run_id = prev_run
                                    if prev_closed:
                                        (service.vol_root / "active_run.txt").write_text(prev_run, encoding="utf-8")
                                        commit_fn()
                                        service._restore_and_open(ensure_board_fn, board_cls, create_app_fn)
                                    else:
                                        service._board = prev_board
                                        service._inner = prev_inner

                            await asyncio.to_thread(_rollback_after_lifespan)
                            rb_lifespan = service._inner.router.lifespan_context(service._inner)
                            await rb_lifespan.__aenter__()
                            service._inner_lifespan = rb_lifespan
                            raise
                        service._inner_lifespan = new_lifespan
                else:
                    # Same run_id: release SQLite/lock files before wiping/reopening, and restore previous board on failure.
                    with tempfile.TemporaryDirectory(prefix="msgboard-same-backup-") as backup_tmp:
                        backup_vol = Path(backup_tmp) / "vol"
                        backup_local = Path(backup_tmp) / "local"
                        vol_dir = service.vol_root / prev_run
                        local_dir = service.local_root / prev_run
                        had_vol = False
                        had_local = False
                        backup_ok = False
                        prev_closed = False

                        def _close_and_backup() -> None:
                            nonlocal had_vol, had_local, backup_ok, prev_closed
                            with service._lock:
                                service._snapshot()
                                snap_cond = getattr(service, "_snap_cond", None)
                                if snap_cond is not None:
                                    with snap_cond:
                                        service._dirty = False
                                if prev_board is not None:
                                    prev_board.close()
                                    service._board = None
                                    prev_closed = True
                                had_vol = vol_dir.exists()
                                had_local = local_dir.exists()
                                if had_vol:
                                    shutil.copytree(vol_dir, backup_vol, dirs_exist_ok=True)
                                if had_local:
                                    shutil.copytree(local_dir, backup_local, dirs_exist_ok=True)
                                backup_ok = True

                        def _reset_same() -> None:
                            with service._lock:
                                if wipe and vol_dir.exists():
                                    shutil.rmtree(vol_dir)
                                (service.vol_root / "active_run.txt").write_text(new_run, encoding="utf-8")
                                service._restore_and_open(ensure_board_fn, board_cls, create_app_fn)
                                commit_fn()

                        def _restore_same() -> None:
                            with service._lock:
                                if service._board is not None:
                                    try:
                                        service._board.close()
                                    except Exception:
                                        pass
                                    service._board = None
                                if backup_ok:
                                    if local_dir.exists():
                                        shutil.rmtree(local_dir, ignore_errors=True)
                                    if had_local and backup_local.exists():
                                        shutil.copytree(backup_local, local_dir, dirs_exist_ok=True)
                                    if vol_dir.exists():
                                        shutil.rmtree(vol_dir, ignore_errors=True)
                                    if had_vol and backup_vol.exists():
                                        shutil.copytree(backup_vol, vol_dir, dirs_exist_ok=True)
                                service._run_id = prev_run
                                (service.vol_root / "active_run.txt").write_text(prev_run, encoding="utf-8")
                                commit_fn()
                                if prev_closed or service._board is None:
                                    service._restore_and_open(ensure_board_fn, board_cls, create_app_fn)
                                else:
                                    service._board = prev_board
                                    service._inner = prev_inner

                        if prev_lifespan is not None:
                            try:
                                await prev_lifespan.__aexit__(None, None, None)
                            finally:
                                service._inner_lifespan = None
                        try:
                            await asyncio.to_thread(_close_and_backup)
                            await asyncio.to_thread(_reset_same)
                            new_lifespan = service._inner.router.lifespan_context(service._inner)
                            await new_lifespan.__aenter__()
                            service._inner_lifespan = new_lifespan
                        except Exception:
                            await asyncio.to_thread(_restore_same)
                            rb_lifespan = service._inner.router.lifespan_context(service._inner)
                            await rb_lifespan.__aenter__()
                            service._inner_lifespan = rb_lifespan
                            raise
            await JSONResponse({"ok": True, "run_id": new_run})(scope, receive, send)
            return
        method = str(scope.get("method", "GET")).upper()
        try:
            async with rwlock.reader():
                inner = service._inner
                await inner(scope, receive, send)
        finally:
            if method in _MUTATING_METHODS:
                mark_dirty = getattr(service, "_mark_dirty", None)
                if callable(mark_dirty):
                    mark_dirty()

    return asgi


@app.cls(
    image=msgboard_image,
    cpu=0.25,
    memory=256,
    max_containers=1,
    scaledown_window=60,
    volumes={"/vol": state_vol},
    secrets=[board_secret],
)
@modal.concurrent(max_inputs=100)
class MsgboardService:
    def _init_snap_state(self) -> None:
        self._stop = threading.Event()
        self._snap_cond = threading.Condition()
        self._dirty = False

    def _mark_dirty(self) -> None:
        with self._snap_cond:
            self._dirty = True
            self._snap_cond.notify_all()

    def _snap_loop(self) -> None:
        while True:
            with self._snap_cond:
                while not self._dirty and not self._stop.is_set():
                    self._snap_cond.wait()
                if self._stop.is_set():
                    return
                self._dirty = False
            ok = self._snapshot()
            if not ok:
                with self._snap_cond:
                    self._dirty = True
                if not self._stop.is_set():
                    self._stop.wait(5.0)

    def _start_snap_thread(self) -> None:
        self._snap_thread = threading.Thread(target=self._snap_loop, daemon=True)
        self._snap_thread.start()

    @modal.enter()
    def startup(self) -> None:
        from msgboard.server import Board, create_app
        from msgboard.space.app import ensure_board

        self.operator_token = os.environ["MSGBOARD_OPERATOR_TOKEN"].strip()
        self.vol_root = Path("/vol/msgboard")
        self.local_root = Path("/tmp/msgboard-data")
        self.vol_root.mkdir(parents=True, exist_ok=True)
        self.local_root.mkdir(parents=True, exist_ok=True)

        self._init_snap_state()
        self._lock = threading.RLock()
        self._rwlock = AsyncRWLock()
        self._board: Board | None = None
        self._inner: Any = None
        self._inner_lifespan: Any = None
        self._run_id = self._read_active_run()

        self._restore_and_open(ensure_board, Board, create_app)
        self._start_snap_thread()

    def _read_active_run(self) -> str:
        marker = self.vol_root / "active_run.txt"
        if marker.exists():
            return marker.read_text(encoding="utf-8").strip() or "default"
        return "default"

    def _restore_and_open(self, ensure_board, Board, create_app) -> None:
        state_vol.reload()
        vol_dir = self.vol_root / self._run_id
        local_dir = self.local_root / self._run_id
        if local_dir.exists():
            shutil.rmtree(local_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        if (vol_dir / "board.db").exists():
            shutil.copy2(vol_dir / "board.db", local_dir / "board.db")
        if (vol_dir / "blobs").exists():
            shutil.copytree(vol_dir / "blobs", local_dir / "blobs", dirs_exist_ok=True)
        ensure_board(local_dir, self.operator_token)
        self._board = Board(local_dir)
        self._inner = create_app(self._board)

    def _snapshot(self) -> bool:
        with self._lock:
            if self._board is None:
                return True
            local_dir = self.local_root / self._run_id
            vol_dir = self.vol_root / self._run_id
            try:
                _sqlite_backup(local_dir / "board.db", vol_dir / "board.db")
                if (local_dir / "blobs").exists():
                    shutil.copytree(local_dir / "blobs", vol_dir / "blobs", dirs_exist_ok=True)
                state_vol.commit()
                return True
            except Exception as exc:
                print(f"[msgboard] snapshot failed: {exc}", flush=True)
                return False

    @modal.exit()
    def shutdown(self) -> None:
        with self._snap_cond:
            self._stop.set()
            self._snap_cond.notify_all()
        snap_thread = getattr(self, "_snap_thread", None)
        if snap_thread is not None and snap_thread.is_alive():
            snap_thread.join(timeout=10.0)
        with self._snap_cond:
            still_dirty = self._dirty
            self._dirty = False
        if still_dirty:
            self._snapshot()
        with self._lock:
            if self._board is not None:
                self._board.close()
                self._board = None

    @modal.asgi_app()
    def web(self):
        return build_msgboard_asgi(self)
