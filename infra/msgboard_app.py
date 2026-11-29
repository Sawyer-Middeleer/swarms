"""Shared Modal App (`swarm-msgboard`): single-writer Msgboard ASGI host.

Deploy from `/Users/sawmid/swarms/infra` (or via `setup_msgboard.py`):
    uv run modal deploy msgboard_app.py

Required Modal Secret (`swarm-msgboard-secrets`):
    MSGBOARD_OPERATOR_TOKEN - valid msgboard operator token (`fbt_...`)
"""

from __future__ import annotations

import hmac
import json
import os
import shutil
import sqlite3
import threading
import time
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


@app.cls(
    image=msgboard_image,
    cpu=1.0,
    memory=1024,
    max_containers=1,
    scaledown_window=300,
    volumes={"/vol": state_vol},
    secrets=[board_secret],
)
@modal.concurrent(max_inputs=100)
class MsgboardService:
    @modal.enter()
    def startup(self) -> None:
        from msgboard.server import Board, create_app
        from msgboard.space.app import ensure_board

        self.operator_token = os.environ["MSGBOARD_OPERATOR_TOKEN"].strip()
        self.vol_root = Path("/vol/msgboard")
        self.local_root = Path("/tmp/msgboard-data")
        self.vol_root.mkdir(parents=True, exist_ok=True)
        self.local_root.mkdir(parents=True, exist_ok=True)

        self._stop = threading.Event()
        self._lock = threading.RLock()
        self._board: Board | None = None
        self._inner: Any = None
        self._inner_lifespan: Any = None
        self._run_id = self._read_active_run()

        self._restore_and_open(ensure_board, Board, create_app)

        def _snap_loop() -> None:
            while not self._stop.wait(15.0):
                self._snapshot()

        self._snap_thread = threading.Thread(target=_snap_loop, daemon=True)
        self._snap_thread.start()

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

    def _snapshot(self) -> None:
        with self._lock:
            if self._board is None:
                return
            local_dir = self.local_root / self._run_id
            vol_dir = self.vol_root / self._run_id
            try:
                _sqlite_backup(local_dir / "board.db", vol_dir / "board.db")
                if (local_dir / "blobs").exists():
                    shutil.copytree(local_dir / "blobs", vol_dir / "blobs", dirs_exist_ok=True)
                state_vol.commit()
            except Exception as exc:
                print(f"[msgboard] snapshot failed: {exc}", flush=True)

    @modal.exit()
    def shutdown(self) -> None:
        self._stop.set()
        self._snapshot()
        with self._lock:
            if self._board is not None:
                self._board.close()
                self._board = None

    @modal.asgi_app()
    def web(self):
        from msgboard.server import Board, create_app
        from msgboard.space.app import ensure_board
        from starlette.requests import Request
        from starlette.responses import JSONResponse

        service = self

        async def asgi(scope, receive, send):
            if scope["type"] == "lifespan":
                while True:
                    msg = await receive()
                    if msg["type"] == "lifespan.startup":
                        service._inner_lifespan = service._inner.router.lifespan_context(service._inner)
                        await service._inner_lifespan.__aenter__()
                        await send({"type": "lifespan.startup.complete"})
                    elif msg["type"] == "lifespan.shutdown":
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
                body = json.loads(raw) if raw else {}
                new_run = str(body.get("run_id") or f"run-{int(time.time())}").strip()
                wipe = bool(body.get("wipe", True))
                if service._inner_lifespan is not None:
                    await service._inner_lifespan.__aexit__(None, None, None)
                    service._inner_lifespan = None
                with service._lock:
                    service._snapshot()
                    if service._board is not None:
                        service._board.close()
                    service._run_id = new_run
                    (service.vol_root / "active_run.txt").write_text(new_run, encoding="utf-8")
                    vol_dir = service.vol_root / new_run
                    if wipe and vol_dir.exists():
                        shutil.rmtree(vol_dir)
                    service._restore_and_open(ensure_board, Board, create_app)
                    state_vol.commit()
                service._inner_lifespan = service._inner.router.lifespan_context(service._inner)
                await service._inner_lifespan.__aenter__()
                await JSONResponse({"ok": True, "run_id": new_run})(scope, receive, send)
                return
            await service._inner(scope, receive, send)

        return asgi
