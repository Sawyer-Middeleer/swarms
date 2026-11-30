"""Unit tests for infra/msgboard_app.py reset vs request dispatch synchronization."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

_MSGBOARD_APP_PATH = Path(__file__).resolve().parents[2] / "infra" / "msgboard_app.py"
_SPEC = importlib.util.spec_from_file_location("swarms_infra_msgboard_app", _MSGBOARD_APP_PATH)
assert _SPEC is not None and _SPEC.loader is not None
msgboard_app = importlib.util.module_from_spec(_SPEC)
sys.modules["swarms_infra_msgboard_app"] = msgboard_app
_SPEC.loader.exec_module(msgboard_app)


class _FakeBoard:
    def __init__(self, board_dir: Path, name: str) -> None:
        self.board_dir = board_dir
        self.name = name
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _StubMsgboardService:
    def __init__(self, tmp_path: Path, poll_started: asyncio.Event, allow_poll_finish: asyncio.Event) -> None:
        self.operator_token = "fbt_operator"
        self.vol_root = tmp_path / "vol"
        self.local_root = tmp_path / "local"
        self.vol_root.mkdir(parents=True, exist_ok=True)
        self.local_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._rwlock = msgboard_app.AsyncRWLock()
        self._run_id = "run-1"
        self._board: _FakeBoard | None = None
        self._inner: Any = None
        self._inner_lifespan: Any = None
        self.events: list[str] = []
        self._poll_started = poll_started
        self._allow_poll_finish = allow_poll_finish
        self._restore_and_open(self._ensure_board, self._make_board, self._create_app)

    def _ensure_board(self, local_dir: Path, operator_token: str) -> None:
        local_dir.mkdir(parents=True, exist_ok=True)

    def _make_board(self, local_dir: Path) -> _FakeBoard:
        return _FakeBoard(local_dir, self._run_id)

    def _create_app(self, board: _FakeBoard) -> Starlette:
        events = self.events
        poll_started = self._poll_started
        allow_poll_finish = self._allow_poll_finish

        @asynccontextmanager
        async def lifespan(app: Starlette):
            events.append(f"enter:{board.name}")
            try:
                yield
            finally:
                events.append(f"exit:{board.name}")

        async def activity(request):
            assert not board.closed, f"request touched closed board {board.name}"
            if board.name == "run-1":
                poll_started.set()
                await allow_poll_finish.wait()
            assert not board.closed, f"board {board.name} closed mid-request!"
            return JSONResponse({"ok": True, "board": board.name})

        return Starlette(
            routes=[Route("/v1/activity", activity, methods=["GET"])],
            lifespan=lifespan,
        )

    def _restore_and_open(self, ensure_board_fn: Any, board_cls: Any, create_app_fn: Any) -> None:
        local_dir = self.local_root / self._run_id
        ensure_board_fn(local_dir, self.operator_token)
        self._board = board_cls(local_dir)
        self._inner = create_app_fn(self._board)

    def _snapshot(self) -> None:
        self.events.append(f"snapshot:{self._run_id}")


async def test_msgboard_reset_waits_for_inflight_request_before_closing_board(tmp_path: Path) -> None:
    poll_started = asyncio.Event()
    allow_poll_finish = asyncio.Event()
    svc = _StubMsgboardService(tmp_path, poll_started, allow_poll_finish)

    # Simulate initial ASGI lifespan startup.
    svc._inner_lifespan = svc._inner.router.lifespan_context(svc._inner)
    await svc._inner_lifespan.__aenter__()

    committed: list[str] = []
    asgi = msgboard_app.build_msgboard_asgi(
        svc,
        ensure_board_fn=svc._ensure_board,
        board_cls=svc._make_board,
        create_app_fn=svc._create_app,
        commit_fn=lambda: committed.append(svc._run_id),
    )

    old_board = svc._board
    assert old_board is not None

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="https://test") as client:
        inflight_req = asyncio.create_task(client.get("/v1/activity"))
        await poll_started.wait()

        # Queue /_admin/reset while /v1/activity is active.
        reset_req = asyncio.create_task(
            client.post(
                "/_admin/reset",
                headers={"Authorization": f"Bearer {svc.operator_token}"},
                json={"run_id": "run-2", "wipe": True},
            )
        )
        await asyncio.sleep(0.05)
        assert not reset_req.done()
        assert not old_board.closed, "board closed while in-flight request was active"
        assert "exit:run-1" not in svc.events

        # Subsequent request while reset is queued must wait for reset rather than touching dying board-1.
        queued_req = asyncio.create_task(client.get("/v1/activity"))
        await asyncio.sleep(0.03)
        assert not queued_req.done()

        # Allow the first request to complete -> reset tears down run-1, opens run-2 -> queued_req hits run-2.
        allow_poll_finish.set()
        r1 = await inflight_req
        r_reset = await reset_req
        r2 = await queued_req

    assert r1.status_code == 200
    assert r1.json() == {"ok": True, "board": "run-1"}
    assert r_reset.status_code == 200
    assert r_reset.json() == {"ok": True, "run_id": "run-2"}
    assert r2.status_code == 200
    assert r2.json() == {"ok": True, "board": "run-2"}
    assert old_board.closed is True
    assert committed == ["run-2"]
    assert svc.events == ["enter:run-1", "exit:run-1", "snapshot:run-1", "enter:run-2"]
