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
import pytest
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
        self._park_runs: set[str] = {"run-1"}
        self._restore_and_open(self._ensure_board, self._make_board, self._create_app)

    def _ensure_board(self, local_dir: Path, operator_token: str) -> None:
        local_dir.mkdir(parents=True, exist_ok=True)

    def _make_board(self, local_dir: Path) -> _FakeBoard:
        return _FakeBoard(local_dir, self._run_id)

    def _create_app(self, board: _FakeBoard) -> Starlette:
        events = self.events
        svc = self

        @asynccontextmanager
        async def lifespan(app: Starlette):
            events.append(f"enter:{board.name}")
            try:
                yield
            finally:
                events.append(f"exit:{board.name}")

        async def activity(request):
            assert not board.closed, f"request touched closed board {board.name}"
            if board.name in svc._park_runs:
                svc._poll_started.set()
                await svc._allow_poll_finish.wait()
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


async def test_failed_msgboard_reset_preserves_active_board_for_new_and_same_run_id(tmp_path: Path) -> None:
    poll_started = asyncio.Event()
    allow_poll_finish = asyncio.Event()
    allow_poll_finish.set()
    svc = _StubMsgboardService(tmp_path, poll_started, allow_poll_finish)

    svc._inner_lifespan = svc._inner.router.lifespan_context(svc._inner)
    await svc._inner_lifespan.__aenter__()

    fail_on_run: dict[str, int] = {"broken-run": 1, "run-1": 0}

    def guarded_ensure_board(local_dir: Path, operator_token: str) -> None:
        run_name = local_dir.name
        if fail_on_run.get(run_name, 0) > 0:
            fail_on_run[run_name] -= 1
            raise RuntimeError(f"simulated ensure_board failure for {run_name}")
        svc._ensure_board(local_dir, operator_token)

    asgi = msgboard_app.build_msgboard_asgi(
        svc,
        ensure_board_fn=guarded_ensure_board,
        board_cls=svc._make_board,
        create_app_fn=svc._create_app,
        commit_fn=lambda: None,
    )

    old_board = svc._board
    assert old_board is not None

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="https://test") as client:
        # 1. Failure resetting to a different run_id must leave old board & lifespan untouched.
        with pytest.raises(RuntimeError, match="simulated ensure_board failure for broken-run"):
            await client.post(
                "/_admin/reset",
                headers={"Authorization": f"Bearer {svc.operator_token}"},
                json={"run_id": "broken-run", "wipe": True},
            )

        assert svc._run_id == "run-1"
        assert svc._board is old_board
        assert old_board.closed is False
        assert "exit:run-1" not in svc.events
        assert not (svc.vol_root / "active_run.txt").exists()

        act1 = await client.get("/v1/activity")
        assert act1.status_code == 200
        assert act1.json() == {"ok": True, "board": "run-1"}

        # 2. Failure resetting the SAME run_id must roll back and re-open run-1 cleanly (never 500 board closed).
        fail_on_run["run-1"] = 1
        with pytest.raises(RuntimeError, match="simulated ensure_board failure for run-1"):
            await client.post(
                "/_admin/reset",
                headers={"Authorization": f"Bearer {svc.operator_token}"},
                json={"run_id": "run-1", "wipe": True},
            )

        assert svc._run_id == "run-1"
        assert svc._board is not None and svc._board.closed is False
        act2 = await client.get("/v1/activity")
        assert act2.status_code == 200
        assert act2.json() == {"ok": True, "board": "run-1"}


async def test_concurrent_msgboard_resets_serialize_and_close_intermediate_boards(tmp_path: Path) -> None:
    poll_started = asyncio.Event()
    allow_poll_finish = asyncio.Event()
    created_boards: dict[str, list[_FakeBoard]] = {}

    svc = _StubMsgboardService(tmp_path, poll_started, allow_poll_finish)
    assert svc._board is not None
    created_boards.setdefault("run-1", []).append(svc._board)

    def tracking_make_board(local_dir: Path) -> _FakeBoard:
        b = svc._make_board(local_dir)
        created_boards.setdefault(b.name, []).append(b)
        return b

    svc._inner_lifespan = svc._inner.router.lifespan_context(svc._inner)
    await svc._inner_lifespan.__aenter__()

    committed: list[str] = []
    asgi = msgboard_app.build_msgboard_asgi(
        svc,
        ensure_board_fn=svc._ensure_board,
        board_cls=tracking_make_board,
        create_app_fn=svc._create_app,
        commit_fn=lambda: committed.append(svc._run_id),
    )

    headers = {"Authorization": f"Bearer {svc.operator_token}"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="https://test") as client:
        # Part A: Cross-run concurrent resets (run-1 -> run-2 and -> run-3).
        inflight = asyncio.create_task(client.get("/v1/activity"))
        await poll_started.wait()

        r_reset_2 = asyncio.create_task(client.post("/_admin/reset", headers=headers, json={"run_id": "run-2"}))
        r_reset_3 = asyncio.create_task(client.post("/_admin/reset", headers=headers, json={"run_id": "run-3"}))
        await asyncio.sleep(0.05)
        assert svc._rwlock._writers_waiting == 2

        allow_poll_finish.set()
        r_inf, res2, res3 = await asyncio.gather(inflight, r_reset_2, r_reset_3)

        assert r_inf.status_code == 200 and r_inf.json() == {"ok": True, "board": "run-1"}
        assert res2.status_code == 200 and res2.json() == {"ok": True, "run_id": "run-2"}
        assert res3.status_code == 200 and res3.json() == {"ok": True, "run_id": "run-3"}
        assert svc._run_id == "run-3"
        assert created_boards["run-1"][0].closed is True
        assert created_boards["run-2"][0].closed is True
        assert created_boards["run-3"][0].closed is False
        assert committed == ["run-2", "run-3"]
        assert svc.events == [
            "enter:run-1",
            "exit:run-1",
            "snapshot:run-1",
            "enter:run-2",
            "exit:run-2",
            "snapshot:run-2",
            "enter:run-3",
        ]
        act_a = await client.get("/v1/activity")
        assert act_a.status_code == 200 and act_a.json() == {"ok": True, "board": "run-3"}

        # Part B: Concurrent same-target resets (run-3 -> run-4 and -> run-4).
        poll_started.clear()
        allow_poll_finish.clear()
        svc._park_runs.add("run-3")

        inflight_3 = asyncio.create_task(client.get("/v1/activity"))
        await poll_started.wait()

        r_reset_4a = asyncio.create_task(client.post("/_admin/reset", headers=headers, json={"run_id": "run-4"}))
        r_reset_4b = asyncio.create_task(client.post("/_admin/reset", headers=headers, json={"run_id": "run-4"}))
        await asyncio.sleep(0.05)
        assert svc._rwlock._writers_waiting == 2

        allow_poll_finish.set()
        r_inf_3, res4a, res4b = await asyncio.gather(inflight_3, r_reset_4a, r_reset_4b)

        assert r_inf_3.status_code == 200 and r_inf_3.json() == {"ok": True, "board": "run-3"}
        assert res4a.status_code == 200 and res4a.json() == {"ok": True, "run_id": "run-4"}
        assert res4b.status_code == 200 and res4b.json() == {"ok": True, "run_id": "run-4"}
        assert len(created_boards["run-4"]) == 2
        assert created_boards["run-4"][0].closed is True
        assert created_boards["run-4"][1].closed is False
        assert svc._board is created_boards["run-4"][1]
        assert svc.events[-4:] == ["enter:run-4", "exit:run-4", "snapshot:run-4", "enter:run-4"]
        act_b = await client.get("/v1/activity")
        assert act_b.status_code == 200 and act_b.json() == {"ok": True, "board": "run-4"}

        # Part C: Concurrent return-to-prior run_id (run-4 -> run-5 and -> run-4).
        poll_started.clear()
        allow_poll_finish.clear()
        svc._park_runs.add("run-4")

        inflight_4 = asyncio.create_task(client.get("/v1/activity"))
        await poll_started.wait()

        r_reset_5 = asyncio.create_task(client.post("/_admin/reset", headers=headers, json={"run_id": "run-5"}))
        r_reset_back = asyncio.create_task(client.post("/_admin/reset", headers=headers, json={"run_id": "run-4"}))
        await asyncio.sleep(0.05)
        assert svc._rwlock._writers_waiting == 2

        allow_poll_finish.set()
        r_inf_4, res5, res_back = await asyncio.gather(inflight_4, r_reset_5, r_reset_back)

        assert r_inf_4.status_code == 200 and r_inf_4.json() == {"ok": True, "board": "run-4"}
        assert res5.status_code == 200 and res5.json() == {"ok": True, "run_id": "run-5"}
        assert res_back.status_code == 200 and res_back.json() == {"ok": True, "run_id": "run-4"}
        assert created_boards["run-5"][0].closed is True
        assert created_boards["run-4"][2].closed is False
        assert svc._run_id == "run-4"
        act_c = await client.get("/v1/activity")
        assert act_c.status_code == 200 and act_c.json() == {"ok": True, "board": "run-4"}


async def test_concurrent_msgboard_reset_second_failure_preserves_first_reset_board(tmp_path: Path) -> None:
    poll_started = asyncio.Event()
    allow_poll_finish = asyncio.Event()
    created_boards: dict[str, list[_FakeBoard]] = {}

    svc = _StubMsgboardService(tmp_path, poll_started, allow_poll_finish)
    assert svc._board is not None
    created_boards.setdefault("run-1", []).append(svc._board)

    def tracking_make_board(local_dir: Path) -> _FakeBoard:
        b = svc._make_board(local_dir)
        created_boards.setdefault(b.name, []).append(b)
        return b

    ensure_calls: dict[str, int] = {}
    fail_on_call: dict[str, set[int]] = {"broken-run": {1}, "run-2": {2}}

    def guarded_ensure_board(local_dir: Path, operator_token: str) -> None:
        run_name = local_dir.name
        call_num = ensure_calls.get(run_name, 0) + 1
        ensure_calls[run_name] = call_num
        if call_num in fail_on_call.get(run_name, set()):
            raise RuntimeError(f"simulated ensure_board failure for {run_name} call {call_num}")
        svc._ensure_board(local_dir, operator_token)

    svc._inner_lifespan = svc._inner.router.lifespan_context(svc._inner)
    await svc._inner_lifespan.__aenter__()

    asgi = msgboard_app.build_msgboard_asgi(
        svc,
        ensure_board_fn=guarded_ensure_board,
        board_cls=tracking_make_board,
        create_app_fn=svc._create_app,
        commit_fn=lambda: None,
    )

    headers = {"Authorization": f"Bearer {svc.operator_token}"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="https://test") as client:
        # 1. Concurrent run-1 -> run-2 (succeeds) and -> broken-run (fails).
        inflight = asyncio.create_task(client.get("/v1/activity"))
        await poll_started.wait()

        r1 = asyncio.create_task(client.post("/_admin/reset", headers=headers, json={"run_id": "run-2"}))
        r2 = asyncio.create_task(client.post("/_admin/reset", headers=headers, json={"run_id": "broken-run"}))
        await asyncio.sleep(0.05)
        assert svc._rwlock._writers_waiting == 2

        allow_poll_finish.set()
        r_inf, res1 = await asyncio.gather(inflight, r1)
        assert r_inf.status_code == 200
        assert res1.status_code == 200 and res1.json() == {"ok": True, "run_id": "run-2"}
        with pytest.raises(RuntimeError, match="simulated ensure_board failure for broken-run"):
            await r2

        assert svc._run_id == "run-2"
        assert svc._board is created_boards["run-2"][0]
        assert created_boards["run-1"][0].closed is True
        assert created_boards["run-2"][0].closed is False
        assert svc._inner_lifespan is not None
        assert svc._rwlock._writer_active is False
        assert svc._rwlock._writers_waiting == 0
        act1 = await client.get("/v1/activity")
        assert act1.status_code == 200 and act1.json() == {"ok": True, "board": "run-2"}

        # 2. Concurrent same-run reset: run-2 -> run-2 (succeeds, call #2? reset counter) vs run-2 (fails, rollback re-opens).
        ensure_calls["run-2"] = 0
        fail_on_call["run-2"] = {2}
        poll_started.clear()
        allow_poll_finish.clear()
        svc._park_runs.add("run-2")

        inflight_2 = asyncio.create_task(client.get("/v1/activity"))
        await poll_started.wait()

        r3 = asyncio.create_task(client.post("/_admin/reset", headers=headers, json={"run_id": "run-2"}))
        r4 = asyncio.create_task(client.post("/_admin/reset", headers=headers, json={"run_id": "run-2"}))
        await asyncio.sleep(0.05)
        assert svc._rwlock._writers_waiting == 2

        allow_poll_finish.set()
        r_inf_2, res3 = await asyncio.gather(inflight_2, r3)
        assert r_inf_2.status_code == 200
        assert res3.status_code == 200 and res3.json() == {"ok": True, "run_id": "run-2"}
        with pytest.raises(RuntimeError, match="simulated ensure_board failure for run-2 call 2"):
            await r4

        assert svc._run_id == "run-2"
        assert svc._board is not None and svc._board.closed is False
        assert svc._inner_lifespan is not None
        assert svc._rwlock._writer_active is False
        assert svc._rwlock._writers_waiting == 0
        act2 = await client.get("/v1/activity")
        assert act2.status_code == 200 and act2.json() == {"ok": True, "board": "run-2"}

        # Follow-up reset to run-3 succeeds cleanly.
        res_next = await client.post("/_admin/reset", headers=headers, json={"run_id": "run-3"})
        assert res_next.status_code == 200 and res_next.json() == {"ok": True, "run_id": "run-3"}


async def test_msgboard_reset_cleans_up_when_prev_lifespan_aexit_fails(tmp_path: Path) -> None:
    poll_started = asyncio.Event()
    allow_poll_finish = asyncio.Event()
    allow_poll_finish.set()
    created_boards: dict[str, list[_FakeBoard]] = {}

    svc = _StubMsgboardService(tmp_path, poll_started, allow_poll_finish)
    old_board = svc._board
    assert old_board is not None
    created_boards.setdefault("run-1", []).append(old_board)

    def tracking_make_board(local_dir: Path) -> _FakeBoard:
        b = svc._make_board(local_dir)
        created_boards.setdefault(b.name, []).append(b)
        return b

    def failing_exit_create_app(board: _FakeBoard) -> Starlette:
        @asynccontextmanager
        async def lifespan(app: Starlette):
            svc.events.append(f"enter:{board.name}")
            try:
                yield
            finally:
                svc.events.append(f"exit:{board.name}")
                if board.name == "run-1":
                    raise RuntimeError("simulated lifespan exit failure")

        async def activity(request):
            assert not board.closed, f"request touched closed board {board.name}"
            return JSONResponse({"ok": True, "board": board.name})

        return Starlette(routes=[Route("/v1/activity", activity, methods=["GET"])], lifespan=lifespan)

    svc._inner = failing_exit_create_app(old_board)
    svc._inner_lifespan = svc._inner.router.lifespan_context(svc._inner)
    await svc._inner_lifespan.__aenter__()

    asgi = msgboard_app.build_msgboard_asgi(
        svc,
        ensure_board_fn=svc._ensure_board,
        board_cls=tracking_make_board,
        create_app_fn=failing_exit_create_app,
        commit_fn=lambda: None,
    )

    headers = {"Authorization": f"Bearer {svc.operator_token}"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="https://test") as client:
        with pytest.raises(RuntimeError, match="simulated lifespan exit failure"):
            await client.post("/_admin/reset", headers=headers, json={"run_id": "run-2"})

        assert svc._run_id == "run-1"
        assert svc._board is old_board
        assert old_board.closed is False
        assert created_boards["run-2"][0].closed is True
        assert svc._inner_lifespan is None

        act = await client.get("/v1/activity")
        assert act.status_code == 200 and act.json() == {"ok": True, "board": "run-1"}

        # Subsequent reset succeeds without re-invoking the broken run-1 lifespan.
        res_retry = await client.post("/_admin/reset", headers=headers, json={"run_id": "run-2"})
        assert res_retry.status_code == 200 and res_retry.json() == {"ok": True, "run_id": "run-2"}
        assert svc._run_id == "run-2"
        assert old_board.closed is True
        assert created_boards["run-2"][1].closed is False
        assert svc._inner_lifespan is not None
