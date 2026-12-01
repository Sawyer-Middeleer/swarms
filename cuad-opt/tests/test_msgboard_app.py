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


async def test_msgboard_get_does_not_dirty_and_post_triggers_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    cls = msgboard_app.MsgboardService._get_user_cls()
    svc = cls.__new__(cls)
    svc.operator_token = "fbt_operator"
    svc.vol_root = tmp_path / "vol" / "msgboard"
    svc.local_root = tmp_path / "local"
    svc.vol_root.mkdir(parents=True, exist_ok=True)
    svc.local_root.mkdir(parents=True, exist_ok=True)
    svc._run_id = "run-dirty"
    svc._init_snap_state()
    svc._lock = threading.RLock()
    svc._rwlock = msgboard_app.AsyncRWLock()
    svc._inner_lifespan = None

    local_run = svc.local_root / svc._run_id
    local_run.mkdir(parents=True, exist_ok=True)
    (local_run / "board.db").write_bytes(b"")
    svc._board = _FakeBoard(local_run, svc._run_id)

    async def _list_channels(request):
        return JSONResponse({"channels": []})

    async def _post_msg(request):
        return JSONResponse({"id": 1}, status_code=201)

    svc._inner = Starlette(
        routes=[
            Route("/v1/channels", _list_channels, methods=["GET"]),
            Route("/v1/channels/1/messages", _post_msg, methods=["POST"]),
        ]
    )

    commit_gate = threading.Event()
    commit_gate.set()
    snapshot_started = threading.Event()
    commit_events: list[int] = []
    commit_done = threading.Event()

    def fake_commit() -> None:
        snapshot_started.set()
        commit_gate.wait(timeout=3.0)
        commit_events.append(len(commit_events) + 1)
        commit_done.set()

    monkeypatch.setattr(msgboard_app, "state_vol", SimpleNamespace(commit=fake_commit, reload=lambda: None))
    monkeypatch.setattr(msgboard_app, "_sqlite_backup", lambda src, dst: dst.parent.mkdir(parents=True, exist_ok=True))

    svc._start_snap_thread()
    try:
        asgi = msgboard_app.build_msgboard_asgi(
            svc,
            ensure_board_fn=lambda *a: None,
            board_cls=_FakeBoard,
            create_app_fn=lambda b: svc._inner,
            commit_fn=fake_commit,
        )
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="https://test") as client:
            for _ in range(3):
                r = await client.get("/v1/channels")
                assert r.status_code == 200
            await asyncio.sleep(0.05)
            assert svc._dirty is False
            assert len(commit_events) == 0

            # First POST marks dirty and triggers exactly 1 snapshot.
            commit_done.clear()
            r_post = await client.post("/v1/channels/1/messages", json={"body": "hi"})
            assert r_post.status_code == 201
            assert await asyncio.to_thread(commit_done.wait, 2.0)
            assert len(commit_events) == 1
            assert svc._dirty is False

            # Concurrent mutation arriving mid-snapshot sets _dirty=True again and triggers a 2nd snapshot.
            commit_gate.clear()
            snapshot_started.clear()
            commit_done.clear()
            r_post2 = await client.post("/v1/channels/1/messages", json={"body": "second"})
            assert r_post2.status_code == 201
            assert await asyncio.to_thread(snapshot_started.wait, 2.0)

            svc._mark_dirty()
            commit_gate.set()
            deadline = asyncio.get_running_loop().time() + 2.0
            while len(commit_events) < 3 and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(0.02)
            assert len(commit_events) == 3
    finally:
        svc.shutdown()
    assert not svc._snap_thread.is_alive()
    assert svc._board is None


async def test_msgboard_cross_run_reset_commits_after_active_run_write(tmp_path: Path) -> None:
    poll_started = asyncio.Event()
    allow_poll_finish = asyncio.Event()
    allow_poll_finish.set()
    svc = _StubMsgboardService(tmp_path, poll_started, allow_poll_finish)
    svc._inner_lifespan = svc._inner.router.lifespan_context(svc._inner)
    await svc._inner_lifespan.__aenter__()

    active_at_commit: list[str] = []

    def spy_commit() -> None:
        marker = svc.vol_root / "active_run.txt"
        active_at_commit.append(marker.read_text(encoding="utf-8") if marker.exists() else "<missing>")

    asgi = msgboard_app.build_msgboard_asgi(
        svc,
        ensure_board_fn=svc._ensure_board,
        board_cls=svc._make_board,
        create_app_fn=svc._create_app,
        commit_fn=spy_commit,
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="https://test") as client:
        res = await client.post(
            "/_admin/reset",
            headers={"Authorization": f"Bearer {svc.operator_token}"},
            json={"run_id": "run-2", "wipe": True},
        )
        assert res.status_code == 200
    assert active_at_commit == ["run-2"]


def test_msgboard_shutdown_joins_thread_and_skips_clean_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    cls = msgboard_app.MsgboardService._get_user_cls()
    commits = 0

    def fake_commit() -> None:
        nonlocal commits
        commits += 1

    monkeypatch.setattr(msgboard_app, "state_vol", SimpleNamespace(commit=fake_commit, reload=lambda: None))
    monkeypatch.setattr(msgboard_app, "_sqlite_backup", lambda src, dst: dst.parent.mkdir(parents=True, exist_ok=True))

    # Case 1: Clean shutdown skips commit.
    svc1 = cls.__new__(cls)
    svc1.vol_root = tmp_path / "vol1"
    svc1.local_root = tmp_path / "loc1"
    svc1._run_id = "r1"
    (svc1.local_root / "r1").mkdir(parents=True)
    (svc1.local_root / "r1" / "board.db").write_bytes(b"")
    svc1._init_snap_state()
    svc1._lock = threading.RLock()
    svc1._board = _FakeBoard(svc1.local_root / "r1", "r1")
    svc1._start_snap_thread()
    svc1.shutdown()
    assert not svc1._snap_thread.is_alive()
    assert commits == 0
    assert svc1._board is None

    # Case 2: Unflushed dirty state when shutdown triggers flushes once before closing board.
    svc2 = cls.__new__(cls)
    svc2.vol_root = tmp_path / "vol2"
    svc2.local_root = tmp_path / "loc2"
    svc2._run_id = "r2"
    (svc2.local_root / "r2").mkdir(parents=True)
    (svc2.local_root / "r2" / "board.db").write_bytes(b"")
    svc2._init_snap_state()
    svc2._lock = threading.RLock()
    board2 = _FakeBoard(svc2.local_root / "r2", "r2")
    svc2._board = board2
    svc2._dirty = True
    svc2._snap_thread = None
    svc2.shutdown()
    assert commits == 1
    assert board2.closed is True
    assert svc2._board is None


def test_msgboard_service_resource_specs() -> None:
    import inspect

    from modal._utils.async_utils import synchronizer

    fn = synchronizer._translate_in(msgboard_app.MsgboardService._get_class_service_function())
    info = fn._function_info
    autoscaler = inspect.getclosurevars(fn._load).nonlocals["autoscaler_settings"]
    assert info.cpu == pytest.approx(0.25)
    assert info.memory_mib == 256
    assert autoscaler.scaledown_window == 60
    assert autoscaler.max_containers == 1


def test_msgboard_shutdown_retries_inflight_failed_snapshot_before_closing_board(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time
    from types import SimpleNamespace

    cls = msgboard_app.MsgboardService._get_user_cls()
    svc = cls.__new__(cls)
    svc.vol_root = tmp_path / "vol"
    svc.local_root = tmp_path / "local"
    svc._run_id = "run-retry"
    (svc.local_root / svc._run_id).mkdir(parents=True)
    (svc.local_root / svc._run_id / "board.db").write_bytes(b"")
    svc._init_snap_state()
    svc._lock = threading.RLock()
    board = _FakeBoard(svc.local_root / svc._run_id, svc._run_id)
    svc._board = board

    first_snap_started = threading.Event()
    allow_first_snap_finish = threading.Event()
    commit_calls: list[str] = []

    def flaky_commit() -> None:
        if not commit_calls:
            commit_calls.append("fail")
            first_snap_started.set()
            assert allow_first_snap_finish.wait(timeout=3.0)
            raise RuntimeError("transient snapshot commit failure")
        assert not board.closed, "board closed before shutdown retried failed snapshot"
        commit_calls.append("ok")

    monkeypatch.setattr(msgboard_app, "state_vol", SimpleNamespace(commit=flaky_commit, reload=lambda: None))
    monkeypatch.setattr(msgboard_app, "_sqlite_backup", lambda src, dst: dst.parent.mkdir(parents=True, exist_ok=True))

    svc._start_snap_thread()
    svc._mark_dirty()
    assert first_snap_started.wait(timeout=2.0)

    shutdown_thread = threading.Thread(target=svc.shutdown)
    shutdown_thread.start()
    deadline = time.monotonic() + 2.0
    while not svc._stop.is_set() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert svc._stop.is_set()

    allow_first_snap_finish.set()
    shutdown_thread.join(timeout=5.0)
    assert not shutdown_thread.is_alive()
    assert not svc._snap_thread.is_alive()
    assert commit_calls == ["fail", "ok"]
    assert board.closed is True
    assert svc._board is None
    assert svc._dirty is False


async def test_msgboard_same_run_reset_rollback_commits_restored_volume_on_lifespan_failure(
    tmp_path: Path,
) -> None:
    poll_started = asyncio.Event()
    allow_poll_finish = asyncio.Event()
    allow_poll_finish.set()
    svc = _StubMsgboardService(tmp_path, poll_started, allow_poll_finish)

    vol_dir = svc.vol_root / "run-1"
    vol_dir.mkdir(parents=True, exist_ok=True)
    (vol_dir / "board.db").write_bytes(b"original-board-state")
    (svc.vol_root / "active_run.txt").write_text("run-1", encoding="utf-8")

    enter_count = 0

    def failing_enter_create_app(board: _FakeBoard) -> Starlette:
        @asynccontextmanager
        async def lifespan(app: Starlette):
            nonlocal enter_count
            enter_count += 1
            if enter_count == 2:
                raise RuntimeError("simulated new_lifespan.__aenter__ failure")
            yield

        async def activity(request):
            assert not board.closed
            return JSONResponse({"ok": True, "board": board.name})

        return Starlette(routes=[Route("/v1/activity", activity, methods=["GET"])], lifespan=lifespan)

    svc._inner = failing_enter_create_app(svc._board)
    svc._inner_lifespan = svc._inner.router.lifespan_context(svc._inner)
    await svc._inner_lifespan.__aenter__()

    commit_snapshots: list[tuple[str, bool, bytes | None]] = []

    def spy_commit() -> None:
        db_file = vol_dir / "board.db"
        active = (svc.vol_root / "active_run.txt").read_text(encoding="utf-8")
        commit_snapshots.append((active, db_file.exists(), db_file.read_bytes() if db_file.exists() else None))

    asgi = msgboard_app.build_msgboard_asgi(
        svc,
        ensure_board_fn=svc._ensure_board,
        board_cls=svc._make_board,
        create_app_fn=failing_enter_create_app,
        commit_fn=spy_commit,
    )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="https://test") as client:
        with pytest.raises(RuntimeError, match="simulated new_lifespan.__aenter__ failure"):
            await client.post(
                "/_admin/reset",
                headers={"Authorization": f"Bearer {svc.operator_token}"},
                json={"run_id": "run-1", "wipe": True},
            )

        assert commit_snapshots == [
            ("run-1", False, None),
            ("run-1", True, b"original-board-state"),
        ]
        assert svc._run_id == "run-1"
        assert svc._board is not None and svc._board.closed is False
        act = await client.get("/v1/activity")
        assert act.status_code == 200 and act.json() == {"ok": True, "board": "run-1"}


async def test_msgboard_cross_run_reset_rollback_commits_before_restore_on_lifespan_failure(
    tmp_path: Path,
) -> None:
    poll_started = asyncio.Event()
    allow_poll_finish = asyncio.Event()
    allow_poll_finish.set()
    svc = _StubMsgboardService(tmp_path, poll_started, allow_poll_finish)

    vol_dir = svc.vol_root / "run-1"
    vol_dir.mkdir(parents=True, exist_ok=True)
    (vol_dir / "board.db").write_bytes(b"run1-state")
    (svc.vol_root / "active_run.txt").write_text("run-1", encoding="utf-8")

    created_boards: dict[str, list[_FakeBoard]] = {}
    orig_make_board = svc._make_board

    def tracked_make_board(local_dir: Path) -> _FakeBoard:
        board = orig_make_board(local_dir)
        created_boards.setdefault(svc._run_id, []).append(board)
        return board

    enter_count = 0

    def failing_enter_create_app(board: _FakeBoard) -> Starlette:
        @asynccontextmanager
        async def lifespan(app: Starlette):
            nonlocal enter_count
            enter_count += 1
            if enter_count == 2:
                raise RuntimeError("simulated new_lifespan.__aenter__ failure")
            yield

        async def activity(request):
            assert not board.closed
            return JSONResponse({"ok": True, "board": board.name})

        return Starlette(routes=[Route("/v1/activity", activity, methods=["GET"])], lifespan=lifespan)

    old_board = svc._board
    assert old_board is not None
    svc._inner = failing_enter_create_app(old_board)
    svc._inner_lifespan = svc._inner.router.lifespan_context(svc._inner)
    await svc._inner_lifespan.__aenter__()

    committed_active = "run-1"
    trace: list[tuple[str, str, str]] = []
    orig_restore_and_open = svc._restore_and_open

    def spy_commit() -> None:
        nonlocal committed_active
        committed_active = (svc.vol_root / "active_run.txt").read_text(encoding="utf-8")
        trace.append(("commit", svc._run_id, committed_active))

    def spy_restore_and_open(ensure_board_fn: Any, board_cls: Any, create_app_fn: Any) -> None:
        trace.append(("restore_and_open", svc._run_id, committed_active))
        orig_restore_and_open(ensure_board_fn, board_cls, create_app_fn)

    svc._restore_and_open = spy_restore_and_open  # type: ignore[method-assign]

    asgi = msgboard_app.build_msgboard_asgi(
        svc,
        ensure_board_fn=svc._ensure_board,
        board_cls=tracked_make_board,
        create_app_fn=failing_enter_create_app,
        commit_fn=spy_commit,
    )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="https://test") as client:
        with pytest.raises(RuntimeError, match="simulated new_lifespan.__aenter__ failure"):
            await client.post(
                "/_admin/reset",
                headers={"Authorization": f"Bearer {svc.operator_token}"},
                json={"run_id": "run-2", "wipe": True},
            )

        assert trace == [
            ("restore_and_open", "run-2", "run-1"),
            ("commit", "run-2", "run-2"),
            ("commit", "run-1", "run-1"),
            ("restore_and_open", "run-1", "run-1"),
        ]
        assert old_board.closed is True
        assert len(created_boards["run-2"]) == 1
        assert created_boards["run-2"][0].closed is True
        assert svc._run_id == "run-1"
        assert svc._board is not None and svc._board.closed is False
        assert (svc.vol_root / "active_run.txt").read_text(encoding="utf-8") == "run-1"
        act = await client.get("/v1/activity")
        assert act.status_code == 200 and act.json() == {"ok": True, "board": "run-1"}
