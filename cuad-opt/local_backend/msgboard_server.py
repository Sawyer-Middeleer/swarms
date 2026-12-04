"""Local Msgboard ASGI host wrapping `infra.msgboard_app.build_msgboard_asgi` (Slice 6).

Stores SQLite state under `cuad-opt/local_state/msgboard/` and preserves full
`/_admin/reset` parity with Modal `swarm-msgboard` with zero edits to `infra/`.
"""

from __future__ import annotations

import base64
import importlib.util
import secrets
import shutil
import sqlite3
import sys
import threading
import types
from pathlib import Path
from typing import Any

DEFAULT_MSGBOARD_PORT = 8782

_SWARMS_ROOT = Path(__file__).resolve().parents[2]
_MSGBOARD_SRC = _SWARMS_ROOT / "msgboard" / "src"
_INFRA_MSGBOARD_APP = _SWARMS_ROOT / "infra" / "msgboard_app.py"


def generate_operator_token() -> str:
    """Generate a valid Msgboard operator token (`fbt_<16hex>.<urlsafe_b64_32B>`)."""
    cred_id = secrets.token_hex(8)
    secret = secrets.token_bytes(32)
    secret_text = base64.urlsafe_b64encode(secret).rstrip(b"=").decode("ascii")
    return f"fbt_{cred_id}.{secret_text}"


def _ensure_fcntl_compat() -> None:
    """Provide a minimal `msvcrt`-backed `fcntl.flock` shim on Windows for `msgboard.server`."""
    try:
        import fcntl  # noqa: F401

        return
    except ModuleNotFoundError:
        pass

    import msvcrt

    shim = types.ModuleType("fcntl")
    shim.LOCK_SH = 1  # type: ignore[attr-defined]
    shim.LOCK_EX = 2  # type: ignore[attr-defined]
    shim.LOCK_NB = 4  # type: ignore[attr-defined]
    shim.LOCK_UN = 8  # type: ignore[attr-defined]

    def _flock(fd_or_file: Any, operation: int) -> None:
        fh = fd_or_file if hasattr(fd_or_file, "fileno") else None
        fd = fh.fileno() if fh is not None else int(fd_or_file)
        if fh is not None:
            fh.seek(0)
        if operation & shim.LOCK_UN:  # type: ignore[attr-defined]
            try:
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
            return
        mode = msvcrt.LK_NBLCK if (operation & shim.LOCK_NB) else msvcrt.LK_LOCK  # type: ignore[attr-defined]
        try:
            msvcrt.locking(fd, mode, 1)
        except OSError as exc:
            raise BlockingIOError(str(exc)) from exc

    shim.flock = _flock  # type: ignore[attr-defined]
    sys.modules["fcntl"] = shim


def _load_msgboard_app_module() -> Any:
    """Load `infra/msgboard_app.py` without mutating `infra/`."""
    mod_name = "swarms_infra_msgboard_app"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(mod_name, _INFRA_MSGBOARD_APP)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load infra/msgboard_app.py from {_INFRA_MSGBOARD_APP}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _import_msgboard_components() -> tuple[Any, Any, Any]:
    _ensure_fcntl_compat()
    src_str = str(_MSGBOARD_SRC)
    if _MSGBOARD_SRC.is_dir() and src_str not in sys.path:
        sys.path.insert(0, src_str)
    from msgboard.server import Board, create_app
    from msgboard.space.app import ensure_board

    return ensure_board, Board, create_app


def _sqlite_backup(src: Path, dst: Path) -> None:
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
    tmp.replace(dst)


class LocalMsgboardService:
    """Local Msgboard ASGI service backed by SQLite under `local_state/msgboard/`."""

    def __init__(
        self,
        *,
        state_root: Path,
        operator_token: str,
        ensure_board_fn: Any = None,
        board_cls: Any = None,
        create_app_fn: Any = None,
    ) -> None:
        self.state_root = Path(state_root).resolve()
        self.operator_token = operator_token.strip()
        self.vol_root = self.state_root / "msgboard" / "vol"
        self.local_root = self.state_root / "msgboard" / "local"
        self.vol_root.mkdir(parents=True, exist_ok=True)
        self.local_root.mkdir(parents=True, exist_ok=True)

        self._msgboard_app = _load_msgboard_app_module()
        if ensure_board_fn is None or board_cls is None or create_app_fn is None:
            def_ensure, def_board, def_create = _import_msgboard_components()
            ensure_board_fn = ensure_board_fn or def_ensure
            board_cls = board_cls or def_board
            create_app_fn = create_app_fn or def_create

        self._ensure_board_fn = ensure_board_fn
        self._board_cls = board_cls
        self._create_app_fn = create_app_fn

        self._lock = threading.RLock()
        self._rwlock = self._msgboard_app.AsyncRWLock()
        self._board: Any = None
        self._inner: Any = None
        self._inner_lifespan: Any = None
        self._run_id = self._read_active_run()

        self._restore_and_open(self._ensure_board_fn, self._board_cls, self._create_app_fn)

    def _read_active_run(self) -> str:
        marker = self.vol_root / "active_run.txt"
        if marker.is_file():
            return marker.read_text(encoding="utf-8").strip() or "default"
        return "default"

    def _restore_and_open(self, ensure_board_fn: Any, board_cls: Any, create_app_fn: Any) -> None:
        vol_dir = self.vol_root / self._run_id
        local_dir = self.local_root / self._run_id
        if local_dir.exists():
            shutil.rmtree(local_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        if (vol_dir / "board.db").is_file():
            shutil.copy2(vol_dir / "board.db", local_dir / "board.db")
        if (vol_dir / "blobs").is_dir():
            shutil.copytree(vol_dir / "blobs", local_dir / "blobs", dirs_exist_ok=True)
        ensure_board_fn(local_dir, self.operator_token)
        self._board = board_cls(local_dir)
        self._inner = create_app_fn(self._board)

    def _snapshot(self) -> bool:
        with self._lock:
            if self._board is None:
                return True
            local_dir = self.local_root / self._run_id
            vol_dir = self.vol_root / self._run_id
            try:
                _sqlite_backup(local_dir / "board.db", vol_dir / "board.db")
                if (local_dir / "blobs").is_dir():
                    shutil.copytree(local_dir / "blobs", vol_dir / "blobs", dirs_exist_ok=True)
                return True
            except Exception as exc:
                print(f"[local-msgboard] snapshot failed: {exc}", flush=True)
                return False

    def build_asgi(self) -> Any:
        return build_local_msgboard_asgi(self)

    def close(self) -> None:
        self._snapshot()
        with self._lock:
            if self._board is not None:
                self._board.close()
                self._board = None


def build_local_msgboard_asgi(local_service: LocalMsgboardService) -> Any:
    """Wrap `infra.msgboard_app.build_msgboard_asgi` with a no-op local commit hook."""
    return local_service._msgboard_app.build_msgboard_asgi(
        local_service,
        ensure_board_fn=local_service._ensure_board_fn,
        board_cls=local_service._board_cls,
        create_app_fn=local_service._create_app_fn,
        commit_fn=lambda: None,
    )
