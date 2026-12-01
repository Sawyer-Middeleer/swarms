"""Stdlib-only helpers and constants shared across World, HTTP proxy, and Modal app modules."""

from __future__ import annotations

import os
import shutil
import sqlite3
from pathlib import Path
from typing import Any

VALID_MODES = frozenset({"pareto", "accuracy", "no_llm_accuracy"})

__all__ = [
    "BudgetExceededError",
    "VALID_MODES",
    "_copy2_force",
    "_rmtree_force",
    "_sqlite_backup",
]


class BudgetExceededError(RuntimeError):
    """Raised when the run's World eval + GPU spend cap has been reached."""


def _rmtree_force(path: Path) -> None:
    """Remove directory tree, clearing read-only attributes (e.g. git pack idx files on Windows)."""
    if not path.exists():
        return

    def _onexc(func: Any, p: str, _exc: BaseException) -> None:
        os.chmod(p, 0o700)
        func(p)

    shutil.rmtree(path, onexc=_onexc)


def _copy2_force(src: str | os.PathLike[str], dst: str | os.PathLike[str], *, follow_symlinks: bool = True) -> Any:
    """Copy file metadata+data, clearing read-only mode on an existing destination if needed."""
    dst_path = Path(dst)
    if dst_path.exists() and not dst_path.is_dir():
        os.chmod(dst_path, 0o700)
    return shutil.copy2(src, dst, follow_symlinks=follow_symlinks)


def _sqlite_backup(src: Path, dst: Path) -> None:
    """Copy an active SQLite WAL database consistently to `dst`."""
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
