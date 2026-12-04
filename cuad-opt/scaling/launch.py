"""Single-owner launch planning, limit guardrails, and safe `.legion/` archiving."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import shutil
import socket
import sys
import tomllib
from pathlib import Path
from typing import Any

import yaml

from scaling.schemas import VALID_BACKENDS, MissingRunArtifactError

MODAL_SANDBOX_MAX_S = 86_400
DEFAULT_TURN_TIMEOUT_S = 1_800
MODAL_SETUP_S = 600
DEFAULT_LOCAL_WORLD_PORT = 8781
DEFAULT_LOCAL_MSGBOARD_PORT = 8782
DEFAULT_CONTAINER_HOST = "host.docker.internal"

_DURATION_UNITS = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}
_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smhd])\s*$")


def parse_duration_seconds(expr: str) -> float:
    """Parse Legion-style duration strings (`30s`, `10m`, `12h`, `2d`) into seconds."""
    m = _DURATION_RE.fullmatch(str(expr))
    if not m:
        raise ValueError(f"Invalid duration {expr!r}; expected e.g. '30m', '2h', '12h'")
    val = float(m.group(1)) * _DURATION_UNITS[m.group(2)]
    if val <= 0:
        raise ValueError(f"Duration must be positive, got {expr!r}")
    return val


def resolve_spec_and_task(
    project_root: Path,
    *,
    agents: int,
    mode: str = "no_llm_accuracy",
    backend: str = "modal",
    spec_arg: str | None = None,
    task_dir_arg: str | None = None,
) -> tuple[Path, Path, bool]:
    """Resolve `(spec_path, task_dir, has_msgboard)` cleanly for N=1 vs N>=2 runs.

    When `spec_arg` is omitted, auto-selects `spec-acc-n1.yaml` / `spec-no-llm.yaml` on
    `backend="modal"` (or `spec.yaml` in `pareto` mode) and `spec-acc-n1-local.yaml` /
    `spec-no-llm-local.yaml` on `backend="local"`. When the resolved YAML exists on disk,
    derives `has_msgboard` from its `resources` block and default `task_dir` from its
    `task.path`.
    """
    if backend not in VALID_BACKENDS:
        raise ValueError(f"Invalid backend {backend!r}; expected one of {VALID_BACKENDS}")

    project_root = Path(project_root)
    if spec_arg:
        raw_spec = Path(spec_arg)
        spec_path = raw_spec.resolve() if raw_spec.is_absolute() else (project_root / raw_spec).resolve()
    elif backend == "local":
        name = "spec-acc-n1-local.yaml" if agents == 1 else "spec-no-llm-local.yaml"
        spec_path = (project_root / name).resolve()
    elif mode == "pareto":
        spec_path = (project_root / "spec.yaml").resolve()
    else:
        name = "spec-acc-n1.yaml" if agents == 1 else "spec-no-llm.yaml"
        spec_path = (project_root / name).resolve()

    has_msgboard = agents >= 2
    derived_task_rel = "task/agent-no-llm"
    if mode == "pareto" and backend == "modal":
        derived_task_rel = "task/agent"

    if spec_path.is_file():
        doc = yaml.safe_load(spec_path.read_text(encoding="utf-8")) or {}
        if isinstance(doc, dict):
            resources = doc.get("resources")
            if isinstance(resources, dict):
                has_msgboard = "message_board" in resources
            task_block = doc.get("task")
            if isinstance(task_block, dict) and isinstance(task_block.get("path"), str):
                derived_task_rel = task_block["path"]

    if task_dir_arg:
        raw_task = Path(task_dir_arg)
        task_dir = raw_task.resolve() if raw_task.is_absolute() else (project_root / raw_task).resolve()
    else:
        task_dir = (project_root / derived_task_rel).resolve()

    return spec_path, task_dir, has_msgboard


def detect_local_container_host() -> str:
    """Return the hostname/IP reachable from both the host controller and local Docker containers.

    Inside WSL2, `host.docker.internal` resolves to the Windows NAT host rather than the WSL2
    loopback where `local_stack.py up` runs, so WSL2 uses its own routable `eth0` IPv4 address.
    """
    if sys.platform.startswith("linux") and "microsoft" in platform.release().lower():
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.connect(("10.255.255.255", 1))
                ip = sock.getsockname()[0]
                if ip and not ip.startswith("127."):
                    return ip
        except OSError:
            pass
    return DEFAULT_CONTAINER_HOST


def resolve_local_backend_urls(
    *,
    world_port: int = DEFAULT_LOCAL_WORLD_PORT,
    msgboard_port: int = DEFAULT_LOCAL_MSGBOARD_PORT,
    container_host: str | None = None,
) -> dict[str, str]:
    """Return host (`127.0.0.1`) and container-reachable URLs for `--backend local`."""
    resolved_host = (container_host or "").strip() or detect_local_container_host()
    return {
        "host_world_url": f"http://127.0.0.1:{int(world_port)}",
        "host_msgboard_url": f"http://127.0.0.1:{int(msgboard_port)}",
        "container_world_url": f"http://{resolved_host}:{int(world_port)}",
        "container_msgboard_url": f"http://{resolved_host}:{int(msgboard_port)}",
    }


def _detect_host_ram_mb() -> int | None:
    if sys.platform == "win32":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return int(stat.ullTotalPhys // (1024 * 1024))
        except Exception:
            return None
        return None

    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if isinstance(pages, int) and isinstance(page_size, int) and pages > 0 and page_size > 0:
            return int((pages * page_size) // (1024 * 1024))
    except (AttributeError, OSError, ValueError):
        return None
    return None


def check_local_memory_warning(
    agents: int,
    task_dir: Path,
    *,
    host_ram_mb: int | None = None,
) -> str | None:
    """Warn when `agents >= 6` on `--backend local` and `memory_mb * agents` exceeds host RAM."""
    if agents < 6:
        return None
    toml_path = Path(task_dir) / "task.toml"
    if not toml_path.is_file():
        return None
    try:
        doc = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    env_cfg = doc.get("environment") if isinstance(doc, dict) else None
    mem_mb = env_cfg.get("memory_mb") if isinstance(env_cfg, dict) else None
    if not isinstance(mem_mb, int) or isinstance(mem_mb, bool) or mem_mb <= 0:
        return None

    total_ram_mb = host_ram_mb if host_ram_mb is not None else _detect_host_ram_mb()
    if total_ram_mb is None or total_ram_mb <= 0:
        return None

    requested_mb = mem_mb * agents
    if requested_mb > total_ram_mb:
        return (
            f"WARNING: --backend local with agents={agents} requests {agents} x {mem_mb} MiB = "
            f"{requested_mb} MiB, exceeding host RAM ({total_ram_mb} MiB). "
            "Consider setting memory_mb = 2048 in task.toml (recommended for N=8 on 32 GB machines) "
            "or lowering --agents."
        )
    return None


def validate_launch_limits(
    *,
    agents: int,
    budget_usd: float,
    world_budget_usd: float,
    loop_until: str,
    run_timeout_s: int,
    trial_hours: float,
    agent_max_turns: int,
    backend: str = "modal",
) -> None:
    """Validate sweep limits locally before touching Modal, Msgboard, or Legion."""
    if backend not in VALID_BACKENDS:
        raise ValueError(f"Invalid backend {backend!r}; expected one of {VALID_BACKENDS}")
    if agents < 1:
        raise ValueError(f"agents must be >= 1, got {agents}")
    if budget_usd <= 0:
        raise ValueError(f"budget_usd must be > 0, got {budget_usd}")
    if world_budget_usd <= 0:
        raise ValueError(f"world_budget_usd must be > 0, got {world_budget_usd}")
    if agent_max_turns < 1:
        raise ValueError(f"agent_max_turns must be >= 1, got {agent_max_turns}")
    if trial_hours <= 0:
        raise ValueError(f"trial_hours must be > 0, got {trial_hours}")

    until_s = parse_duration_seconds(loop_until)
    if run_timeout_s <= until_s:
        raise ValueError(
            f"run_timeout_s ({run_timeout_s}s) must strictly exceed loop_until ({loop_until} = {until_s:.0f}s)"
        )

    if backend == "modal":
        total_sandbox_s = trial_hours * 3600.0 + DEFAULT_TURN_TIMEOUT_S + MODAL_SETUP_S
        if total_sandbox_s >= MODAL_SANDBOX_MAX_S:
            max_hours = (MODAL_SANDBOX_MAX_S - DEFAULT_TURN_TIMEOUT_S - MODAL_SETUP_S) / 3600.0
            raise ValueError(
                f"Modal caps sandboxes at 24h: trial_hours ({trial_hours:g}h) + turn_timeout + 10m setup "
                f"= {total_sandbox_s:.0f}s >= 86400s (must be < {max_hours:.2f}h)"
            )


def _legion_run_dir_pattern(run_id: str) -> re.Pattern[str]:
    """Strict `.legion/<swarm>-YYYYMMDD-HHMMSS[-N]` matcher preventing `n1`/`n10` collisions."""
    return re.compile(rf"^{re.escape(run_id)}-\d{{8}}-\d{{6}}(?:-\d+)?$")


def snapshot_legion_dirs(legion_root: Path) -> set[str]:
    """Return existing subdirectory names under `.legion/` before a run starts."""
    legion_root = Path(legion_root)
    if not legion_root.is_dir():
        return set()
    return {p.name for p in legion_root.iterdir() if p.is_dir()}


def find_legion_run_dir(
    legion_root: Path,
    run_id: str,
    *,
    before_dirs: set[str] | None = None,
    explicit_dir: str | None = None,
) -> Path | None:
    """Locate the exact `.legion/<run_id>-<timestamp>` directory for `run_id`."""
    legion_root = Path(legion_root)
    if explicit_dir:
        cand = Path(explicit_dir)
        if not cand.is_absolute():
            cand = legion_root / cand
        if cand.is_dir() and (cand / "run.json").is_file():
            return cand

    if not legion_root.is_dir():
        return None

    pat = _legion_run_dir_pattern(run_id)
    matches = [p for p in legion_root.iterdir() if p.is_dir() and pat.fullmatch(p.name) and (p / "run.json").is_file()]
    if not matches:
        return None

    if before_dirs is not None:
        matches = [p for p in matches if p.name not in before_dirs]
        if not matches:
            return None

    matches.sort(key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
    return matches[0]


def archive_legion_bundle(
    legion_root: Path,
    run_id: str,
    run_out: Path,
    *,
    before_dirs: set[str] | None = None,
    explicit_dir: str | None = None,
) -> dict[str, Any]:
    """Copy both `run.json` and `events.jsonl` from `.legion/` into `run_out` and return summary fields."""
    run_out = Path(run_out)
    run_out.mkdir(parents=True, exist_ok=True)

    match = find_legion_run_dir(legion_root, run_id, before_dirs=before_dirs, explicit_dir=explicit_dir)
    if match is None:
        return {
            "legion_run_dir": None,
            "legion_run_json": None,
            "legion_events_jsonl": None,
            "stop_reason": "unknown",
            "budget_stop": None,
            "started_at": None,
            "ended_at": None,
        }

    src_run = match / "run.json"
    src_events = match / "events.jsonl"
    if not src_events.is_file():
        raise MissingRunArtifactError(
            f"Legion run dir {match} has run.json but is missing required events.jsonl"
        )

    dst_run = run_out / "legion_run.json"
    dst_events = run_out / "legion_events.jsonl"
    shutil.copy2(src_run, dst_run)
    shutil.copy2(src_events, dst_events)

    doc = json.loads(dst_run.read_text(encoding="utf-8"))
    budget = doc.get("budget") if isinstance(doc.get("budget"), dict) else {}
    return {
        "legion_run_dir": match.name,
        "legion_run_json": str(dst_run),
        "legion_events_jsonl": str(dst_events),
        "stop_reason": str(doc.get("stop_reason") or "unknown"),
        "budget_stop": budget.get("stop"),
        "started_at": doc.get("started_at"),
        "ended_at": doc.get("ended_at"),
    }
