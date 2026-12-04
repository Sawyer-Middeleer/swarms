"""Manage the local Docker + GPU execution stack for `cuad-opt` (Slice 6).

Usage:
    uv run python scripts/local_stack.py --build
    uv run python scripts/local_stack.py status
    uv run python scripts/local_stack.py up [--world-port 8781] [--msgboard-port 8782] [--eval-workers 6] [--no-gpu]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SWARMS_ROOT = PROJECT_ROOT.parent
LEGION_SRC = SWARMS_ROOT / "legion" / "src"
MSGBOARD_SRC = SWARMS_ROOT / "msgboard" / "src"

for _p in (PROJECT_ROOT, LEGION_SRC, MSGBOARD_SRC):
    _ps = str(_p)
    if _p.is_dir() and _ps not in sys.path:
        sys.path.insert(0, _ps)

from local_backend.msgboard_server import (  # noqa: E402
    DEFAULT_MSGBOARD_PORT,
    LocalMsgboardService,
    generate_operator_token,
)
from local_backend.world_server import (  # noqa: E402
    DEFAULT_WORLD_PORT,
    EVAL_IMAGE_NAME,
    GPU_IMAGE_NAME,
    DockerWorkerPool,
    LocalWorldService,
)
from scaling.schemas import atomic_write_json  # noqa: E402
from scripts._common import load_env  # noqa: E402

REQUIRED_DATA_FILES: tuple[str, ...] = (
    "train_manifest.json",
    "train_texts.jsonl",
    "smoke_manifest.json",
    "dev_manifest.json",
    "test_manifest.json",
)


def default_state_root(project_root: Path = PROJECT_ROOT) -> Path:
    return Path(project_root) / "local_state"


def tokens_file_path(state_root: Path) -> Path:
    return Path(state_root) / "local_tokens.json"


def load_or_create_local_tokens(state_root: Path, env: dict[str, str]) -> dict[str, str]:
    """Load persisted local stack tokens (creating them once) with env overrides."""
    path = tokens_file_path(state_root)
    stored: dict[str, str] = {}
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                stored = {str(k): str(v) for k, v in raw.items() if isinstance(v, str) and v.strip()}
        except Exception:
            stored = {}

    changed = False
    defaults = {
        "LEGION_WORLD_TOKEN": lambda: f"local-world-{secrets.token_hex(16)}",
        "LEGION_WORLD_ADMIN_TOKEN": lambda: f"local-admin-{secrets.token_hex(16)}",
        "MSGBOARD_OPERATOR_TOKEN": generate_operator_token,
    }
    resolved: dict[str, str] = {}
    for key, factory in defaults.items():
        if env.get(key):
            resolved[key] = env[key].strip()
        elif stored.get(key):
            resolved[key] = stored[key].strip()
        else:
            val = factory()
            resolved[key] = val
            stored[key] = val
            changed = True

    if changed or not path.is_file():
        for key in defaults:
            stored.setdefault(key, resolved[key])
        atomic_write_json(path, stored)

    return resolved


def _check_docker_daemon() -> tuple[bool, str]:
    try:
        proc = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return False, "docker CLI not found on PATH"
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout or "docker daemon unreachable").strip()
    return True, f"Docker {proc.stdout.strip()}"


def _check_docker_image(image: str) -> bool:
    proc = subprocess.run(["docker", "image", "inspect", image], capture_output=True, text=True, check=False)
    return proc.returncode == 0


def _check_data_readiness(data_dir: Path) -> list[str]:
    missing: list[str] = []
    for fname in REQUIRED_DATA_FILES:
        if not (data_dir / fname).is_file():
            missing.append(fname)
    if not (data_dir / "pdfs").is_dir() or not any((data_dir / "pdfs").glob("*.pdf")):
        missing.append("pdfs/*.pdf")
    return missing


def _check_gpu_available(image: str = GPU_IMAGE_NAME) -> tuple[bool, str]:
    target = image if _check_docker_image(image) else "nvidia/cuda:12.4.1-base-ubuntu22.04"
    proc = subprocess.run(
        ["docker", "run", "--rm", "--gpus", "all", target, "nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return True, proc.stdout.strip().splitlines()[0]
    return False, (proc.stderr or proc.stdout or "GPU unavailable").strip()[:200]


def cmd_build(*, project_root: Path = PROJECT_ROOT) -> int:
    ok, msg = _check_docker_daemon()
    if not ok:
        print(f"ERROR: Docker daemon not reachable: {msg}", file=sys.stderr)
        return 2

    data_dir = project_root / "data"
    missing_data = _check_data_readiness(data_dir)
    if missing_data:
        print(f"WARNING: Local CUAD dataset incomplete under {data_dir} (missing: {', '.join(missing_data)}).")
        print("Prepare local splits first with:")
        print("  uv run python scripts/prepare_cuad.py")
        print("  uv run python scripts/prepare_train_texts.py")

    context_dir = project_root / "local_backend"
    builds = [
        (EVAL_IMAGE_NAME, context_dir / "docker" / "Dockerfile.eval"),
        (GPU_IMAGE_NAME, context_dir / "docker" / "Dockerfile.gpu"),
    ]
    for tag, dockerfile in builds:
        print(f"[local_stack] Building Docker image `{tag}` from {dockerfile.name}...")
        proc = subprocess.run(
            ["docker", "build", "-t", tag, "-f", str(dockerfile), str(context_dir)],
            check=False,
        )
        if proc.returncode != 0:
            print(f"ERROR: Failed to build `{tag}` (exit={proc.returncode})", file=sys.stderr)
            return proc.returncode

    print(f"[local_stack] Built images: {EVAL_IMAGE_NAME}, {GPU_IMAGE_NAME}")
    return 0


def cmd_status(
    *,
    world_port: int = DEFAULT_WORLD_PORT,
    msgboard_port: int = DEFAULT_MSGBOARD_PORT,
    project_root: Path = PROJECT_ROOT,
) -> int:
    state_root = default_state_root(project_root)
    tokens = {}
    if tokens_file_path(state_root).is_file():
        tokens = json.loads(tokens_file_path(state_root).read_text(encoding="utf-8"))
    world_token = os.environ.get("LEGION_WORLD_TOKEN") or tokens.get("LEGION_WORLD_TOKEN") or ""

    docker_ok, docker_msg = _check_docker_daemon()
    print(f"Docker daemon : {'OK' if docker_ok else 'FAIL'} ({docker_msg})")

    eval_img_ok = _check_docker_image(EVAL_IMAGE_NAME) if docker_ok else False
    gpu_img_ok = _check_docker_image(GPU_IMAGE_NAME) if docker_ok else False
    print(f"Eval image    : {'OK' if eval_img_ok else 'MISSING'} ({EVAL_IMAGE_NAME})")
    print(f"GPU image     : {'OK' if gpu_img_ok else 'MISSING'} ({GPU_IMAGE_NAME})")

    data_dir = project_root / "data"
    missing_data = _check_data_readiness(data_dir)
    if missing_data:
        print(f"CUAD data/    : MISSING ({', '.join(missing_data)})")
        print("                Run: uv run python scripts/prepare_cuad.py && uv run python scripts/prepare_train_texts.py")
    else:
        print(f"CUAD data/    : OK ({data_dir})")

    if docker_ok:
        gpu_ok, gpu_msg = _check_gpu_available()
        print(f"Docker GPU    : {'OK' if gpu_ok else 'UNAVAILABLE'} ({gpu_msg})")
    else:
        print("Docker GPU    : SKIPPED (Docker daemon offline)")

    world_url = f"http://127.0.0.1:{world_port}"
    mb_url = f"http://127.0.0.1:{msgboard_port}"
    with httpx.Client(timeout=3.0) as client:
        try:
            hdrs = {"X-World-Token": world_token} if world_token else {}
            r = client.get(f"{world_url}/manifest", headers=hdrs)
            world_up = r.status_code in (200, 401)
            print(f"Local World   : {'UP' if world_up else f'HTTP {r.status_code}'} ({world_url}/manifest)")
        except Exception as exc:
            print(f"Local World   : DOWN ({world_url}/manifest: {exc})")

        try:
            r = client.get(f"{mb_url}/v1/health")
            mb_up = r.status_code == 200
            print(f"Local Msgboard: {'UP' if mb_up else f'HTTP {r.status_code}'} ({mb_url}/v1/health)")
        except Exception as exc:
            print(f"Local Msgboard: DOWN ({mb_url}/v1/health: {exc})")

    return 0 if (docker_ok and eval_img_ok and gpu_img_ok and not missing_data) else 1


async def _serve_both(
    world_asgi: Any,
    msgboard_asgi: Any,
    *,
    world_port: int,
    msgboard_port: int,
) -> None:
    import uvicorn

    world_cfg = uvicorn.Config(world_asgi, host="0.0.0.0", port=world_port, log_level="info")
    mb_cfg = uvicorn.Config(msgboard_asgi, host="0.0.0.0", port=msgboard_port, log_level="info")
    world_server = uvicorn.Server(world_cfg)
    mb_server = uvicorn.Server(mb_cfg)
    # Disable uvicorn's own signal handlers so we manage graceful shutdown for both servers + Docker workers.
    world_server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    mb_server.install_signal_handlers = lambda: None  # type: ignore[method-assign]

    stop_event = asyncio.Event()

    def _trigger_stop(*_args: Any) -> None:
        world_server.should_exit = True
        mb_server.should_exit = True
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _trigger_stop)
        except (ValueError, OSError):
            pass

    await asyncio.gather(world_server.serve(), mb_server.serve())


def cmd_up(
    *,
    world_port: int = DEFAULT_WORLD_PORT,
    msgboard_port: int = DEFAULT_MSGBOARD_PORT,
    eval_workers: int = 6,
    no_gpu: bool = False,
    project_root: Path = PROJECT_ROOT,
) -> int:
    ok, msg = _check_docker_daemon()
    if not ok:
        print(f"ERROR: Docker daemon not reachable: {msg}", file=sys.stderr)
        return 2

    missing_imgs = [img for img in (EVAL_IMAGE_NAME, GPU_IMAGE_NAME) if not _check_docker_image(img)]
    if missing_imgs:
        print(
            f"ERROR: Missing local worker image(s): {', '.join(missing_imgs)}. "
            "Run `uv run python scripts/local_stack.py --build` first.",
            file=sys.stderr,
        )
        return 2

    data_dir = project_root / "data"
    missing_data = _check_data_readiness(data_dir)
    if missing_data:
        print(f"ERROR: Local CUAD data missing under {data_dir}: {', '.join(missing_data)}", file=sys.stderr)
        print("Run `uv run python scripts/prepare_cuad.py && uv run python scripts/prepare_train_texts.py` first.", file=sys.stderr)
        return 2

    state_root = default_state_root(project_root)
    state_root.mkdir(parents=True, exist_ok=True)
    env = load_env(project_root)
    # Local service tokens prefer explicit shell os.environ > local_state/local_tokens.json (never stale Modal .env.local).
    tokens = load_or_create_local_tokens(state_root, dict(os.environ))

    worker_pool = DockerWorkerPool(
        data_root=data_dir,
        artifacts_root=state_root / "artifacts",
        hf_cache_root=state_root / "hf_cache",
        train_stage_root=state_root / "train_data",
        world_port=world_port,
        eval_workers=eval_workers,
        no_gpu=no_gpu,
    )

    print(
        f"[local_stack] Starting warm Docker workers ({EVAL_IMAGE_NAME}, {GPU_IMAGE_NAME}; "
        f"eval_workers={eval_workers}, gpu={'disabled' if no_gpu else 'enabled'})..."
    )
    worker_pool.start()
    world_service: LocalWorldService | None = None
    msgboard_service: LocalMsgboardService | None = None
    try:
        world_service = LocalWorldService(
            state_root=state_root,
            data_root=data_dir,
            world_token=tokens["LEGION_WORLD_TOKEN"],
            admin_token=tokens["LEGION_WORLD_ADMIN_TOKEN"],
            openrouter_key=env.get("OPENROUTER_API_KEY", ""),
            typesafe_key=env.get("TYPESAFE_API_KEY", ""),
            world_port=world_port,
            worker_pool=worker_pool,
        )
        msgboard_service = LocalMsgboardService(
            state_root=state_root,
            operator_token=tokens["MSGBOARD_OPERATOR_TOKEN"],
        )

        print("\n=== cuad-opt Local Stack Ready ===")
        print(f"Host World URL       : http://127.0.0.1:{world_port}")
        print(f"Host Msgboard URL    : http://127.0.0.1:{msgboard_port}")
        print(f"Container World URL  : http://host.docker.internal:{world_port}")
        print(f"Container Msgboard   : http://host.docker.internal:{msgboard_port}")
        print(f"Tokens persisted at  : {tokens_file_path(state_root)}")
        print(f"LEGION_WORLD_TOKEN   : {tokens['LEGION_WORLD_TOKEN']}")
        print(f"LEGION_WORLD_ADMIN   : {tokens['LEGION_WORLD_ADMIN_TOKEN']}")
        print(f"MSGBOARD_OPERATOR    : {tokens['MSGBOARD_OPERATOR_TOKEN']}")
        print("\nRun a local sweep in another terminal:")
        print(
            f"  uv run python scripts/run.py --backend local --world-port {world_port} "
            f"--msgboard-port {msgboard_port} --agents 1 --seed 1 --agent-budget 2.0 "
            "--manifest scaling_manifest.json"
        )
        print("Press Ctrl+C to stop servers and remove worker containers.\n", flush=True)

        asyncio.run(
            _serve_both(
                world_service.build_asgi(),
                msgboard_service.build_asgi(),
                world_port=world_port,
                msgboard_port=msgboard_port,
            )
        )
        return 0
    finally:
        print("\n[local_stack] Shutting down local services and worker containers...", flush=True)
        if msgboard_service is not None:
            msgboard_service.close()
        if world_service is not None:
            world_service.close()
        else:
            worker_pool.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build, check, and run the cuad-opt local Docker + GPU stack.")
    parser.add_argument(
        "--build",
        action="store_true",
        help=f"Build `{EVAL_IMAGE_NAME}` and `{GPU_IMAGE_NAME}` Docker images once",
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("build", help=f"Build `{EVAL_IMAGE_NAME}` and `{GPU_IMAGE_NAME}` Docker images")

    p_up = sub.add_parser("up", help="Start warm worker containers + Local World & Msgboard servers")
    p_up.add_argument("--world-port", type=int, default=DEFAULT_WORLD_PORT)
    p_up.add_argument("--msgboard-port", type=int, default=DEFAULT_MSGBOARD_PORT)
    p_up.add_argument("--eval-workers", type=int, default=6)
    p_up.add_argument("--no-gpu", action="store_true", help="Start GPU worker container without `--gpus all`")

    p_st = sub.add_parser("status", help="Check Docker daemon, images, CUAD data, GPU, and server reachability")
    p_st.add_argument("--world-port", type=int, default=DEFAULT_WORLD_PORT)
    p_st.add_argument("--msgboard-port", type=int, default=DEFAULT_MSGBOARD_PORT)

    args = parser.parse_args(argv)

    if args.build or args.command == "build":
        return cmd_build()
    if args.command == "up":
        return cmd_up(
            world_port=args.world_port,
            msgboard_port=args.msgboard_port,
            eval_workers=args.eval_workers,
            no_gpu=args.no_gpu,
        )
    if args.command == "status":
        return cmd_status(world_port=args.world_port, msgboard_port=args.msgboard_port)

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
