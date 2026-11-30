"""Generic launcher for a Modal-backed Legion swarm project.

Usage:
    uv run python scripts/run.py --dry-run
    uv run python scripts/run.py --agents 2 --budget 2.0 --loop-until 15m
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SWARMS_ROOT = PROJECT_ROOT.parent
LEGION_ROOT = SWARMS_ROOT / "legion"
SHARED_MSGBOARD_ENV = SWARMS_ROOT / "infra" / ".env.msgboard"
LOCAL_ENV = PROJECT_ROOT / ".env.local"


def _load_env() -> dict[str, str]:
    merged = dict(os.environ)
    for env_path in (LOCAL_ENV, SHARED_MSGBOARD_ENV):
        if env_path.is_file():
            for key, val in dotenv_values(env_path).items():
                if val is not None and not merged.get(key):
                    merged[key] = val
    return merged


def _copy_legion_run_json(run_id: str, run_out: Path) -> Path | None:
    legion_dir = PROJECT_ROOT / ".legion"
    if not legion_dir.is_dir():
        return None
    matches = sorted(
        (p for p in legion_dir.iterdir() if p.is_dir() and p.name.startswith(run_id)),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for match in matches:
        run_json = match / "run.json"
        if run_json.is_file():
            dst = run_out / "run.json"
            shutil.copy2(run_json, dst)
            return dst
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a Modal-backed Legion swarm.")
    parser.add_argument("--spec", default="spec.yaml", help="Legion spec YAML path (relative to project root)")
    parser.add_argument("--agents", type=int, default=2, help="Agent count (AGENT_COUNT)")
    parser.add_argument("--budget", type=float, default=2.0, help="Hard USD budget cap (BUDGET_USD)")
    parser.add_argument("--timeout", type=int, default=1200, help="Run timeout in seconds (RUN_TIMEOUT_S; must exceed --loop-until)")
    parser.add_argument("--loop-until", default="15m", help="Loop duration (e.g. 15m, 30m)")
    parser.add_argument("--prompt", default="Read instruction.md and team.md, then begin working.", help="Initial prompt")
    parser.add_argument("--run-id", default="", help="Optional explicit run slug")
    parser.add_argument("--skip-board-reset", action="store_true", help="Keep existing msgboard state")
    parser.add_argument("--dry-run", action="store_true", help="Validate spec without touching Modal or launching agents")
    args = parser.parse_args(argv)

    env = _load_env()
    spec_path = (PROJECT_ROOT / args.spec).resolve() if not Path(args.spec).is_absolute() else Path(args.spec)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    run_id = args.run_id.strip() or f"{PROJECT_ROOT.name}-n{args.agents}-{stamp}"

    env.update(
        {
            "RUN_NAME": run_id,
            "AGENT_COUNT": str(args.agents),
            "BUDGET_USD": str(args.budget),
            "RUN_TIMEOUT_S": str(args.timeout),
            "LOOP_UNTIL": args.loop_until,
        }
    )

    if args.dry_run:
        parse_env = {k: v for k, v in env.items() if k != "VIRTUAL_ENV"}
        missing = [k for k in ("OPENROUTER_API_KEY", "MSGBOARD_URL", "MSGBOARD_OPERATOR_TOKEN") if not parse_env.get(k)]
        parse_env.setdefault("OPENROUTER_API_KEY", "dry-run-placeholder")
        parse_env.setdefault("MSGBOARD_URL", "https://example.invalid")
        parse_env.setdefault("MSGBOARD_OPERATOR_TOKEN", "fbt_dryrun.placeholder")
        check = subprocess.run(
            [
                "uv",
                "run",
                "--project",
                str(LEGION_ROOT),
                "python",
                "-c",
                (
                    "from pathlib import Path; from legion.ops import harbor_spec; "
                    f"s = harbor_spec(Path({str(spec_path)!r})); "
                    "print('Spec OK:', s.swarm, list(s.types))"
                ),
            ],
            env=parse_env,
            capture_output=True,
            text=True,
            check=False,
        )
        print((check.stdout or check.stderr).strip())
        if missing:
            print(f"Note: set {', '.join(missing)} before running live.")
        return check.returncode

    missing_live = [k for k in ("OPENROUTER_API_KEY",) if not env.get(k)]
    if missing_live:
        print(f"Missing required env var(s): {', '.join(missing_live)}", file=sys.stderr)
        return 2

    run_out = PROJECT_ROOT / "runs" / run_id
    run_out.mkdir(parents=True, exist_ok=True)

    if env.get("MSGBOARD_URL") and env.get("MSGBOARD_OPERATOR_TOKEN") and not args.skip_board_reset:
        print(f"[{run_id}] Resetting Modal msgboard...")
        with httpx.Client(timeout=120.0, follow_redirects=True) as client:
            resp = client.post(
                f"{env['MSGBOARD_URL'].rstrip('/')}/_admin/reset",
                headers={"Authorization": f"Bearer {env['MSGBOARD_OPERATOR_TOKEN']}"},
                json={"run_id": run_id, "wipe": True},
            )
            resp.raise_for_status()
            print(f"[{run_id}] Msgboard ready: {resp.json()}")

    started = time.monotonic()
    cmd = [
        "uv",
        "run",
        "--project",
        str(LEGION_ROOT),
        "python",
        "-m",
        "legion.controller.localrun",
        str(spec_path),
        "--prompt",
        args.prompt,
        "--until",
        "idle",
    ]
    legion_env = {k: v for k, v in env.items() if k != "VIRTUAL_ENV"}
    print(f"[{run_id}] Launching Legion swarm (N={args.agents}, budget=${args.budget:.2f})...")
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, env=legion_env, check=False)
    elapsed = time.monotonic() - started
    print(f"[{run_id}] Legion exited with code {proc.returncode} after {elapsed:.1f}s")

    copied_run_json = _copy_legion_run_json(run_id, run_out)
    meta = {
        "run_id": run_id,
        "spec": str(spec_path),
        "agents": args.agents,
        "budget_usd": args.budget,
        "elapsed_seconds": round(elapsed, 2),
        "exit_code": proc.returncode,
        "legion_run_json": str(copied_run_json) if copied_run_json else None,
    }
    (run_out / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Run metadata saved under: {run_out}")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
