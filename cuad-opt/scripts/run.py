"""Launch the cuad-opt Legion swarm on Modal Sandboxes.

Usage:
    uv run python scripts/run.py --dry-run
    uv run python scripts/run.py --reuse-run <run_id> --agents 5 --loop-until 30m
    uv run python scripts/run.py --agents 5 --loop-until 30m --world-budget 5.0 --agent-budget 3.0
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SWARMS_ROOT = PROJECT_ROOT.parent
LEGION_ROOT = SWARMS_ROOT / "legion"
LOCAL_ENV = PROJECT_ROOT / ".env.local"
MSGBOARD_ENV = SWARMS_ROOT / "infra" / ".env.msgboard"


def _load_env() -> dict[str, str]:
    merged = dict(os.environ)
    for p in (LOCAL_ENV, MSGBOARD_ENV):
        if p.is_file():
            for k, v in dotenv_values(p).items():
                if v is not None and not merged.get(k):
                    merged[k] = v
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
            dst = run_out / "legion_run.json"
            shutil.copy2(run_json, dst)
            return dst
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the cuad-opt optimization swarm on Modal.")
    parser.add_argument("--spec", default="spec.yaml")
    parser.add_argument("--agents", type=int, default=5)
    parser.add_argument("--loop-until", default="30m", help="Clock time budget for swarm iterations")
    parser.add_argument("--timeout", type=int, default=2400, help="Hard run timeout in seconds (must exceed --loop-until)")
    parser.add_argument("--world-budget", type=float, default=5.0, help="Hard World eval + GPU USD cap")
    parser.add_argument("--agent-budget", type=float, default=3.0, help="Safety USD cap for Legion agent inference")
    parser.add_argument("--pipeline-ref", default="HEAD", help="Git ref in pipeline/ to bundle into task image")
    parser.add_argument("--task-dir", default="task/agent", help="Harbor task dir relative to project root")
    parser.add_argument("--reuse-run", default="", help="Attach to an already-seeded run_id (e.g. from run_baseline.py)")
    parser.add_argument("--run-id", default="", help="Explicit new run slug")
    parser.add_argument(
        "--prompt",
        default="Inspect world.get_status and world.get_leaderboard, coordinate on msgboard, and push the (combined_f1, usd_per_1k_docs) Pareto frontier on CUAD.",
        help="Initial prompt sent to agents",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate spec without touching Modal")
    args = parser.parse_args(argv)

    env = _load_env()
    spec_path = (PROJECT_ROOT / args.spec).resolve() if not Path(args.spec).is_absolute() else Path(args.spec)
    run_id = args.reuse_run.strip() or args.run_id.strip() or f"cuad-n{args.agents}-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}"
    task_bundle_path = PROJECT_ROOT / args.task_dir / "environment" / "pipeline.bundle"

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from scripts.run_baseline import ensure_pipeline_bundle

    ensure_pipeline_bundle(task_bundle_path, ref=args.pipeline_ref)

    env.update(
        {
            "RUN_NAME": run_id,
            "AGENT_COUNT": str(args.agents),
            "BUDGET_USD": str(args.agent_budget),
            "RUN_TIMEOUT_S": str(args.timeout),
            "LOOP_UNTIL": args.loop_until,
        }
    )

    if args.dry_run:
        parse_env = {k: v for k, v in env.items() if k != "VIRTUAL_ENV"}
        missing = [
            k
            for k in ("OPENROUTER_API_KEY", "MSGBOARD_URL", "MSGBOARD_OPERATOR_TOKEN", "CUAD_WORLD_URL", "LEGION_WORLD_TOKEN")
            if not parse_env.get(k)
        ]
        parse_env.setdefault("OPENROUTER_API_KEY", "dry-run-placeholder")
        parse_env.setdefault("MSGBOARD_URL", "https://example.invalid")
        parse_env.setdefault("MSGBOARD_OPERATOR_TOKEN", "fbt_dryrun.placeholder")
        parse_env.setdefault("CUAD_WORLD_URL", "https://example.invalid")
        parse_env.setdefault("LEGION_WORLD_TOKEN", "dryrun-world-token")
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

    for req in ("OPENROUTER_API_KEY", "MSGBOARD_URL", "MSGBOARD_OPERATOR_TOKEN", "CUAD_WORLD_URL", "LEGION_WORLD_TOKEN", "LEGION_WORLD_ADMIN_TOKEN"):
        if not env.get(req):
            print(f"Missing required env var {req}. Run `uv run python scripts/setup_modal.py` first.", file=sys.stderr)
            return 2

    run_out = PROJECT_ROOT / "runs" / run_id
    run_out.mkdir(parents=True, exist_ok=True)

    if not args.reuse_run.strip():
        with httpx.Client(timeout=180.0, follow_redirects=True) as client:
            print(f"[{run_id}] Resetting Msgboard & seeding WorldService (budget=${args.world_budget:.2f})...")
            mr = client.post(
                f"{env['MSGBOARD_URL'].rstrip('/')}/_admin/reset",
                headers={"Authorization": f"Bearer {env['MSGBOARD_OPERATOR_TOKEN']}"},
                json={"run_id": run_id, "wipe": True},
            )
            mr.raise_for_status()
            wr = client.post(
                f"{env['CUAD_WORLD_URL'].rstrip('/')}/_admin/reset",
                params={"run_id": run_id, "budget_cap_usd": str(args.world_budget)},
                headers={"X-World-Token": env["LEGION_WORLD_ADMIN_TOKEN"]},
                content=task_bundle_path.read_bytes(),
            )
            wr.raise_for_status()
    else:
        print(f"[{run_id}] Attaching to existing seeded run (preserving baseline anchor and leaderboard).")

    legion_env = {k: v for k, v in env.items() if k != "VIRTUAL_ENV"}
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
    print(f"[{run_id}] Launching {args.agents}-agent cuad-opt swarm (clock={args.loop_until}, world_cap=${args.world_budget:.2f})...")
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, env=legion_env, check=False)
    elapsed = time.monotonic() - started
    print(f"[{run_id}] Legion exited with code {proc.returncode} after {elapsed:.1f}s")

    print(f"[{run_id}] Exporting World leaderboard, spend ledger, and pipeline bundle...")
    with httpx.Client(timeout=180.0, follow_redirects=True) as client:
        exp = client.get(
            f"{env['CUAD_WORLD_URL'].rstrip('/')}/_admin/export",
            headers={"X-World-Token": env["LEGION_WORLD_ADMIN_TOKEN"]},
        )
        exp.raise_for_status()
        with tarfile.open(fileobj=io.BytesIO(exp.content), mode="r:gz") as tar:
            tar.extractall(path=run_out, filter="data")

    copied_run_json = _copy_legion_run_json(run_id, run_out)
    meta = {
        "run_id": run_id,
        "agents": args.agents,
        "loop_until": args.loop_until,
        "world_budget_usd": args.world_budget,
        "agent_budget_usd": args.agent_budget,
        "elapsed_seconds": round(elapsed, 2),
        "exit_code": proc.returncode,
        "legion_run_json": str(copied_run_json) if copied_run_json else None,
    }
    (run_out / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    export_file = run_out / "export.json"
    if export_file.is_file():
        data = json.loads(export_file.read_text(encoding="utf-8"))
        print("\n=== Dev Pareto Frontier ===")
        print(f"{'Candidate':26s} {'Agent':14s} {'CombF1':>7s} {'PresF1':>7s} {'SpanF1':>7s} {'$/1k':>8s} {'p95s':>6s}  Note")
        for row in data.get("dev_leaderboard", []):
            mark = "*" if row.get("is_pareto") else " "
            print(
                f"{mark}{row['candidate_id']:25s} {row['agent']:14s} "
                f"{row['combined_f1']:7.4f} {row['presence_f1']:7.4f} {row['span_f1']:7.4f} "
                f"${row['usd_per_1k_docs']:7.2f} {row['p95_s']:6.2f}  {row['note'][:45]}"
            )
        b = data.get("budget", {})
        print(
            f"\nWorld spend: ${b.get('spent_usd', 0):.4f} / ${b.get('budget_cap_usd', 0):.2f} "
            f"(OpenRouter=${b.get('openrouter_usd', 0):.4f}, GPU=${b.get('gpu_usd', 0):.4f})"
        )
    print(f"Artifacts saved under: {run_out}")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
