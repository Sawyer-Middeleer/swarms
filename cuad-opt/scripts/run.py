"""Launch the cuad-opt Legion swarm on Modal Sandboxes (matched-compute harness).

Usage:
    uv run python scripts/run.py --agents 1 --seed 1 --dry-run
    uv run python scripts/run.py --agents 4 --seed 1 --dry-run
    uv run python scripts/run.py --reuse-run <run_id> --agents 4 --seed 1 --agent-budget 2.0 --manifest scaling_manifest.json
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SWARMS_ROOT = PROJECT_ROOT.parent
LEGION_ROOT = SWARMS_ROOT / "legion"
LOCAL_ENV = PROJECT_ROOT / ".env.local"
MSGBOARD_ENV = SWARMS_ROOT / "infra" / ".env.msgboard"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scaling.launch import (  # noqa: E402
    archive_legion_bundle,
    resolve_spec_and_task,
    snapshot_legion_dirs,
    validate_launch_limits,
)
from scaling.manifest import upsert_manifest_run  # noqa: E402
from scaling.schemas import ManifestRunEntry, RunMeta, save_run_meta  # noqa: E402


def _load_env() -> dict[str, str]:
    merged = dict(os.environ)
    for p in (LOCAL_ENV, MSGBOARD_ENV):
        if p.is_file():
            for k, v in dotenv_values(p).items():
                if v is not None and not merged.get(k):
                    merged[k] = v
    return merged


def _relative_label(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the cuad-opt optimization swarm on Modal.")
    parser.add_argument("--spec", default="", help="Spec YAML (default: auto-selected by --agents and --mode)")
    parser.add_argument("--agents", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1, help="Sweep seed index recorded in run_meta.json and manifest")
    parser.add_argument("--mode", choices=("no_llm_accuracy", "accuracy", "pareto"), default="no_llm_accuracy")
    parser.add_argument("--min-delta-f1", type=float, default=0.005, help="Minimum dev combined_f1 gain to promote")
    parser.add_argument("--backend", choices=("modal", "local"), default="modal")
    parser.add_argument("--loop-until", default="12h", help="Clock time ceiling (budget_usd should bind first)")
    parser.add_argument("--timeout", type=int, default=45000, help="Hard run timeout in seconds (must exceed --loop-until)")
    parser.add_argument("--trial-hours", type=float, default=16.0, help="Per-trial sandbox lifetime in hours (<23.3h on Modal)")
    parser.add_argument("--agent-max-turns", type=int, default=50, help="Per-turn LLM call checkpoint stride")
    parser.add_argument("--world-budget", type=float, default=15.0, help="Safety World eval + GPU USD cap")
    parser.add_argument("--agent-budget", type=float, default=2.0, help="Matched total Legion agent LLM budget (USD)")
    parser.add_argument("--pipeline-ref", default="HEAD", help="Git ref in pipeline/ to bundle into task image")
    parser.add_argument("--task-dir", default="", help="Harbor task dir (default: derived from chosen spec)")
    parser.add_argument("--reuse-run", default="", help="Attach to an already-seeded run_id (e.g. from run_baseline.py)")
    parser.add_argument("--run-id", default="", help="Explicit new run slug")
    parser.add_argument("--manifest", default="", help="Optional scaling_manifest.json path to upsert on completion")
    parser.add_argument(
        "--prompt",
        default="",
        help="Initial prompt sent to agents (default tailored to N=1 vs swarm)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate spec & limits without touching Modal")
    args = parser.parse_args(argv)

    try:
        validate_launch_limits(
            agents=args.agents,
            budget_usd=args.agent_budget,
            world_budget_usd=args.world_budget,
            loop_until=args.loop_until,
            run_timeout_s=args.timeout,
            trial_hours=args.trial_hours,
            agent_max_turns=args.agent_max_turns,
            backend=args.backend,
        )
    except ValueError as exc:
        print(f"Invalid launch configuration: {exc}", file=sys.stderr)
        return 2

    env = _load_env()
    spec_path, task_dir, has_msgboard = resolve_spec_and_task(
        PROJECT_ROOT,
        agents=args.agents,
        mode=args.mode,
        spec_arg=args.spec.strip() or None,
        task_dir_arg=args.task_dir.strip() or None,
        backend=args.backend,
    )
    run_id = (
        args.reuse_run.strip()
        or args.run_id.strip()
        or f"cuad-n{args.agents}-s{args.seed}-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}"
    )
    task_bundle_path = task_dir / "environment" / "pipeline.bundle"

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from scripts.run_baseline import ensure_pipeline_bundle

    ensure_pipeline_bundle(task_bundle_path, ref=args.pipeline_ref)

    prompt_text = args.prompt.strip()
    if not prompt_text:
        if has_msgboard:
            prompt_text = (
                "Inspect world.get_status and world.get_leaderboard, coordinate on msgboard, "
                "and maximize combined_f1 on CUAD dev within your compute budget."
            )
        else:
            prompt_text = (
                "Inspect world.get_status and world.get_leaderboard, pick your highest-leverage "
                "hypothesis, verify locally, and maximize combined_f1 on CUAD dev."
            )

    env.update(
        {
            "RUN_NAME": run_id,
            "AGENT_COUNT": str(args.agents),
            "BUDGET_USD": str(args.agent_budget),
            "RUN_TIMEOUT_S": str(args.timeout),
            "LOOP_UNTIL": args.loop_until,
            "TRIAL_HOURS": str(args.trial_hours),
            "AGENT_MAX_TURNS": str(args.agent_max_turns),
        }
    )

    required_env = ["OPENROUTER_API_KEY", "CUAD_WORLD_URL", "LEGION_WORLD_TOKEN"]
    if has_msgboard:
        required_env.extend(["MSGBOARD_URL", "MSGBOARD_OPERATOR_TOKEN"])

    if args.dry_run:
        parse_env = {k: v for k, v in env.items() if k != "VIRTUAL_ENV"}
        missing = [k for k in required_env if not parse_env.get(k)]
        parse_env.setdefault("OPENROUTER_API_KEY", "dry-run-placeholder")
        parse_env.setdefault("MSGBOARD_URL", "https://example.invalid")
        parse_env.setdefault("MSGBOARD_OPERATOR_TOKEN", "fbt_dryrun.placeholder")
        parse_env.setdefault("CUAD_WORLD_URL", "https://example.invalid")
        parse_env.setdefault("LEGION_WORLD_TOKEN", "dryrun-world-token")
        print(
            f"[dry-run] run_id={run_id} backend={args.backend} agents={args.agents} seed={args.seed} "
            f"spec={_relative_label(spec_path, PROJECT_ROOT)} task_dir={_relative_label(task_dir, PROJECT_ROOT)} "
            f"msgboard={has_msgboard}"
        )
        print(
            f"[dry-run] limits: budget_usd=${args.agent_budget:.2f} world_budget=${args.world_budget:.2f} "
            f"loop_until={args.loop_until} timeout={args.timeout}s trial_hours={args.trial_hours:g} "
            f"agent_max_turns={args.agent_max_turns}"
        )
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

    live_required = [*required_env, "LEGION_WORLD_ADMIN_TOKEN"]
    for req in live_required:
        if not env.get(req):
            print(f"Missing required env var {req}. Run `uv run python scripts/setup_modal.py` first.", file=sys.stderr)
            return 2

    run_out = PROJECT_ROOT / "runs" / run_id
    run_out.mkdir(parents=True, exist_ok=True)

    effective_mode = args.mode
    effective_min_delta = float(args.min_delta_f1)
    effective_world_budget = float(args.world_budget)

    if not args.reuse_run.strip():
        with httpx.Client(timeout=180.0, follow_redirects=True) as client:
            if has_msgboard:
                print(
                    f"[{run_id}] Resetting Msgboard & seeding WorldService "
                    f"(mode={effective_mode}, min_delta_f1={effective_min_delta}, budget=${effective_world_budget:.2f})..."
                )
                mr = client.post(
                    f"{env['MSGBOARD_URL'].rstrip('/')}/_admin/reset",
                    headers={"Authorization": f"Bearer {env['MSGBOARD_OPERATOR_TOKEN']}"},
                    json={"run_id": run_id, "wipe": True},
                )
                mr.raise_for_status()
            else:
                print(
                    f"[{run_id}] Seeding WorldService (solo N=1, no Msgboard; "
                    f"mode={effective_mode}, min_delta_f1={effective_min_delta}, budget=${effective_world_budget:.2f})..."
                )
            wr = client.post(
                f"{env['CUAD_WORLD_URL'].rstrip('/')}/_admin/reset",
                params={
                    "run_id": run_id,
                    "budget_cap_usd": str(effective_world_budget),
                    "mode": effective_mode,
                    "min_delta_f1": str(effective_min_delta),
                },
                headers={"X-World-Token": env["LEGION_WORLD_ADMIN_TOKEN"]},
                content=task_bundle_path.read_bytes(),
            )
            wr.raise_for_status()
    else:
        with httpx.Client(timeout=60.0, follow_redirects=True) as client:
            st = client.get(
                f"{env['CUAD_WORLD_URL'].rstrip('/')}/_admin/state",
                headers={"X-World-Token": env["LEGION_WORLD_ADMIN_TOKEN"]},
            )
            st.raise_for_status()
            state = st.json()
            active_id = str(state.get("run_id") or "")
            if active_id != run_id:
                print(
                    f"Active World run_id is {active_id!r}, expected --reuse-run {run_id!r}. Aborting.",
                    file=sys.stderr,
                )
                return 2
            if state.get("mode"):
                effective_mode = str(state["mode"])
            if state.get("min_delta_f1") is not None:
                effective_min_delta = float(state["min_delta_f1"])
            budget_info = state.get("budget") or {}
            if budget_info.get("budget_cap_usd") is not None:
                effective_world_budget = float(budget_info["budget_cap_usd"])
        print(
            f"[{run_id}] Attaching to existing seeded run "
            f"(mode={effective_mode}, min_delta_f1={effective_min_delta}, world_cap=${effective_world_budget:.2f})."
        )

    legion_root = PROJECT_ROOT / ".legion"
    before_dirs = snapshot_legion_dirs(legion_root)
    legion_env = {k: v for k, v in env.items() if k != "VIRTUAL_ENV"}
    wall_started_dt = datetime.now(UTC)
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
        prompt_text,
        "--until",
        "idle",
    ]
    print(
        f"[{run_id}] Launching {args.agents}-agent cuad-opt run "
        f"(budget=${args.agent_budget:.2f}, clock={args.loop_until}, world_cap=${effective_world_budget:.2f})..."
    )
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, env=legion_env, check=False)
    elapsed = time.monotonic() - started
    wall_ended_dt = datetime.now(UTC)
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

    legion_info = archive_legion_bundle(legion_root, run_id, run_out, before_dirs=before_dirs)

    export_data: dict[str, Any] = {}
    export_file = run_out / "export.json"
    if export_file.is_file():
        export_data = json.loads(export_file.read_text(encoding="utf-8"))
        if export_data.get("mode"):
            effective_mode = str(export_data["mode"])
        if export_data.get("min_delta_f1") is not None:
            effective_min_delta = float(export_data["min_delta_f1"])

    budget_doc = export_data.get("budget") if isinstance(export_data.get("budget"), dict) else {}
    world_spent = float(budget_doc.get("spent_usd", 0.0))
    world_cap = float(budget_doc.get("budget_cap_usd", effective_world_budget))
    world_exhausted = world_cap > 0 and world_spent >= world_cap - 1e-6

    meta = RunMeta(
        run_id=run_id,
        backend=args.backend,  # type: ignore[arg-type]
        agents=args.agents,
        seed=args.seed,
        mode=effective_mode,  # type: ignore[arg-type]
        min_delta_f1=effective_min_delta,
        budget_usd=float(args.agent_budget),
        world_budget_usd=world_cap,
        trial_hours=float(args.trial_hours),
        agent_max_turns=int(args.agent_max_turns),
        loop_until=args.loop_until,
        run_timeout_s=int(args.timeout),
        spec_path=_relative_label(spec_path, PROJECT_ROOT),
        task_dir=_relative_label(task_dir, PROJECT_ROOT),
        stop_reason=str(legion_info["stop_reason"]),
        budget_stop=legion_info["budget_stop"],
        legion_run_dir=legion_info["legion_run_dir"],
        started_at=str(legion_info["started_at"] or wall_started_dt.isoformat()),
        ended_at=str(legion_info["ended_at"] or wall_ended_dt.isoformat()),
        elapsed_seconds=round(elapsed, 2),
        exit_code=int(proc.returncode),
        world_spent_at_exit_usd=round(world_spent, 6),
        world_budget_exhausted=world_exhausted,
    )
    save_run_meta(run_out / "run_meta.json", meta)

    if args.manifest.strip():
        manifest_path = Path(args.manifest.strip())
        if not manifest_path.is_absolute():
            manifest_path = (PROJECT_ROOT / manifest_path).resolve()
        upsert_manifest_run(
            manifest_path,
            ManifestRunEntry(run_id=run_id, agents=args.agents, seed=args.seed),
            defaults={
                "mode": effective_mode,
                "min_delta_f1": effective_min_delta,
                "target_budget_usd": float(args.agent_budget),
                "world_budget_usd": world_cap,
            },
        )
        print(f"[{run_id}] Registered run in manifest: {manifest_path}")

    if export_data:
        print("\n=== Dev Leaderboard ===")
        print(f"{'Candidate':26s} {'Agent':14s} {'CombF1':>7s} {'PresF1':>7s} {'SpanF1':>7s} {'$/1k':>8s} {'p95s':>6s}  Note")
        for row in export_data.get("dev_leaderboard", []):
            mark = "*" if row.get("is_pareto") else " "
            print(
                f"{mark}{row['candidate_id']:25s} {row['agent']:14s} "
                f"{row['combined_f1']:7.4f} {row['presence_f1']:7.4f} {row['span_f1']:7.4f} "
                f"${row['usd_per_1k_docs']:7.2f} {row['p95_s']:6.2f}  {row['note'][:45]}"
            )
        print(
            f"\nWorld spend: ${world_spent:.4f} / ${world_cap:.2f} "
            f"(OpenRouter=${budget_doc.get('openrouter_usd', 0):.4f}, "
            f"Jev=${budget_doc.get('jev_usd', 0):.4f}, GPU=${budget_doc.get('gpu_usd', 0):.4f})"
        )
    print(f"Artifacts saved under: {run_out} (stop_reason={meta.stop_reason})")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
