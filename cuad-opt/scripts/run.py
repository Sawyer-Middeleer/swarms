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
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SWARMS_ROOT = PROJECT_ROOT.parent
LEGION_ROOT = SWARMS_ROOT / "legion"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scaling.launch import (  # noqa: E402
    DEFAULT_LOCAL_MSGBOARD_PORT,
    DEFAULT_LOCAL_WORLD_PORT,
    archive_legion_bundle,
    check_local_memory_warning,
    resolve_local_backend_urls,
    resolve_spec_and_task,
    snapshot_legion_dirs,
    validate_launch_limits,
)
from scaling.manifest import upsert_manifest_run  # noqa: E402
from scaling.schemas import ManifestRunEntry, RunMeta, save_run_meta  # noqa: E402
from scaling.timeline import sum_opt_world_spend_usd  # noqa: E402
from scripts._common import (  # noqa: E402
    apply_local_stack_tokens,
    ensure_pipeline_bundle,
    load_env,
    provision_world_bot,
)


def _relative_label(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _absolutize_rel_path(val: Any, base_dir: Path) -> Any:
    if isinstance(val, str) and val.strip():
        p = Path(val).expanduser()
        if not p.is_absolute():
            return str((base_dir / p).resolve())
    return val


def _resolve_effective_spec_for_legion(
    spec_path: Path,
    task_dir: Path,
    *,
    out_dir: Path | None,
) -> tuple[Path, Path | None]:
    """Emit a resolved spec YAML when `task_dir` diverges from `spec_path`'s `task.path`."""
    if not spec_path.is_file():
        return spec_path, None

    doc = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        return spec_path, None

    here = spec_path.parent
    task_block = doc.get("task")
    raw_task_path = task_block.get("path") if isinstance(task_block, dict) else None
    if isinstance(raw_task_path, str) and raw_task_path.strip():
        resolved_spec_task = (here / Path(raw_task_path).expanduser()).resolve()
        if resolved_spec_task == task_dir.resolve():
            return spec_path, None

    if not isinstance(task_block, dict):
        task_block = {}
        doc["task"] = task_block
    task_block["path"] = str(task_dir.resolve())

    for field in ("team_file", "output_dir", "tools_dir", "resources_dir"):
        if field in doc:
            doc[field] = _absolutize_rel_path(doc[field], here)

    def _absolutize_loop(loop_obj: Any) -> None:
        if not isinstance(loop_obj, dict):
            return
        if "prompt_file" in loop_obj:
            loop_obj["prompt_file"] = _absolutize_rel_path(loop_obj["prompt_file"], here)
        if isinstance(loop_obj.get("final"), dict) and "prompt_file" in loop_obj["final"]:
            loop_obj["final"]["prompt_file"] = _absolutize_rel_path(loop_obj["final"]["prompt_file"], here)

    _absolutize_loop(doc.get("loop"))
    agents_block = doc.get("agents")
    if isinstance(agents_block, dict) and isinstance(agents_block.get("roles"), dict):
        for role in agents_block["roles"].values():
            if isinstance(role, dict):
                if "role_file" in role:
                    role["role_file"] = _absolutize_rel_path(role["role_file"], here)
                _absolutize_loop(role.get("loop"))

    temp_dir: Path | None = None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        resolved_path = out_dir / "spec.resolved.yaml"
    else:
        temp_dir = Path(tempfile.mkdtemp(prefix="cuad-spec-"))
        resolved_path = temp_dir / "spec.resolved.yaml"
    resolved_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return resolved_path, temp_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the cuad-opt optimization swarm on Modal or local Docker.")
    parser.add_argument(
        "--backend",
        choices=("modal", "local"),
        default="modal",
        help="Execution backend: 'modal' cloud sandboxes (default) or 'local' Docker + GPU stack",
    )
    parser.add_argument(
        "--world-port",
        type=int,
        default=DEFAULT_LOCAL_WORLD_PORT,
        help="Local World HTTP port when --backend local (default: 8781)",
    )
    parser.add_argument(
        "--msgboard-port",
        type=int,
        default=DEFAULT_LOCAL_MSGBOARD_PORT,
        help="Local Msgboard HTTP port when --backend local (default: 8782)",
    )
    parser.add_argument(
        "--container-host",
        default="",
        help="Optional hostname/IP containers use to reach local World/Msgboard (auto-detects WSL2 IP or host.docker.internal)",
    )
    parser.add_argument("--spec", default="", help="Spec YAML (default: auto-selected by --agents, --mode, --backend)")
    parser.add_argument("--agents", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1, help="Sweep seed index recorded in run_meta.json and manifest")
    parser.add_argument("--mode", choices=("no_llm_accuracy", "accuracy", "pareto"), default=None)
    parser.add_argument("--min-delta-f1", type=float, default=None, help="Minimum dev combined_f1 gain to promote")
    parser.add_argument("--loop-until", default="12h", help="Clock time ceiling (budget_usd should bind first)")
    parser.add_argument("--timeout", type=int, default=45000, help="Hard run timeout in seconds (must exceed --loop-until)")
    parser.add_argument("--trial-hours", type=float, default=16.0, help="Per-trial sandbox lifetime in hours (<23.3h on Modal)")
    parser.add_argument("--agent-max-turns", type=int, default=50, help="Per-turn LLM call checkpoint stride")
    parser.add_argument("--world-budget", type=float, default=None, help="Safety World eval + GPU USD cap")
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
    parser.add_argument("--dry-run", action="store_true", help="Validate spec & limits without touching Modal or local stack")
    args = parser.parse_args(argv)

    env = load_env(PROJECT_ROOT)
    if args.backend == "local":
        env = apply_local_stack_tokens(env, PROJECT_ROOT)
        local_urls = resolve_local_backend_urls(
            world_port=args.world_port,
            msgboard_port=args.msgboard_port,
            container_host=args.container_host.strip() or None,
        )
        host_world_url = local_urls["host_world_url"]
        host_msgboard_url = local_urls["host_msgboard_url"]
        env["CUAD_WORLD_URL"] = local_urls["container_world_url"]
        env["MSGBOARD_URL"] = local_urls["container_msgboard_url"]
    else:
        host_world_url = env.get("CUAD_WORLD_URL", "").rstrip("/")
        host_msgboard_url = env.get("MSGBOARD_URL", "").rstrip("/")

    reuse_id = args.reuse_run.strip()

    effective_mode: str | None = args.mode
    effective_min_delta: float | None = args.min_delta_f1
    effective_world_budget: float | None = args.world_budget

    if reuse_id and not args.dry_run:
        if not host_world_url:
            print(
                "Missing required env var CUAD_WORLD_URL. Run `uv run python scripts/setup_modal.py` first.",
                file=sys.stderr,
            )
            return 2
        if not env.get("LEGION_WORLD_ADMIN_TOKEN"):
            hint = (
                "Start `uv run python scripts/local_stack.py up` first."
                if args.backend == "local"
                else "Run `uv run python scripts/setup_modal.py` first."
            )
            print(f"Missing required env var LEGION_WORLD_ADMIN_TOKEN. {hint}", file=sys.stderr)
            return 2
        with httpx.Client(timeout=60.0, follow_redirects=True) as client:
            st = client.get(
                f"{host_world_url}/_admin/state",
                headers={"X-World-Token": env["LEGION_WORLD_ADMIN_TOKEN"]},
            )
            st.raise_for_status()
            state = st.json()

        active_id = str(state.get("run_id") or "")
        if active_id != reuse_id:
            print(
                f"Active World run_id is {active_id!r}, expected --reuse-run {reuse_id!r}. Aborting.",
                file=sys.stderr,
            )
            return 2

        world_mode = str(state.get("mode") or "")
        if effective_mode is not None and world_mode and effective_mode != world_mode:
            print(
                f"--mode={effective_mode!r} mismatches active World run {reuse_id!r} mode={world_mode!r}. Aborting.",
                file=sys.stderr,
            )
            return 2
        world_min_delta = state.get("min_delta_f1")
        if (
            effective_min_delta is not None
            and world_min_delta is not None
            and abs(float(effective_min_delta) - float(world_min_delta)) > 1e-9
        ):
            print(
                f"--min-delta-f1={effective_min_delta} mismatches active World run {reuse_id!r} "
                f"min_delta_f1={world_min_delta}. Aborting.",
                file=sys.stderr,
            )
            return 2
        budget_info = state.get("budget") if isinstance(state.get("budget"), dict) else {}
        world_cap_state = budget_info.get("budget_cap_usd")
        if (
            effective_world_budget is not None
            and world_cap_state is not None
            and abs(float(effective_world_budget) - float(world_cap_state)) > 1e-6
        ):
            print(
                f"--world-budget={effective_world_budget} mismatches active World run {reuse_id!r} "
                f"budget_cap_usd={world_cap_state}. Aborting.",
                file=sys.stderr,
            )
            return 2

        if world_mode:
            effective_mode = world_mode
        if world_min_delta is not None:
            effective_min_delta = float(world_min_delta)
        if world_cap_state is not None:
            effective_world_budget = float(world_cap_state)

    resolved_mode = effective_mode or "no_llm_accuracy"
    resolved_min_delta = float(effective_min_delta) if effective_min_delta is not None else 0.005
    resolved_world_budget = float(effective_world_budget) if effective_world_budget is not None else 15.0

    try:
        validate_launch_limits(
            agents=args.agents,
            budget_usd=args.agent_budget,
            world_budget_usd=resolved_world_budget,
            loop_until=args.loop_until,
            run_timeout_s=args.timeout,
            trial_hours=args.trial_hours,
            agent_max_turns=args.agent_max_turns,
            backend=args.backend,
        )
    except ValueError as exc:
        print(f"Invalid launch configuration: {exc}", file=sys.stderr)
        return 2

    spec_path, task_dir, has_msgboard = resolve_spec_and_task(
        PROJECT_ROOT,
        agents=args.agents,
        mode=resolved_mode,
        backend=args.backend,
        spec_arg=args.spec.strip() or None,
        task_dir_arg=args.task_dir.strip() or None,
    )
    if args.backend == "local":
        mem_warn = check_local_memory_warning(args.agents, task_dir)
        if mem_warn:
            print(mem_warn, file=sys.stderr)
    run_id = (
        reuse_id
        or args.run_id.strip()
        or f"cuad-n{args.agents}-s{args.seed}-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}"
    )
    task_bundle_path = task_dir / "environment" / "pipeline.bundle"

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
            f"[dry-run] run_id={run_id} backend={args.backend} agents={args.agents} seed={args.seed} mode={resolved_mode} "
            f"spec={_relative_label(spec_path, PROJECT_ROOT)} task_dir={_relative_label(task_dir, PROJECT_ROOT)} "
            f"msgboard={has_msgboard}"
        )
        if args.backend == "local":
            print(
                f"[dry-run] local urls: host_world={host_world_url} container_world={parse_env['CUAD_WORLD_URL']}"
                + (
                    f" host_msgboard={host_msgboard_url} container_msgboard={parse_env['MSGBOARD_URL']}"
                    if has_msgboard
                    else ""
                )
            )
        print(
            f"[dry-run] limits: budget_usd=${args.agent_budget:.2f} world_budget=${resolved_world_budget:.2f} "
            f"loop_until={args.loop_until} timeout={args.timeout}s trial_hours={args.trial_hours:g} "
            f"agent_max_turns={args.agent_max_turns}"
        )
        effective_spec_path, temp_dir = _resolve_effective_spec_for_legion(spec_path, task_dir, out_dir=None)
        try:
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
                        f"s = harbor_spec(Path({str(effective_spec_path)!r})); "
                        "print('Spec OK:', s.swarm, list(s.types))"
                    ),
                ],
                env=parse_env,
                capture_output=True,
                text=True,
                check=False,
            )
        finally:
            if temp_dir is not None:
                shutil.rmtree(temp_dir, ignore_errors=True)
        print((check.stdout or check.stderr).strip())
        if missing:
            print(f"Note: set {', '.join(missing)} before running live.")
        return check.returncode

    live_required = [*required_env, "LEGION_WORLD_ADMIN_TOKEN"]
    for req in live_required:
        if not env.get(req):
            hint = (
                "Start `uv run python scripts/local_stack.py up` first."
                if args.backend == "local"
                else "Run `uv run python scripts/setup_modal.py` first."
            )
            print(f"Missing required env var {req}. {hint}", file=sys.stderr)
            return 2

    run_out = PROJECT_ROOT / "runs" / run_id
    run_out.mkdir(parents=True, exist_ok=True)

    if not reuse_id:
        ensure_pipeline_bundle(task_bundle_path, ref=args.pipeline_ref)
        with httpx.Client(timeout=600.0, follow_redirects=True) as client:
            bot_headers: dict[str, str] = {}
            if has_msgboard:
                print(
                    f"[{run_id}] Resetting Msgboard & provisioning world-bot "
                    f"(mode={resolved_mode}, min_delta_f1={resolved_min_delta}, budget=${resolved_world_budget:.2f})..."
                )
                mr = client.post(
                    f"{host_msgboard_url}/_admin/reset",
                    headers={"Authorization": f"Bearer {env['MSGBOARD_OPERATOR_TOKEN']}"},
                    json={"run_id": run_id, "wipe": True},
                )
                mr.raise_for_status()
                bot_headers = provision_world_bot(client, host_msgboard_url, env["MSGBOARD_OPERATOR_TOKEN"])
            else:
                print(
                    f"[{run_id}] Seeding WorldService (solo N=1, no Msgboard; "
                    f"mode={resolved_mode}, min_delta_f1={resolved_min_delta}, budget=${resolved_world_budget:.2f})..."
                )
            world_url = host_world_url
            admin_headers = {"X-World-Token": env["LEGION_WORLD_ADMIN_TOKEN"]}
            wr = client.post(
                f"{world_url}/_admin/reset",
                params={
                    "run_id": run_id,
                    "budget_cap_usd": str(resolved_world_budget),
                    "mode": resolved_mode,
                    "min_delta_f1": str(resolved_min_delta),
                },
                headers={**admin_headers, **bot_headers},
                content=task_bundle_path.read_bytes(),
            )
            wr.raise_for_status()

            if resolved_mode in ("accuracy", "no_llm_accuracy"):
                cand_id, extra_env, note = ("baseline-v0", {}, "v0 baseline (BM25 + regex)")
            else:
                cand_id, extra_env, note = (
                    "baseline-v1",
                    {"CUAD_BASELINE_MODEL": "google/gemini-2.5-flash"},
                    "v1 baseline (google/gemini-2.5-flash)",
                )
            print(f"[{run_id}] Evaluating {note} on `dev`...")
            er = client.post(
                f"{world_url}/_admin/eval_split",
                headers=admin_headers,
                json={
                    "candidate_id": cand_id,
                    "patch": "",
                    "split": "dev",
                    "parent_id": "main",
                    "agent_name": "baseline",
                    "note": note,
                    "promote_if_pareto": False,
                    "extra_env": extra_env,
                },
            )
            er.raise_for_status()
    else:
        print(
            f"[{run_id}] Attaching to existing seeded run "
            f"(mode={resolved_mode}, min_delta_f1={resolved_min_delta}, world_cap=${resolved_world_budget:.2f})."
        )

    effective_spec_path, _ = _resolve_effective_spec_for_legion(spec_path, task_dir, out_dir=run_out)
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
        str(effective_spec_path),
        "--prompt",
        prompt_text,
        "--until",
        "idle",
    ]
    print(
        f"[{run_id}] Launching {args.agents}-agent cuad-opt run "
        f"(budget=${args.agent_budget:.2f}, clock={args.loop_until}, world_cap=${resolved_world_budget:.2f})..."
    )
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, env=legion_env, check=False)
    elapsed = time.monotonic() - started
    wall_ended_dt = datetime.now(UTC)
    print(f"[{run_id}] Legion exited with code {proc.returncode} after {elapsed:.1f}s")

    print(f"[{run_id}] Exporting World leaderboard, spend ledger, and pipeline bundle...")
    with httpx.Client(timeout=180.0, follow_redirects=True) as client:
        exp = client.get(
            f"{host_world_url}/_admin/export",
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
            resolved_mode = str(export_data["mode"])
        if export_data.get("min_delta_f1") is not None:
            resolved_min_delta = float(export_data["min_delta_f1"])

    budget_doc = export_data.get("budget") if isinstance(export_data.get("budget"), dict) else {}
    opt_spend = sum_opt_world_spend_usd(export_data) if export_data else None
    world_spent = opt_spend if opt_spend is not None else float(budget_doc.get("spent_usd", 0.0))
    world_cap = float(budget_doc.get("budget_cap_usd", resolved_world_budget))
    world_exhausted = world_cap > 0 and world_spent >= world_cap - 1e-6

    meta = RunMeta(
        run_id=run_id,
        agents=args.agents,
        seed=args.seed,
        mode=resolved_mode,  # type: ignore[arg-type]
        min_delta_f1=resolved_min_delta,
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
        backend=args.backend,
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
                "mode": resolved_mode,
                "min_delta_f1": resolved_min_delta,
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
