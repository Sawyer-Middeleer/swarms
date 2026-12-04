"""Idempotent, resumable hidden-test evaluator for promoted dev history (60 hidden PDFs).

Usage:
    uv run python scripts/eval_test.py --run-id <run_id> --dry-run
    uv run python scripts/eval_test.py --run-id <run_id>
    uv run python scripts/eval_test.py --candidates c-dev-1 c-dev-2
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scaling.launch import DEFAULT_LOCAL_WORLD_PORT, resolve_local_backend_urls  # noqa: E402
from scaling.schemas import (  # noqa: E402
    ScalingSchemaError,
    TestTrajectory,
    TestTrajectoryPoint,
    load_run_meta,
    load_test_trajectory,
    save_test_trajectory,
)
from scaling.test_eval import (  # noqa: E402
    build_test_trajectory,
    compute_budget_bump,
    find_errored_tests,
    make_trajectory_point,
    merge_trajectory_points,
    partition_existing_tests,
    select_trajectory_targets,
)
from scripts._common import apply_local_stack_tokens, load_env  # noqa: E402


def _checkpoint_save(
    out_path: Path,
    *,
    run_id: str,
    mode: str,
    min_delta_f1: float,
    points_by_order: dict[int, TestTrajectoryPoint],
    existing_points: Sequence[TestTrajectoryPoint] = (),
) -> TestTrajectory:
    updated = [points_by_order[idx] for idx in sorted(points_by_order)]
    if existing_points:
        final_points = merge_trajectory_points(existing_points, updated)
    else:
        final_points = updated
    traj = build_test_trajectory(
        run_id=run_id,
        mode=mode,
        min_delta_f1=min_delta_f1,
        points=final_points,
        evaluated_at=datetime.now(UTC).isoformat(),
    )
    save_test_trajectory(out_path, traj)
    return traj


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate promoted dev trajectory (plus baseline) on hidden test split."
    )
    parser.add_argument("--run-id", default="", help="Optional active World run_id guard")
    parser.add_argument(
        "--backend",
        choices=("modal", "local"),
        default="",
        help="Execution backend override (default: inferred from runs/<run-id>/run_meta.json, else 'modal')",
    )
    parser.add_argument(
        "--world-port",
        type=int,
        default=DEFAULT_LOCAL_WORLD_PORT,
        help="Local World HTTP port when backend is 'local' (default: 8781)",
    )
    parser.add_argument(
        "--candidates",
        nargs="*",
        default=[],
        help="Optional explicit dev candidate_ids (default: baseline-v0 + all promoted=1 + #1 dev)",
    )
    parser.add_argument(
        "--no-dev-best",
        action="store_true",
        help="Do not append an unpromoted #1 dev candidate to the promoted trajectory",
    )
    parser.add_argument(
        "--headroom-usd",
        type=float,
        default=1.0,
        help="Minimum remaining World USD headroom before sending bump_budget_usd",
    )
    parser.add_argument(
        "--bump-step-usd",
        type=float,
        default=2.0,
        help="World budget bump USD applied when remaining headroom drops below --headroom-usd",
    )
    parser.add_argument(
        "--out",
        default="",
        help="Optional output path (default: runs/<run_id>/test_trajectory.json)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show chronological target queue (cached vs pending) without calling eval_split",
    )
    args = parser.parse_args(argv)

    backend = args.backend
    if not backend and args.run_id.strip():
        meta_path = PROJECT_ROOT / "runs" / args.run_id.strip() / "run_meta.json"
        if meta_path.is_file():
            try:
                backend = load_run_meta(meta_path).backend
            except Exception:
                backend = "modal"
    backend = backend or "modal"

    env = load_env(PROJECT_ROOT, include_msgboard=False)
    if backend == "local":
        env = apply_local_stack_tokens(env, PROJECT_ROOT)
        world_url = resolve_local_backend_urls(world_port=args.world_port)["host_world_url"]
        if not env.get("LEGION_WORLD_ADMIN_TOKEN"):
            print("Missing LEGION_WORLD_ADMIN_TOKEN. Start `uv run python scripts/local_stack.py up` first.", file=sys.stderr)
            return 2
    else:
        for req in ("CUAD_WORLD_URL", "LEGION_WORLD_ADMIN_TOKEN"):
            if not env.get(req):
                print(f"Missing {req}.", file=sys.stderr)
                return 2
        world_url = env["CUAD_WORLD_URL"].rstrip("/")

    headers = {"X-World-Token": env["LEGION_WORLD_ADMIN_TOKEN"]}

    with httpx.Client(timeout=600.0, follow_redirects=True) as client:
        st = client.get(f"{world_url}/_admin/state", headers=headers)
        st.raise_for_status()
        state = st.json()

        active_run_id = str(state.get("run_id") or "")
        if args.run_id.strip() and active_run_id != args.run_id.strip():
            print(
                f"Active World run_id is {active_run_id!r}, expected --run-id {args.run_id.strip()!r}. Aborting.",
                file=sys.stderr,
            )
            return 2
        run_id = active_run_id or args.run_id.strip() or "latest"
        mode = str(state.get("mode") or "no_llm_accuracy")
        min_delta_f1 = float(state.get("min_delta_f1", 0.0))
        candidates = list(state.get("candidates") or [])

        try:
            targets = select_trajectory_targets(
                candidates,
                explicit_ids=args.candidates or None,
                include_dev_best=not args.no_dev_best,
            )
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2

        if not targets:
            print("No dev candidates found to evaluate on hidden test.")
            return 1

        cached_by_dev, pending_targets = partition_existing_tests(targets, candidates)
        errored_by_dev = find_errored_tests(targets, candidates)
        order_by_dev_id = {t.dev_candidate_id: idx for idx, t in enumerate(targets)}

        print(
            f"[{run_id}] Hidden-test trajectory: {len(targets)} target(s) "
            f"({len(cached_by_dev)} cached, {len(pending_targets)} pending)"
        )
        if args.dry_run:
            for idx, target in enumerate(targets):
                if target.dev_candidate_id in errored_by_dev:
                    status = "ERRORED"
                elif target.dev_candidate_id in cached_by_dev:
                    status = "CACHED"
                else:
                    status = "PENDING"
                flags = []
                if target.is_baseline:
                    flags.append("baseline")
                if target.is_promoted:
                    flags.append("promoted")
                if target.is_dev_best:
                    flags.append("dev_best")
                print(
                    f"  [{idx:02d}] {status:7s} {target.dev_candidate_id:26s} "
                    f"dev={float(target.dev_row.get('combined_f1', 0.0)):.4f} "
                    f"sha={str(target.dev_row.get('commit_sha', ''))[:8]} ({','.join(flags) or 'explicit'})"
                )
            return 0

        if errored_by_dev:
            errored_list = ", ".join(f"test-{cid}" for cid in sorted(errored_by_dev))
            print(
                f"Existing hidden-test row(s) in World have error_count > 0 ({errored_list}); "
                "cannot trust cached score or re-evaluate under the same candidate_id without DB collision.",
                file=sys.stderr,
            )
            return 1

        if args.out.strip():
            raw_out = Path(args.out.strip())
            out_path = raw_out if raw_out.is_absolute() else (PROJECT_ROOT / raw_out).resolve()
        else:
            out_path = PROJECT_ROOT / "runs" / run_id / "test_trajectory.json"

        existing_points: tuple[TestTrajectoryPoint, ...] = ()
        if args.candidates and out_path.is_file():
            try:
                existing_traj = load_test_trajectory(out_path)
            except (ScalingSchemaError, OSError) as exc:
                print(f"Cannot merge --candidates into existing {out_path}: {exc}", file=sys.stderr)
                return 2
            if existing_traj.run_id != run_id:
                print(
                    f"Existing {out_path} belongs to run_id={existing_traj.run_id!r}, "
                    f"not {run_id!r}. Aborting to avoid clobbering.",
                    file=sys.stderr,
                )
                return 2
            existing_points = existing_traj.points

        points_by_order: dict[int, TestTrajectoryPoint] = {}
        last_saved: TestTrajectory | None = None

        for target in targets:
            if target.dev_candidate_id in cached_by_dev:
                idx = order_by_dev_id[target.dev_candidate_id]
                pt = make_trajectory_point(target, cached_by_dev[target.dev_candidate_id], order=idx, cached=True)
                points_by_order[idx] = pt

        if points_by_order:
            last_saved = _checkpoint_save(
                out_path,
                run_id=run_id,
                mode=mode,
                min_delta_f1=min_delta_f1,
                points_by_order=points_by_order,
                existing_points=existing_points,
            )

        budget_info = state.get("budget") if isinstance(state.get("budget"), dict) else {}
        remaining_usd = float(budget_info.get("remaining_usd", 0.0))

        for target in pending_targets:
            bump = compute_budget_bump(
                remaining_usd=remaining_usd,
                headroom_usd=args.headroom_usd,
                bump_step_usd=args.bump_step_usd,
            )
            payload: dict[str, object] = {
                "candidate_id": target.test_candidate_id,
                "patch": "",
                "split": "test",
                "parent_id": target.dev_candidate_id,
                "agent_name": "test-eval",
                "note": f"hidden test for {target.dev_candidate_id}",
                "promote_if_pareto": False,
            }
            if bump > 0.0:
                payload["bump_budget_usd"] = bump

            er = client.post(f"{world_url}/_admin/eval_split", headers=headers, json=payload)
            er.raise_for_status()
            res = er.json()["result"]
            if isinstance(res.get("budget"), dict) and res["budget"].get("remaining_usd") is not None:
                remaining_usd = float(res["budget"]["remaining_usd"])

            idx = order_by_dev_id[target.dev_candidate_id]
            pt = make_trajectory_point(target, res, order=idx, cached=False)
            if pt.error_count > 0:
                print(
                    f"Hidden-test eval for {target.dev_candidate_id} returned error_count={pt.error_count}; "
                    "refusing to persist poisoned score to test_trajectory.json.",
                    file=sys.stderr,
                )
                return 1
            points_by_order[idx] = pt
            last_saved = _checkpoint_save(
                out_path,
                run_id=run_id,
                mode=mode,
                min_delta_f1=min_delta_f1,
                points_by_order=points_by_order,
                existing_points=existing_points,
            )

    display_points = (
        list(last_saved.points)
        if last_saved is not None
        else [points_by_order[idx] for idx in sorted(points_by_order)]
    )
    print(
        f"\n{'#':>2s} {'Candidate':26s} {'DevF1':>7s} {'TestF1':>7s} {'Gap':>7s} "
        f"{'$/1k':>7s} {'Flags':18s} {'Cached'}"
    )
    for pt in display_points:
        flags = ",".join(
            f
            for f, on in (("base", pt.is_baseline), ("promo", pt.is_promoted), ("best", pt.is_dev_best))
            if on
        )
        print(
            f"{pt.order:2d} {pt.dev_candidate_id:26s} {pt.dev_combined_f1:7.4f} {pt.test_combined_f1:7.4f} "
            f"{(pt.test_combined_f1 - pt.dev_combined_f1):+7.4f} ${pt.test_usd_per_1k_docs:6.2f} "
            f"{flags:18s} {str(pt.cached)}"
        )
    print(f"\nSaved hidden-test trajectory to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
