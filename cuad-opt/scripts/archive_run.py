"""Archive full post-run state (World export, Legion logs, Msgboard transcript, artifact sources).

Usage:
    uv run python scripts/archive_run.py <run_id> [--skip-msgboard] [--force]
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scaling.launch import (  # noqa: E402
    DEFAULT_LOCAL_MSGBOARD_PORT,
    DEFAULT_LOCAL_WORLD_PORT,
    archive_legion_bundle,
    resolve_local_backend_urls,
)
from scaling.schemas import RunMeta, load_run_meta, save_run_meta  # noqa: E402
from scaling.timeline import sum_opt_world_spend_usd  # noqa: E402
from scripts._common import apply_local_stack_tokens, load_env  # noqa: E402

ARTIFACTS_VOL_NAME = "cuad-opt-artifacts"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Archive complete World export, Legion events, Msgboard logs, and artifact source files."
    )
    parser.add_argument("run_id")
    parser.add_argument(
        "--backend",
        choices=("modal", "local"),
        default="",
        help="Execution backend override (default: inferred from runs/<run_id>/run_meta.json, else 'modal')",
    )
    parser.add_argument("--world-port", type=int, default=DEFAULT_LOCAL_WORLD_PORT)
    parser.add_argument("--msgboard-port", type=int, default=DEFAULT_LOCAL_MSGBOARD_PORT)
    parser.add_argument("--skip-msgboard", action="store_true")
    parser.add_argument("--force", action="store_true", help="Archive even if World active run_id differs")
    args = parser.parse_args(argv)

    run_dir = PROJECT_ROOT / "runs" / args.run_id
    existing_meta: RunMeta | None = None
    if (run_dir / "run_meta.json").is_file():
        existing_meta = load_run_meta(run_dir)

    backend = args.backend or (existing_meta.backend if existing_meta is not None else "modal")

    env = load_env(PROJECT_ROOT)
    if backend == "local":
        env = apply_local_stack_tokens(env, PROJECT_ROOT)
        local_urls = resolve_local_backend_urls(world_port=args.world_port, msgboard_port=args.msgboard_port)
        world_url = local_urls["host_world_url"]
        mb_base_url = local_urls["host_msgboard_url"]
        if not env.get("LEGION_WORLD_ADMIN_TOKEN"):
            print("Missing required env var LEGION_WORLD_ADMIN_TOKEN.", file=sys.stderr)
            return 2
    else:
        for req in ("CUAD_WORLD_URL", "LEGION_WORLD_ADMIN_TOKEN"):
            if not env.get(req):
                print(f"Missing required env var {req}.", file=sys.stderr)
                return 2
        world_url = env["CUAD_WORLD_URL"].rstrip("/")
        mb_base_url = env.get("MSGBOARD_URL", "").rstrip("/")

    admin_hdrs = {"X-World-Token": env["LEGION_WORLD_ADMIN_TOKEN"]}

    with httpx.Client(timeout=180.0, follow_redirects=True) as client:
        st = client.get(f"{world_url}/_admin/state", headers=admin_hdrs)
        st.raise_for_status()
        active_run_id = str(st.json().get("run_id") or "")
        if not args.force and active_run_id != args.run_id:
            print(
                f"Refusing to overwrite runs/{args.run_id}: World active run_id is {active_run_id!r} "
                f"(pass --force to override).",
                file=sys.stderr,
            )
            return 2

        run_dir.mkdir(parents=True, exist_ok=True)
        r = client.get(f"{world_url}/_admin/export", headers=admin_hdrs)
        r.raise_for_status()
        with tarfile.open(fileobj=io.BytesIO(r.content), mode="r:gz") as tar:
            tar.extractall(path=run_dir, filter="data")
        print(f"[{args.run_id}] Saved fresh World export -> {run_dir}")

        skip_mb = args.skip_msgboard or (existing_meta is not None and existing_meta.agents == 1)
        if not skip_mb and mb_base_url and env.get("MSGBOARD_OPERATOR_TOKEN"):
            mb_url = mb_base_url
            mb_hdrs = {"Authorization": f"Bearer {env['MSGBOARD_OPERATOR_TOKEN']}"}
            ch_r = client.get(f"{mb_url}/v1/channels", headers=mb_hdrs)
            ch_r.raise_for_status()
            channels = ch_r.json().get("channels", [])
            dump = {"channels": []}
            total_msgs = 0
            for ch in channels:
                msgs = []
                after = 0
                seen_ids = set()
                for _ in range(100):
                    mr = client.get(
                        f"{mb_url}/v1/channels/{ch['id']}/messages",
                        headers=mb_hdrs,
                        params={"after": after, "limit": 200},
                    )
                    mr.raise_for_status()
                    payload = mr.json()
                    batch = payload.get("messages", [])
                    new_batch = [m for m in batch if m.get("id") not in seen_ids]
                    if not new_batch:
                        break
                    for m in new_batch:
                        seen_ids.add(m.get("id"))
                    msgs.extend(new_batch)
                    nxt = payload.get("next_cursor")
                    if not nxt or nxt == after:
                        break
                    after = nxt
                total_msgs += len(msgs)
                dump["channels"].append({**ch, "messages": msgs})
            (run_dir / "msgboard.json").write_text(json.dumps(dump, indent=2) + "\n", encoding="utf-8")
            print(f"[{args.run_id}] Saved Msgboard archive ({len(channels)} channels, {total_msgs} messages)")

    legion_info = archive_legion_bundle(
        PROJECT_ROOT / ".legion",
        args.run_id,
        run_dir,
        explicit_dir=existing_meta.legion_run_dir if existing_meta is not None else None,
    )
    if legion_info["legion_run_dir"]:
        print(f"[{args.run_id}] Archived Legion bundle ({legion_info['legion_run_dir']}, stop_reason={legion_info['stop_reason']})")

    exp = json.loads((run_dir / "export.json").read_text(encoding="utf-8"))
    if existing_meta is not None:
        budget_doc = exp.get("budget") if isinstance(exp.get("budget"), dict) else {}
        opt_spend = sum_opt_world_spend_usd(exp)
        world_spent = (
            opt_spend
            if opt_spend is not None
            else float(budget_doc.get("spent_usd", existing_meta.world_spent_at_exit_usd))
        )
        world_cap = float(existing_meta.world_budget_usd)
        updated = existing_meta.model_copy(
            update={
                "mode": str(exp.get("mode") or existing_meta.mode),
                "min_delta_f1": float(exp.get("min_delta_f1", existing_meta.min_delta_f1)),
                "stop_reason": (
                    str(legion_info["stop_reason"])
                    if legion_info["legion_run_dir"] is not None
                    else existing_meta.stop_reason
                ),
                "budget_stop": (
                    legion_info["budget_stop"]
                    if legion_info["legion_run_dir"] is not None
                    else existing_meta.budget_stop
                ),
                "legion_run_dir": legion_info["legion_run_dir"] or existing_meta.legion_run_dir,
                "started_at": str(legion_info["started_at"] or existing_meta.started_at),
                "ended_at": str(legion_info["ended_at"] or existing_meta.ended_at),
                "world_spent_at_exit_usd": round(world_spent, 6),
                "world_budget_exhausted": world_cap > 0 and world_spent >= world_cap - 1e-6,
            }
        )
        save_run_meta(run_dir / "run_meta.json", updated)

    out_root = run_dir / "artifacts_src"
    out_root.mkdir(parents=True, exist_ok=True)
    profile_args = ["--profile", env["MODAL_PROFILE"]] if env.get("MODAL_PROFILE") else []
    local_artifacts_root = PROJECT_ROOT / "local_state" / "artifacts"
    count = 0
    for a in exp.get("artifacts", []):
        name = a["artifact_name"]
        for f in a.get("files", []):
            if f.endswith((".py", ".json")) and "tokenizer" not in f:
                dst = out_root / name / f
                dst.parent.mkdir(parents=True, exist_ok=True)
                if backend == "local":
                    src = local_artifacts_root / args.run_id / name / f
                    if src.is_file():
                        shutil.copy2(src, dst)
                        count += 1
                else:
                    proc = subprocess.run(
                        [
                            "uv",
                            "run",
                            "modal",
                            "volume",
                            "get",
                            ARTIFACTS_VOL_NAME,
                            f"/{args.run_id}/{name}/{f}",
                            str(dst),
                            "--force",
                            *profile_args,
                        ],
                        capture_output=True,
                        text=True,
                    )
                    if proc.returncode == 0:
                        count += 1
    print(f"[{args.run_id}] Archived {count} artifact source/meta files -> {out_root}")
    print(
        f"[{args.run_id}] Summary: dev={len(exp.get('dev_leaderboard', []))} "
        f"test={len(exp.get('test_leaderboard', []))} artifacts={len(exp.get('artifacts', []))}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
