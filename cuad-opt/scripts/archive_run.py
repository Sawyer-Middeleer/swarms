"""Archive full post-run state (World export, Msgboard transcript, artifact sources) for a cuad-opt run.

Usage:
    uv run python scripts/archive_run.py <run_id> [--skip-msgboard]
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import tarfile
from pathlib import Path

import httpx
from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_ENV = PROJECT_ROOT / ".env.local"
MSGBOARD_ENV = PROJECT_ROOT.parent / "infra" / ".env.msgboard"


def _load_env() -> dict[str, str]:
    merged = dict(os.environ)
    for p in (LOCAL_ENV, MSGBOARD_ENV):
        if p.is_file():
            for k, v in dotenv_values(p).items():
                if v is not None and not merged.get(k):
                    merged[k] = v
    return merged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Archive complete World export, Msgboard logs, and artifact source files.")
    parser.add_argument("run_id")
    parser.add_argument("--skip-msgboard", action="store_true")
    args = parser.parse_args(argv)

    env = _load_env()
    run_dir = PROJECT_ROOT / "runs" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    with httpx.Client(timeout=180.0, follow_redirects=True) as client:
        r = client.get(
            f"{env['CUAD_WORLD_URL'].rstrip('/')}/_admin/export",
            headers={"X-World-Token": env["LEGION_WORLD_ADMIN_TOKEN"]},
        )
        r.raise_for_status()
        with tarfile.open(fileobj=io.BytesIO(r.content), mode="r:gz") as tar:
            tar.extractall(path=run_dir, filter="data")
        print(f"[{args.run_id}] Saved fresh World export -> {run_dir}")

        if not args.skip_msgboard and env.get("MSGBOARD_URL") and env.get("MSGBOARD_OPERATOR_TOKEN"):
            mb_url = env["MSGBOARD_URL"].rstrip("/")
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

    exp = json.loads((run_dir / "export.json").read_text(encoding="utf-8"))
    out_root = run_dir / "artifacts_src"
    out_root.mkdir(parents=True, exist_ok=True)
    count = 0
    for a in exp.get("artifacts", []):
        name = a["artifact_name"]
        for f in a.get("files", []):
            if f.endswith((".py", ".json")) and "tokenizer" not in f:
                dst = out_root / name / f
                dst.parent.mkdir(parents=True, exist_ok=True)
                proc = subprocess.run(
                    [
                        "uv",
                        "run",
                        "modal",
                        "volume",
                        "get",
                        "cuad-opt-state",
                        f"/artifacts/{args.run_id}/{name}/{f}",
                        str(dst),
                        "--force",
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
