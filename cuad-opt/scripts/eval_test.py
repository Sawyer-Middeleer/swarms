"""Evaluate the discovered `dev` Pareto frontier candidates on the hidden `test` split (60 PDFs).

Usage:
    uv run python scripts/eval_test.py [--candidates id1 id2]
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tarfile
from pathlib import Path

import httpx
from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_ENV = PROJECT_ROOT / ".env.local"


def _load_env() -> dict[str, str]:
    merged = dict(os.environ)
    if LOCAL_ENV.is_file():
        for k, v in dotenv_values(LOCAL_ENV).items():
            if v is not None and not merged.get(k):
                merged[k] = v
    return merged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run final unbiased hidden-test eval on dev Pareto winners.")
    parser.add_argument("--candidates", nargs="*", default=[], help="Optional explicit candidate_ids (default: dev Pareto frontier)")
    args = parser.parse_args(argv)

    env = _load_env()
    for req in ("CUAD_WORLD_URL", "LEGION_WORLD_ADMIN_TOKEN"):
        if not env.get(req):
            print(f"Missing {req}.", file=sys.stderr)
            return 2

    world_url = env["CUAD_WORLD_URL"].rstrip("/")
    headers = {"X-World-Token": env["LEGION_WORLD_ADMIN_TOKEN"]}

    with httpx.Client(timeout=600.0, follow_redirects=True) as client:
        exp = client.get(f"{world_url}/_admin/export", headers=headers)
        exp.raise_for_status()
        with tarfile.open(fileobj=io.BytesIO(exp.content), mode="r:gz") as tar:
            state = json.loads(tar.extractfile("export.json").read().decode("utf-8"))

        dev_rows = state.get("dev_leaderboard", [])
        targets = args.candidates or [r["candidate_id"] for r in dev_rows if r.get("is_pareto")]
        if not targets:
            print("No dev Pareto candidates found to evaluate on hidden test.")
            return 1

        print(f"Evaluating {len(targets)} candidate(s) on hidden `test` split (60 PDFs)...")
        results = []
        for idx, cid in enumerate(targets):
            er = client.post(
                f"{world_url}/_admin/eval_split",
                headers=headers,
                json={
                    "candidate_id": f"test-{cid}",
                    "patch": "",
                    "split": "test",
                    "parent_id": cid,
                    "agent_name": "test-eval",
                    "note": f"hidden test for {cid}",
                    "promote_if_pareto": False,
                    # Grant post-run hidden-test budget headroom once on the first test call.
                    "bump_budget_usd": 2.0 if idx == 0 else 0.0,
                },
            )
            er.raise_for_status()
            res = er.json()["result"]
            results.append((cid, res))
            print(
                f"  {cid:26s} -> test combined_f1={res['combined_f1']:.4f} "
                f"(pres={res['presence_f1']:.4f}, span={res['span_f1']:.4f}) "
                f"$/1k=${res['usd_per_1k_docs']:.2f} p95={res['p95_s']:.2f}s"
            )

    run_id = state.get("run_id", "latest")
    out_path = PROJECT_ROOT / "runs" / run_id / "test_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps([{"dev_candidate_id": cid, **res} for cid, res in results], indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved hidden-test report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
