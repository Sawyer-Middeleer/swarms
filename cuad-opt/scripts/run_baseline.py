"""Seed cuad-opt World with the v0 pipeline and run baseline anchor evaluation(s) on `dev`.

Usage:
    uv run python scripts/run_baseline.py
    uv run python scripts/run_baseline.py --mode pareto --world-budget 5.0 --min-delta-f1 0.0 --second-model google/gemini-2.5-flash
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASK_BUNDLE = PROJECT_ROOT / "task" / "agent" / "environment" / "pipeline.bundle"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts._common import ensure_pipeline_bundle, load_env, provision_world_bot  # noqa: E402


def _print_result(label: str, res: dict[str, Any]) -> None:
    print(f"\n=== {label} ({res['candidate_id']}) ===")
    print(
        f"  combined_f1={res['combined_f1']:.4f}  presence_f1={res['presence_f1']:.4f}  "
        f"span_f1={res['span_f1']:.4f}  hallucination_rate={res['hallucination_rate']:.4f}"
    )
    print(
        f"  eval_cost=${res['eval_cost_usd']:.4f}  $/1k_docs=${res['usd_per_1k_docs']:.2f}  "
        f"p50={res['p50_s']:.2f}s  p95={res['p95_s']:.2f}s  errors={res['error_count']}"
    )
    print("  Worst 5 clauses:")
    for wc in res.get("worst_clauses", []):
        print(
            f"    - {wc['clause']:35s} combined={wc['combined_f1']:.3f} "
            f"(pres={wc['presence_f1']:.3f}, span={wc['span_f1']:.3f}, sup={wc['support']}, fp={wc['fp']}, fn={wc['fn']})"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seed cuad-opt World and run baseline anchor(s).")
    parser.add_argument("--run-id", default="", help="Optional run slug")
    parser.add_argument("--world-budget", type=float, default=15.0, help="Total World USD budget cap")
    parser.add_argument("--mode", choices=("pareto", "accuracy", "no_llm_accuracy"), default="no_llm_accuracy")
    parser.add_argument("--min-delta-f1", type=float, default=0.005, help="Minimum dev combined_f1 gain over main required to promote & wake peers")
    parser.add_argument("--pipeline-ref", default="HEAD", help="Git ref in pipeline/ to seed")
    parser.add_argument("--bundle-out", type=Path, default=TASK_BUNDLE, help="Where to write pipeline.bundle")
    parser.add_argument("--split", choices=("smoke", "dev"), default="dev")
    parser.add_argument("--model", default="google/gemini-2.5-flash", help="Primary baseline model (pareto mode only)")
    parser.add_argument("--second-model", default="", help="Optional second reference model anchor")
    args = parser.parse_args(argv)

    env = load_env(PROJECT_ROOT)
    for req in ("CUAD_WORLD_URL", "LEGION_WORLD_ADMIN_TOKEN"):
        if not env.get(req):
            print(f"Missing {req}. Run `uv run python scripts/setup_modal.py` first.", file=sys.stderr)
            return 2

    run_id = args.run_id.strip() or f"cuad-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}"
    sha = ensure_pipeline_bundle(args.bundle_out, ref=args.pipeline_ref)
    print(f"[{run_id}] Built {args.bundle_out.name} @ {sha[:10]} (ref={args.pipeline_ref})")

    world_url = env["CUAD_WORLD_URL"].rstrip("/")
    admin_headers = {"X-World-Token": env["LEGION_WORLD_ADMIN_TOKEN"]}

    with httpx.Client(timeout=600.0, follow_redirects=True) as client:
        if args.mode in ("accuracy", "no_llm_accuracy") and env.get("TYPESAFE_API_KEY"):
            ts_r = client.post(
                "https://api.typesafe.ai/v1/systemone",
                headers={"Authorization": f"Bearer {env['TYPESAFE_API_KEY'].strip()}", "Content-Type": "application/json"},
                json={
                    "model": "jev-latest",
                    "state": "Agreement dated January 1, 2025 between Acme Corp and Beta LLC.",
                    "questions": {"p": {"type": "noul", "instructions": "Contains parties?"}},
                },
                timeout=20.0,
            )
            if ts_r.status_code != 200:
                print(f"TypeSafe AI preflight failed ({ts_r.status_code}): {ts_r.text[:300]}", file=sys.stderr)
                return 2
            print("  TypeSafe AI preflight: OK (200)")

        bot_headers: dict[str, str] = {}
        # Reset Msgboard first so `world-bot` is provisioned on the fresh board before seeding World.
        if env.get("MSGBOARD_URL") and env.get("MSGBOARD_OPERATOR_TOKEN"):
            mr = client.post(
                f"{env['MSGBOARD_URL'].rstrip('/')}/_admin/reset",
                headers={"Authorization": f"Bearer {env['MSGBOARD_OPERATOR_TOKEN']}"},
                json={"run_id": run_id, "wipe": True},
            )
            mr.raise_for_status()
            print("  Msgboard reset:", mr.json())
            bot_headers = provision_world_bot(client, env["MSGBOARD_URL"], env["MSGBOARD_OPERATOR_TOKEN"])
            print(f"  Provisioned non-operator world-bot on #experiments (channel_id={bot_headers['X-Msgboard-Channel-Id']})")

        print(f"[{run_id}] Seeding WorldService (mode={args.mode}, budget_cap_usd=${args.world_budget:.2f}, min_delta_f1={args.min_delta_f1:.4f})...")
        r = client.post(
            f"{world_url}/_admin/reset",
            params={
                "run_id": run_id,
                "budget_cap_usd": str(args.world_budget),
                "mode": args.mode,
                "min_delta_f1": str(args.min_delta_f1),
            },
            headers={**admin_headers, **bot_headers},
            content=args.bundle_out.read_bytes(),
        )
        r.raise_for_status()
        print("  Seeded:", r.json())

        if args.mode in ("accuracy", "no_llm_accuracy"):
            anchors: list[tuple[str, str, str]] = [("baseline-v0", "", "v0 baseline (BM25 + regex)")]
        else:
            anchors = [("baseline-v1", args.model, f"v1 baseline ({args.model})")]
            if args.second_model.strip():
                anchors.append(("anchor-2", args.second_model.strip(), f"reference anchor ({args.second_model.strip()})"))

        saved: list[dict[str, Any]] = []
        for cand_id, model_name, note in anchors:
            print(f"\n[{run_id}] Evaluating {note} on `{args.split}`...")
            extra_env = {"CUAD_BASELINE_MODEL": model_name} if model_name else {}
            er = client.post(
                f"{world_url}/_admin/eval_split",
                headers=admin_headers,
                json={
                    "candidate_id": cand_id,
                    "patch": "",
                    "split": args.split,
                    "parent_id": "main",
                    "agent_name": "baseline",
                    "note": note,
                    "promote_if_pareto": False,
                    "extra_env": extra_env,
                },
            )
            er.raise_for_status()
            res = er.json()["result"]
            saved.append(res)
            _print_result(note, res)

    run_dir = PROJECT_ROOT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "baseline.json").write_text(
        json.dumps({"run_id": run_id, "world_budget_usd": args.world_budget, "anchors": saved}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nBaseline saved to {run_dir / 'baseline.json'}")
    print(f"Remaining World budget: ${saved[-1]['budget']['remaining_usd']:.4f} / ${args.world_budget:.2f}")
    print("To launch the 4-agent swarm on top of this baseline:")
    print(f"  uv run python scripts/run.py --reuse-run {run_id} --agents 4 --loop-until 12h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
