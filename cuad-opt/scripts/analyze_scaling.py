"""Offline CLI for Toby Ord lambda, Equal-Budget Ladder, and structural diagnostics.

Usage:
    uv run python scripts/analyze_scaling.py --manifest scaling_manifest.json --out-dir reports/scaling
    uv run --extra analysis python scripts/analyze_scaling.py --manifest scaling_manifest.json --out-dir reports/scaling --figures
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scaling.report import analyze_sweep, render_report_markdown  # noqa: E402
from scaling.schemas import atomic_write_json, atomic_write_text  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyze a matched-compute cuad-opt scaling sweep (pure stdlib; optional --figures)."
    )
    parser.add_argument("--manifest", type=Path, required=True, help="Path to scaling_manifest.json")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for scaling_report.{json,md} and figures/")
    parser.add_argument(
        "--milestones",
        nargs="+",
        type=float,
        default=[0.55, 0.60, 0.65, 0.70, 0.72],
        help="Hidden-test combined_f1 milestones for censored speedup/compute-multiplier tables",
    )
    parser.add_argument("--n-grid", type=int, default=25, help="Number of log2-spaced shared compute grid points")
    parser.add_argument("--n-boot", type=int, default=2000, help="Stratified seed-cluster bootstrap replicates")
    parser.add_argument("--bootstrap-seed", type=int, default=0, help="Deterministic RNG seed for bootstrap CIs")
    parser.add_argument(
        "--allow-checksum-warn",
        action="store_true",
        help="Log checksum mismatches as warnings instead of raising TimelineIntegrityError",
    )
    parser.add_argument(
        "--figures",
        action="store_true",
        help="Render optional PNG figures into <out-dir>/figures/ (requires `uv sync --extra analysis`)",
    )
    args = parser.parse_args(argv)

    report = analyze_sweep(
        args.manifest,
        milestones=args.milestones,
        n_grid=args.n_grid,
        n_boot=args.n_boot,
        bootstrap_seed=args.bootstrap_seed,
        strict_checksum=not args.allow_checksum_warn,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "scaling_report.json"
    md_path = out_dir / "scaling_report.md"

    atomic_write_json(json_path, report)
    atomic_write_text(md_path, render_report_markdown(report))
    print(f"Wrote {json_path} and {md_path}")

    if args.figures:
        try:
            from scaling.figures import render_scaling_figures

            paths = render_scaling_figures(report, out_dir / "figures")
        except ImportError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(f"Rendered {len(paths)} figure(s) under {out_dir / 'figures'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
