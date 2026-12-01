"""Optional publication-grade matplotlib figures for swarm-scaling sweeps.

Zero top-level imports of `numpy` or `matplotlib`: only loaded when `--figures` is passed.
Install optional dependencies with: `uv sync --extra analysis`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

# Warm-paper editorial palette matching `scripts/make_report_figures.py`.
BG = "#FAF9F6"
PANEL = "#FFFFFF"
BORDER = "#E2E0D8"
INK = "#141413"
MUTED = "#5E5D59"
GRID = "#ECEAE2"

PALETTE = ["#7C8594", "#0D7C66", "#2563EB", "#D97706", "#9333EA", "#DC2626"]


def _import_plot_libs():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "Optional plotting dependencies missing. Install with: uv sync --extra analysis"
        ) from exc
    return plt, np


def _apply_style(plt: Any) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": BORDER,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
        }
    )


def _plot_ladder_axis(plt: Any, np: Any, axis_doc: dict[str, Any], *, xlabel: str, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=180)
    curves = axis_doc.get("ladder_curves") or {}
    n_vals = axis_doc.get("n_values_swarm") or []

    for idx, n in enumerate(n_vals):
        color = PALETTE[idx % len(PALETTE)]
        sw = curves.get(f"swarm_n{n}") or []
        if sw:
            xs = np.array([p["x"] for p in sw], dtype=float)
            ys = np.array([p["mean_test_f1"] for p in sw], dtype=float)
            lo = np.array([p["min_test_f1"] for p in sw], dtype=float)
            hi = np.array([p["max_test_f1"] for p in sw], dtype=float)
            ax.plot(xs, ys, color=color, linewidth=2.2, label=f"Swarm N={n}")
            ax.fill_between(xs, lo, hi, color=color, alpha=0.14)

        ind = curves.get(f"indep_wor_k{n}") or curves.get(f"indep_iid_k{n}") or []
        if n > 1 and ind:
            tag = "BoK WOR" if f"indep_wor_k{n}" in curves else "BoK i.i.d."
            ixs = np.array([p["x"] for p in ind], dtype=float)
            iys = np.array([p["mean_test_f1"] for p in ind], dtype=float)
            ax.plot(ixs, iys, color=color, linestyle="--", linewidth=1.6, alpha=0.85, label=f"Indep {tag} k={n}")

    ax.set_xscale("log", base=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Hidden-Test Combined F1 (Incumbent main)")
    ax.set_title(title, fontweight="bold")
    ax.legend(frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=8.5, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def render_scaling_figures(report: dict[str, Any], out_dir: Path) -> list[Path]:
    """Render all 4 publication PNGs into `out_dir` and return generated paths."""
    plt, np = _import_plot_libs()
    _apply_style(plt)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # Figure 1: Equal-Budget Ladder vs Total Agent Tokens
    p1 = out_dir / "fig1_equal_budget_ladder_tokens.png"
    _plot_ladder_axis(
        plt,
        np,
        report["ord_axes"]["agent_total_tokens"],
        xlabel="Cumulative Total Agent Tokens (log2 scale)",
        title=f"{report['sweep_id']}: Hidden-Test F1 vs. Agent Tokens (Swarm vs. Independent Best-of-k)",
        out_path=p1,
    )
    saved.append(p1)

    # Figure 2: Equal-Budget Ladder vs Total USD
    p2 = out_dir / "fig2_equal_budget_ladder_usd.png"
    _plot_ladder_axis(
        plt,
        np,
        report["ord_axes"]["total_usd"],
        xlabel="Cumulative Total USD (Agent + World, log2 scale)",
        title=f"{report['sweep_id']}: Hidden-Test F1 vs. Total USD",
        out_path=p2,
    )
    saved.append(p2)

    # Figure 3: Ord lambda forest plot + Milestone Speedup vs Compute Multiplier
    p3 = out_dir / "fig3_ord_lambda_and_milestones.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=180)
    labels: list[str] = []
    ests: list[float] = []
    err_lo: list[float] = []
    err_hi: list[float] = []
    colors: list[str] = []
    for axis_key, prefix in (("agent_total_tokens", "Tokens"), ("total_usd", "Total $")):
        ax_doc = report["ord_axes"][axis_key]
        for key, lbl, col in (
            ("lambda_swarm", f"{prefix} λ_swarm", PALETTE[1]),
            ("lambda_indep_wor", f"{prefix} λ_indep (WOR)", PALETTE[0]),
            ("delta_lambda_wor", f"{prefix} Δλ (WOR)", PALETTE[2]),
        ):
            ci = ax_doc[key]
            if ci["estimate"] is not None:
                e = float(ci["estimate"])
                lo = float(ci["ci_low"]) if ci["ci_low"] is not None else e
                hi = float(ci["ci_high"]) if ci["ci_high"] is not None else e
                labels.append(lbl)
                ests.append(e)
                err_lo.append(max(0.0, e - lo))
                err_hi.append(max(0.0, hi - e))
                colors.append(col)

    if labels:
        y_pos = np.arange(len(labels))
        ax1.axvline(0.0, color=MUTED, linestyle=":", linewidth=1.0)
        ax1.axvline(1.0, color=MUTED, linestyle="--", linewidth=1.0, alpha=0.6)
        for i in range(len(labels)):
            ax1.errorbar(
                ests[i],
                y_pos[i],
                xerr=[[err_lo[i]], [err_hi[i]]],
                fmt="o",
                color=colors[i],
                capsize=4,
                linewidth=2.0,
                markersize=7,
            )
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(labels)
        ax1.invert_yaxis()
    ax1.set_xlabel("Exponent Value (90% Seed-Cluster Bootstrap CI)")
    ax1.set_title("Toby Ord λ & Coordination Gain Δλ", fontweight="bold")

    ms_rows = [
        m for m in report.get("milestones", []) if m["wall_speedup_vs_n1"] is not None and m["compute_multiplier_vs_n1"] is not None
    ]
    if ms_rows:
        for idx, m in enumerate(ms_rows):
            col = PALETTE[idx % len(PALETTE)]
            ax2.scatter(m["compute_multiplier_vs_n1"], m["wall_speedup_vs_n1"], color=col, s=75, zorder=3)
            ax2.annotate(
                f"N={m['agents']} @{m['milestone_f1']:.2f} ({m['reached_count']}/{m['total_seeds']})",
                (m["compute_multiplier_vs_n1"], m["wall_speedup_vs_n1"]),
                xytext=(6, 4),
                textcoords="offset points",
                fontsize=8,
            )
    ax2.axhline(1.0, color=MUTED, linestyle=":", linewidth=1.0)
    ax2.axvline(1.0, color=MUTED, linestyle=":", linewidth=1.0)
    ax2.set_xlabel("Compute Multiplier vs N=1 (Tokens_N / Tokens_1)")
    ax2.set_ylabel("Wall-Clock Speedup vs N=1")
    ax2.set_title("Milestone Speedup vs. Compute Multiplier", fontweight="bold")
    fig.tight_layout()
    fig.savefig(p3, dpi=180)
    plt.close(fig)
    saved.append(p3)

    # Figure 4: Cross-Agent Lineage & EvoTrace Code-Cycling vs N
    p4 = out_dir / "fig4_diagnostics_vs_n.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=180)
    diags = report.get("diagnostics_by_n") or []
    if diags:
        ns = [d["agents"] for d in diags]
        x_idx = np.arange(len(ns))
        w = 0.25
        ax1.bar(x_idx - w, [d["mean_git_cross_agent_rate"] * 100 for d in diags], w, label="Git Ancestry", color=PALETTE[2])
        ax1.bar(x_idx, [d["mean_artifact_cross_agent_rate"] * 100 for d in diags], w, label="Artifact Reuse", color=PALETTE[3])
        ax1.bar(x_idx + w, [d["mean_combined_cross_agent_rate"] * 100 for d in diags], w, label="Combined", color=PALETTE[1])
        ax1.set_xticks(x_idx)
        ax1.set_xticklabels([f"N={n}" for n in ns])
        ax1.set_ylabel("Promoted Commits (%)")
        ax1.set_title("Cross-Agent Lineage Rate vs. N", fontweight="bold")
        ax1.legend(frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=8.5)

        ax2.plot(x_idx, [d["mean_causal_dag_cycling_rate"] * 100 for d in diags], marker="o", linewidth=2.0, label="Causal-DAG Dev", color=PALETTE[4])
        ax2.plot(x_idx, [d["mean_promoted_main_cycling_rate"] * 100 for d in diags], marker="s", linewidth=2.0, linestyle="--", label="Promoted Main", color=PALETTE[5])
        ax2.set_xticks(x_idx)
        ax2.set_xticklabels([f"N={n}" for n in ns])
        ax2.set_ylabel("Re-Introduced Lines (%)")
        ax2.set_title("EvoTrace Code-Cycling Rate vs. N", fontweight="bold")
        ax2.legend(frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(p4, dpi=180)
    plt.close(fig)
    saved.append(p4)
    return saved
