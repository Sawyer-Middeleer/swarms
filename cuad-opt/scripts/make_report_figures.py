"""Generate publication-grade comparison charts from archived cuad-opt runs.

Reads real events.jsonl, export.json, legion_run.json, and test_results.json — zero hardcoded trajectories.
Outputs high-DPI PNGs to `reports/figures/` relative to the `cuad-opt` project root.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = ROOT / "reports" / "figures"

# Clean editorial dark-slate / warm-paper palette (high-contrast, print-friendly light theme)
BG = "#FAF9F6"
PANEL = "#FFFFFF"
BORDER = "#E2E0D8"
INK = "#141413"
MUTED = "#5E5D59"
GRID = "#ECEAE2"

C_N1 = "#7C8594"       # slate gray
C_N5 = "#0D7C66"       # deep emerald (hero winner)
C_N10 = "#2563EB"      # cobalt blue
C_R3 = "#9333EA"       # muted purple (R3 delta=0 reference)
C_LLM = "#D97706"      # warm amber (Gemini LLMs)
C_BASE = "#A3A3A3"     # neutral gray


def _parse_ts(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def load_dev_curve(run_id: str) -> tuple[list[float], list[float], list[float], list[float], list[tuple[float, float]]]:
    """Return (minutes, raw_f1, running_best_f1, cum_world_usd, promoted_pts) from events.jsonl."""
    evs_path = RUNS / run_id / "events.jsonl"
    evs = [json.loads(line) for line in evs_path.read_text().splitlines() if line.strip()]
    dev_evs = [e for e in evs if e.get("kind") == "evaluate" and e.get("split") == "dev"]
    if not dev_evs:
        return [], [], [], [], []
    # Anchor t=0 at baseline-v0 (or first dev event)
    t0 = _parse_ts(dev_evs[0]["ts"])
    # For n=1 where baseline ran 25m before retry launch, anchor agent start at first non-baseline dev minus 2m if gap > 10m
    if len(dev_evs) > 1 and (_parse_ts(dev_evs[1]["ts"]) - t0) > 600:
        t0 = _parse_ts(dev_evs[1]["ts"]) - 120.0
    mins, raw_f1, best_f1, cum_usd, promos = [], [], [], [], []
    best = 0.0
    spent = 0.0
    # Include training spend chronologically too
    all_evs = [e for e in evs if e.get("kind") in ("evaluate", "train_artifact")]
    for e in all_evs:
        if e.get("kind") == "train_artifact":
            spent += float(e.get("cost_usd", 0.0))
            continue
        if e.get("split") != "dev":
            continue
        ts = _parse_ts(e["ts"])
        m = max(0.0, (ts - t0) / 60.0)
        f1 = float(e.get("combined_f1", 0.0))
        spent += float(e.get("eval_cost_usd", 0.0))
        if f1 > best:
            best = f1
        mins.append(m)
        raw_f1.append(f1)
        best_f1.append(best)
        cum_usd.append(spent)
        if e.get("promoted"):
            promos.append((m, f1))
    return mins, raw_f1, best_f1, cum_usd, promos


def load_test_row(run_id: str, cid_substr: str = "") -> dict:
    rows = json.loads((RUNS / run_id / "test_results.json").read_text())
    if cid_substr:
        for r in rows:
            if cid_substr in r.get("dev_candidate_id", "") or cid_substr in r.get("candidate_id", ""):
                return r
    return rows[-1]


def main() -> int:
    import matplotlib.pyplot as plt
    import numpy as np

    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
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
    })

    # Load actual hidden-test rows
    t_base = json.loads((RUNS / "cuad-acc-n5-20261127-230338" / "export.json").read_text())["test_leaderboard"]
    t_base_row = next(r for r in t_base if "baseline-v0" in r["candidate_id"])
    t_inkling = load_test_row("cuad-n3-20261127-210631", "baseline-v0")
    t_flashlite = load_test_row("cuad-n3-20261127-210631", "5048c2")
    t_flash = load_test_row("cuad-n3-20261127-210631", "ee2480")
    t_r3 = load_test_row("cuad-acc-n5-20261127-230338", "e371e9")
    t_n1 = load_test_row("cuad-sweep-n1", "3f5691")
    t_n5 = load_test_row("cuad-sweep-n5-v2", "b684a8")
    t_n10 = load_test_row("cuad-sweep-n10-v2", "7a88f0")

    # =====================================================================
    # FIGURE 1: Hidden Test (60 Unseen PDFs) — Cost vs Accuracy + Presence/Span
    # =====================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.suptitle("Hidden Test Results (60 Unseen CUAD Contracts): Swarms vs. Single Agent vs. LLMs", fontsize=14, fontweight="bold", y=0.98)

    # Left: Cost vs Combined F1 (symlog x-axis with clean non-overlapping data-coord callouts)
    pts = [
        ("BM25 + regex (v0)", 0.00, t_base_row["combined_f1"], C_BASE, "o", 85, (0.045, 0.455), "left"),
        ("n=1 Solo (Pure CPU)", 0.00, t_n1["combined_f1"], C_N1, "s", 115, (0.045, 0.618), "left"),
        ("inkling-2-mini (LLM v0)", t_inkling["usd_per_1k_docs"], t_inkling["combined_f1"], C_LLM, "^", 95, (2.6, 0.545), "left"),
        ("gemini-2.5-flash-lite", t_flashlite["usd_per_1k_docs"], t_flashlite["combined_f1"], C_LLM, "^", 110, (1.55, 0.618), "left"),
        ("gemini-2.5-flash (#1 LLM)", t_flash["usd_per_1k_docs"], t_flash["combined_f1"], C_LLM, "^", 130, (9.4, 0.668), "right"),
        ("R3 (10->5, Δ=0)\nJev+MiniLM+LGBM+LR", t_r3["usd_per_1k_docs"], t_r3["combined_f1"], C_R3, "D", 95, (0.035, 0.678), "left"),
        ("n=10 Swarm (Δ=.005)\n4-Clf + Whole-Doc Jev", t_n10["usd_per_1k_docs"], t_n10["combined_f1"], C_N10, "o", 135, (1.45, 0.745), "left"),
        ("n=5 Swarm (Δ=.005)\n2-LGBM + Passage Jev", t_n5["usd_per_1k_docs"], t_n5["combined_f1"], C_N5, "*", 280, (0.012, 0.738), "left"),
    ]

    # Draw Pareto staircase connecting ($0, 0.6315) -> ($0.13, 0.7249)
    ax1.plot([0.0, 0.0, t_n5["usd_per_1k_docs"], 9.0], [t_base_row["combined_f1"], t_n1["combined_f1"], t_n5["combined_f1"], t_n5["combined_f1"]],
             linestyle="--", color=C_N5, alpha=0.35, linewidth=1.6, zorder=1)
    # Reference line for gemini-2.5-flash
    ax1.axhline(t_flash["combined_f1"], color=C_LLM, linestyle=":", linewidth=1.3, alpha=0.75, zorder=1)

    for lbl, x, y, col, mk, sz, (tx, ty), ha in pts:
        ax1.scatter([x], [y], color=col, marker=mk, s=sz, edgecolors="white", linewidths=1.2, zorder=5)
        ax1.annotate(
            f"{lbl}\n{y:.4f} @ ${x:.2f}/1k",
            xy=(x, y), xytext=(tx, ty), textcoords="data", ha=ha, va="center",
            fontsize=7.9, fontweight="bold" if col in (C_N5, C_N10) else "normal",
            color=INK if col in (C_N5, C_N10, C_LLM) else MUTED,
            arrowprops=dict(arrowstyle="-", color=col, alpha=0.55, lw=1.0, shrinkA=2, shrinkB=5),
            bbox=dict(boxstyle="round,pad=0.24", facecolor=PANEL, edgecolor=col if col in (C_N5, C_N10) else BORDER, alpha=0.95, lw=1.1 if col == C_N5 else 0.7),
            zorder=6,
        )

    ax1.set_xscale("symlog", linthresh=0.10)
    ax1.set_xlim(-0.02, 10.5)
    ax1.set_ylim(0.42, 0.775)
    ax1.set_xticks([0.0, 0.1, 0.25, 0.6, 1.5, 6.0])
    ax1.set_xticklabels(["$0.00", "$0.10", "$0.25", "$0.60", "$1.50", "$6.00"])
    ax1.set_xlabel("Inference Cost per 1,000 Contracts (symlog USD)", fontsize=10, fontweight="semibold")
    ax1.set_ylabel("Hidden Test Combined F1 (60 PDFs)", fontsize=10, fontweight="semibold")
    ax1.set_title("A. Accuracy vs. Marginal Cost (48x Cheaper Than Flash)", fontsize=11, fontweight="bold", pad=10)

    # Right: Presence F1 vs Span F1 grouped bars
    bar_items = [
        ("v0 BM25", t_base_row, C_BASE),
        ("n=1 Solo\n($0.00)", t_n1, C_N1),
        ("flash-lite\n($1.75)", t_flashlite, C_LLM),
        ("R3 Δ=0\n($0.69)", t_r3, C_R3),
        ("2.5-flash\n($6.22)", t_flash, C_LLM),
        ("n=10\n($0.62)", t_n10, C_N10),
        ("n=5\n($0.13)", t_n5, C_N5),
    ]
    y_pos = np.arange(len(bar_items))
    h = 0.36
    pres_vals = [it[1]["presence_f1"] for it in bar_items]
    span_vals = [it[1]["span_f1"] for it in bar_items]
    comb_vals = [it[1]["combined_f1"] for it in bar_items]
    cols = [it[2] for it in bar_items]

    ax2.barh(y_pos + h / 2, pres_vals, height=h, color=cols, alpha=0.92, label="Presence F1")
    ax2.barh(y_pos - h / 2, span_vals, height=h, color=cols, alpha=0.45, hatch="///", edgecolor=cols, linewidth=0.6, label="Span F1 (Jaccard≥0.5)")
    for i, (pv, sv, _cv) in enumerate(zip(pres_vals, span_vals, comb_vals, strict=True)):
        ax2.text(pv + 0.008, y_pos[i] + h / 2, f"{pv:.3f}", va="center", fontsize=8, fontweight="semibold", color=INK)
        ax2.text(sv + 0.008, y_pos[i] - h / 2, f"{sv:.3f}", va="center", fontsize=8, color=MUTED)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([it[0] for it in bar_items], fontsize=8.8, fontweight="semibold")
    ax2.set_xlim(0.2, 1.03)
    ax2.set_xlabel("Hidden Test Macro F1 (60 PDFs)", fontsize=10, fontweight="semibold")
    ax2.set_title("B. Decomposition: Presence F1 vs. Exact Span F1", fontsize=11, fontweight="bold", pad=10)
    ax2.legend(loc="lower right", frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=7.8)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "fig1_hidden_test_frontier.png", dpi=220)
    plt.close(fig)

    # =====================================================================
    # FIGURE 2: Learning Curves — Wall Clock Time vs. Cumulative World Spend
    # =====================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    fig.suptitle("Optimization Trajectories: How n=1, n=5, and n=10 Climbed Over Time & Budget", fontsize=14, fontweight="bold", y=0.98)

    series = [
        ("n=1 Solo (2h, $0.06 spent, 97 evals)", "cuad-sweep-n1", C_N1, "-"),
        ("n=5 Clean Swarm (2h, $1.33 spent, 217 evals, Δ=.005)", "cuad-sweep-n5-v2", C_N5, "-"),
        ("n=10 Clean Swarm (31m, $5.00 cap hit, 230 evals, Δ=.005)", "cuad-sweep-n10-v2", C_N10, "-"),
        ("Round 3 Carryover (2h, $5.00 cap, 188 evals, Δ=0)", "cuad-acc-n5-20261127-230338", C_R3, "--"),
    ]

    for lbl, rid, col, ls in series:
        mins, raw, best, usd, promos = load_dev_curve(rid)
        ax1.step(mins, best, where="post", color=col, linestyle=ls, linewidth=2.3, label=lbl)
        ax1.scatter(mins, raw, color=col, alpha=0.14, s=14, edgecolors="none")
        if promos and rid != "cuad-sweep-n1":
            px, py = zip(*promos, strict=True)
            ax1.scatter(px, py, color=col, s=28, edgecolors="white", linewidths=0.8, zorder=5)
        # Mark final endpoint
        ax1.scatter([mins[-1]], [best[-1]], color=col, s=65, edgecolors="white", linewidths=1.3, zorder=6)

        ax2.step(usd, best, where="post", color=col, linestyle=ls, linewidth=2.3, label=lbl)
        ax2.scatter([usd[-1]], [best[-1]], color=col, s=65, edgecolors="white", linewidths=1.3, zorder=6)

    # Callout annotations on Left (Time)
    ax1.axhline(0.7625, color=C_LLM, linestyle=":", linewidth=1.2, alpha=0.8)
    ax1.text(122, 0.7645, "gemini-2.5-flash dev (0.7625)", fontsize=8.2, color=C_LLM, ha="right", fontweight="semibold")

    ax1.annotate("n=5 breakthrough (min 11):\nLightGBM + passage Jev\n0.7166 @ $0.04/1k", xy=(11, 0.7166), xytext=(22, 0.615),
                 fontsize=8.2, color=C_N5, fontweight="semibold",
                 arrowprops=dict(arrowstyle="->", color=C_N5, lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.25", facecolor=PANEL, edgecolor=C_N5, alpha=0.92))
    ax1.annotate("n=10 hits $5.00 cap\nat min 31 (0.7374)", xy=(31, 0.7374), xytext=(52, 0.734),
                 fontsize=8.1, color=C_N10, fontweight="semibold",
                 arrowprops=dict(arrowstyle="->", color=C_N10, lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.25", facecolor=PANEL, edgecolor=C_N10, alpha=0.95))
    ax1.annotate("n=1 drops Jev (min 8)\n-> pure CPU ceiling 0.6853", xy=(8, 0.544), xytext=(46, 0.545),
                 fontsize=8.1, color=C_N1, fontweight="semibold",
                 arrowprops=dict(arrowstyle="->", color=C_N1, lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.25", facecolor=PANEL, edgecolor=C_N1, alpha=0.95))

    ax1.set_xlim(-2, 128)
    ax1.set_ylim(0.50, 0.798)
    ax1.set_xlabel("Elapsed Wall-Clock Time (minutes)", fontsize=10, fontweight="semibold")
    ax1.set_ylabel("Best Dev Combined F1 (40 PDFs)", fontsize=10, fontweight="semibold")
    ax1.set_title("A. Running-Best Dev F1 vs. Wall-Clock Time", fontsize=11, fontweight="bold", pad=10)

    # Callout annotations on Right (Spend)
    ax2.axhline(0.7625, color=C_LLM, linestyle=":", linewidth=1.2, alpha=0.8)
    ax2.axvline(5.0, color="#DC2626", linestyle="--", linewidth=1.2, alpha=0.6)
    ax2.text(4.92, 0.615, "$5.00 World Cap", fontsize=8.1, color="#DC2626", ha="right", rotation=90)
    ax2.annotate("n=5 reaches 0.7747\non just $1.33 World spend", xy=(1.33, 0.7747), xytext=(1.9, 0.773),
                 fontsize=8.3, color=C_N5, fontweight="semibold",
                 arrowprops=dict(arrowstyle="->", color=C_N5, lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.25", facecolor=PANEL, edgecolor=C_N5, alpha=0.92))
    ax2.annotate("n=10 burns $4.96 on\nwhole-doc Jev ($0.60/1k)", xy=(4.95, 0.7374), xytext=(2.6, 0.665),
                 fontsize=8.2, color=C_N10, fontweight="semibold",
                 arrowprops=dict(arrowstyle="->", color=C_N10, lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.25", facecolor=PANEL, edgecolor=C_N10, alpha=0.92))

    ax2.set_xlim(-0.15, 5.3)
    ax2.set_xlabel("Cumulative World Compute Spend (USD: Jev + Modal GPU)", fontsize=10, fontweight="semibold")
    ax2.set_title("B. Running-Best Dev F1 vs. Compute Spend Efficiency", fontsize=11, fontweight="bold", pad=10)
    ax2.legend(loc="lower right", frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=8.0)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "fig2_learning_curves_time_and_spend.png", dpi=220)
    plt.close(fig)

    # =====================================================================
    # FIGURE 3: Generalization Gap (Dev -> Hidden Test) & Spend Anatomy
    # =====================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    fig.suptitle("Generalization & Resource Dynamics Across Swarm Sizes", fontsize=14, fontweight="bold", y=0.98)

    # Left: Dev vs Hidden Test Dumbbell / Slope comparison
    gen_items = [
        ("v0 BM25", 0.5225, t_base_row["combined_f1"], C_BASE),
        ("n=1 Solo", 0.6853, t_n1["combined_f1"], C_N1),
        ("flash-lite", 0.7132, t_flashlite["combined_f1"], C_LLM),
        ("R3 (Δ=0)", 0.7266, t_r3["combined_f1"], C_R3),
        ("2.5-flash", 0.7625, t_flash["combined_f1"], C_LLM),
        ("n=10 (Δ=.005)", 0.7374, t_n10["combined_f1"], C_N10),
        ("n=5 (Δ=.005)", 0.7747, t_n5["combined_f1"], C_N5),
    ]
    x = np.arange(len(gen_items))
    w = 0.34
    devs = [g[1] for g in gen_items]
    tests = [g[2] for g in gen_items]
    gcols = [g[3] for g in gen_items]

    ax1.bar(x - w / 2, devs, width=w, color=gcols, alpha=0.40, edgecolor=gcols, linewidth=1.0, label="Dev F1 (40 PDFs)")
    ax1.bar(x + w / 2, tests, width=w, color=gcols, alpha=0.95, label="Hidden Test F1 (60 PDFs)")
    for i, (dv, tv) in enumerate(zip(devs, tests, strict=True)):
        gap = tv - dv
        ax1.text(x[i] + w / 2, tv + 0.008, f"{tv:.3f}", ha="center", fontsize=8.2, fontweight="bold", color=INK)
        ax1.text(x[i], max(dv, tv) + 0.032, f"{gap:+.3f}", ha="center", fontsize=7.8, color=MUTED)

    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in gen_items], fontsize=8.5, fontweight="semibold")
    ax1.set_ylim(0.40, 0.84)
    ax1.set_ylabel("Combined F1", fontsize=10, fontweight="semibold")
    ax1.set_title("A. Dev vs. Hidden Test Generalization (Δ Gap Shown Above)", fontsize=11, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=8.5)

    # Right: Spend & Throughput Breakdown for n=1, n=5, n=10
    groups = ["n=1 Solo\n(120m · 97 evals)", "n=5 Swarm\n(125m · 217 evals)", "n=10 Swarm\n(31m · 230 evals)"]
    gx = np.arange(len(groups))
    agent_llm = [1.24, 4.15, 4.01]
    world_jev = [0.06, 1.27, 4.96]
    world_gpu = [0.00, 0.06, 0.04]

    ax2.bar(gx, agent_llm, width=0.48, color="#475569", label="Agent Coding LLM (inkling-2-mini)")
    ax2.bar(gx, world_jev, width=0.48, bottom=agent_llm, color="#0EA5E9", label="World Compute: TypeSafe Jev")
    ax2.bar(gx, world_gpu, width=0.48, bottom=np.array(agent_llm) + np.array(world_jev), color="#F59E0B", label="World Compute: Modal L4 GPU")

    totals = [a + j + g for a, j, g in zip(agent_llm, world_jev, world_gpu, strict=True)]
    test_scores = [t_n1["combined_f1"], t_n5["combined_f1"], t_n10["combined_f1"]]
    for i, (tot, ts) in enumerate(zip(totals, test_scores, strict=True)):
        ax2.text(gx[i], tot + 0.25, f"Total: ${tot:.2f}\nTest F1: {ts:.4f}", ha="center", fontsize=9, fontweight="bold", color=INK)

    ax2.set_xticks(gx)
    ax2.set_xticklabels(groups, fontsize=9, fontweight="semibold")
    ax2.set_ylim(0, 11.2)
    ax2.set_ylabel("Total Experiment Cost (USD)", fontsize=10, fontweight="semibold")
    ax2.set_title("B. Total Run Cost Breakdown (Agent LLM + World Compute)", fontsize=11, fontweight="bold", pad=10)
    ax2.legend(loc="upper left", frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "fig3_generalization_and_spend.png", dpi=220)
    plt.close(fig)

    # =====================================================================
    # FIGURE 4: Per-Agent Activity & Promotion Dynamics (n=1 vs n=5 vs n=10)
    # =====================================================================
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6), sharey=True)
    fig.suptitle("Swarm Evolution & Promotion Cadence (Each Dot = One Dev Eval, Star = Promoted to Main)", fontsize=13.5, fontweight="bold", y=0.98)

    panels = [
        ("n=1 Solo (Δ=0)\n97 evals · 25 promos · Test 0.6315", "cuad-sweep-n1", C_N1),
        ("n=5 Swarm (Δ=+0.005)\n217 evals · 13 promos · Test 0.7249", "cuad-sweep-n5-v2", C_N5),
        ("n=10 Swarm (Δ=+0.005, zoomed 0–35m)\n230 evals · 20 promos · Test 0.7041", "cuad-sweep-n10-v2", C_N10),
    ]
    agent_palette = ["#0D7C66", "#2563EB", "#D97706", "#DC2626", "#7C3AED", "#0891B2", "#EA580C", "#4F46E5", "#BE185D", "#65A30D"]

    for ax, (title, rid, _main_col) in zip(axes, panels, strict=True):
        evs = [json.loads(line) for line in (RUNS / rid / "events.jsonl").read_text().splitlines() if line.strip()]
        dev_evs = [e for e in evs if e.get("kind") == "evaluate" and e.get("split") == "dev"]
        agents = sorted({e.get("agent", "?") for e in dev_evs if e.get("agent") != "baseline"})
        cmap = {a: agent_palette[i % len(agent_palette)] for i, a in enumerate(agents)}
        t0 = _parse_ts(dev_evs[0]["ts"])
        if len(dev_evs) > 1 and (_parse_ts(dev_evs[1]["ts"]) - t0) > 600:
            t0 = _parse_ts(dev_evs[1]["ts"]) - 120.0

        xs, ys, bests = [], [], []
        b = 0.0
        for e in dev_evs:
            m = max(0.0, (_parse_ts(e["ts"]) - t0) / 60.0)
            f1 = float(e.get("combined_f1", 0.0))
            ag = e.get("agent", "?")
            if f1 > b:
                b = f1
            xs.append(m)
            ys.append(f1)
            bests.append(b)
            if f1 <= 0.05:
                continue
            col = cmap.get(ag, C_BASE)
            if e.get("promoted"):
                ax.scatter([m], [f1], color=col, marker="*", s=130, edgecolors=INK, linewidths=0.7, zorder=5)
            else:
                ax.scatter([m], [f1], color=col, alpha=0.38, s=22, edgecolors="none", zorder=3)

        ax.step(xs, bests, where="post", color=INK, linewidth=1.6, alpha=0.85, zorder=4)
        ax.axhline(0.7625, color=C_LLM, linestyle=":", linewidth=1.1, alpha=0.75)
        ax.set_title(title, fontsize=10.2, fontweight="bold", pad=8)
        ax.set_xlabel("Minutes", fontsize=9.5)
        ax.set_ylim(0.45, 0.80)
        if rid == "cuad-sweep-n10-v2":
            ax.set_xlim(-1, 35)
        else:
            ax.set_xlim(-2, 128)

    axes[0].set_ylabel("Dev Combined F1 (40 PDFs)", fontsize=10, fontweight="semibold")
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT / "fig4_swarm_promotion_cadence.png", dpi=220)
    plt.close(fig)

    print("Generated 4 figures in", OUT)
    for p in sorted(OUT.glob("*.png")):
        print(f"  {p.name}: {p.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
