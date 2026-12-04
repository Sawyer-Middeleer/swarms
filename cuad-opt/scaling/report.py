"""Pure-stdlib end-to-end sweep assembler and Markdown/JSON report renderer."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from scaling.diagnostics import RunDiagnostics, analyze_run_diagnostics
from scaling.manifest import load_manifest, validate_manifest_runs
from scaling.ord_ladder import bootstrap_ord_comparison, compute_milestones
from scaling.schemas import SCHEMA_VERSION
from scaling.timeline import RunTimeline, build_run_timeline


def analyze_sweep(
    manifest_path: Path,
    *,
    milestones: Sequence[float] = (0.55, 0.60, 0.65, 0.70, 0.72),
    n_grid: int = 25,
    n_boot: int = 2000,
    bootstrap_seed: int = 0,
    strict_checksum: bool = True,
) -> dict[str, Any]:
    """Load `scaling_manifest.json`, audit all runs, and compute Ord lambda, ladder & diagnostics."""
    manifest_path = Path(manifest_path).resolve()
    manifest = load_manifest(manifest_path)
    validated = validate_manifest_runs(manifest, manifest_path)

    timelines_by_n: dict[int, list[RunTimeline]] = defaultdict(list)
    diagnostics_by_n: dict[int, list[RunDiagnostics]] = defaultdict(list)
    per_run_rows: list[dict[str, Any]] = []
    preflight_warnings: list[str] = []

    seen_backends = sorted({meta.backend for _, _, meta in validated})
    if len(seen_backends) > 1:
        preflight_warnings.append(
            f"Sweep mixes execution backends ({', '.join(seen_backends)}); "
            "wall-clock speedup comparisons may be confounded by local single-GPU queueing vs Modal parallelism."
        )

    for _, run_dir, meta in validated:
        tl = build_run_timeline(run_dir, strict_checksum=strict_checksum)
        diag = analyze_run_diagnostics(run_dir)
        timelines_by_n[meta.agents].append(tl)
        diagnostics_by_n[meta.agents].append(diag)

        final_ev = tl.events[-1]
        if meta.stop_reason != "budget":
            preflight_warnings.append(
                f"{meta.run_id}: stop_reason={meta.stop_reason!r} (expected 'budget' for matched-compute runs)"
            )
        if meta.world_budget_exhausted:
            preflight_warnings.append(f"{meta.run_id}: World compute budget exhausted (${meta.world_budget_usd:.2f})")
        if tl.integrity.budget_overshoot_ratio > 1.15:
            preflight_warnings.append(
                f"{meta.run_id}: agent budget overshoot {tl.integrity.budget_overshoot_ratio:.2f}x "
                f"(${tl.final_agent_usd:.2f} / ${meta.budget_usd:.2f})"
            )
        if not tl.integrity.checksum_ok:
            preflight_warnings.append(f"{meta.run_id}: Legion token/USD checksum mismatch")
        if tl.integrity.clock_skew_warning:
            preflight_warnings.append(f"{meta.run_id}: clock skew ({tl.integrity.clock_skew_warning})")
        for w in tl.integrity.warnings:
            if "missing from test_trajectory.json" in w or "error_count=" in w:
                preflight_warnings.append(f"{meta.run_id}: {w}")

        per_run_rows.append(
            {
                "run_id": meta.run_id,
                "agents": meta.agents,
                "seed": meta.seed,
                "backend": meta.backend,
                "stop_reason": meta.stop_reason,
                "budget_stop": meta.budget_stop,
                "budget_usd": meta.budget_usd,
                "agent_usd": tl.final_agent_usd,
                "overshoot_ratio": tl.integrity.budget_overshoot_ratio,
                "agent_total_tokens": tl.final_agent_tokens,
                "cache_read_share": tl.integrity.cache_read_share,
                "world_usd": tl.final_world_usd,
                "world_budget_usd": meta.world_budget_usd,
                "world_budget_exhausted": meta.world_budget_exhausted,
                "total_usd": tl.final_total_usd,
                "wall_seconds": tl.final_wall_seconds,
                "final_dev_f1": final_ev.running_best_dev_f1,
                "final_main_test_f1": final_ev.current_main_test_f1,
                "best_seen_test_f1": final_ev.best_seen_test_f1,
                "generalization_gap": round(final_ev.current_main_test_f1 - final_ev.running_best_dev_f1, 6),
                "checksum_ok": tl.integrity.checksum_ok,
                "usd_delta": tl.integrity.usd_delta,
                "clock_skew_warning": tl.integrity.clock_skew_warning,
                "promoted_count": diag.lineage.promoted_count,
                "git_cross_agent_rate": diag.lineage.git_cross_agent_rate,
                "artifact_cross_agent_rate": diag.lineage.artifact_cross_agent_rate,
                "combined_cross_agent_rate": diag.lineage.combined_cross_agent_rate,
                "causal_dag_cycling_rate": diag.causal_dag_cycling.line_reintroduction_rate,
                "promoted_main_cycling_rate": diag.promoted_main_cycling.line_reintroduction_rate,
            }
        )

    ord_tokens = bootstrap_ord_comparison(
        timelines_by_n, x_attr="agent_total_tokens", n_grid=n_grid, n_boot=n_boot, seed=bootstrap_seed
    )
    ord_agent_usd = bootstrap_ord_comparison(
        timelines_by_n, x_attr="agent_usd", n_grid=n_grid, n_boot=n_boot, seed=bootstrap_seed
    )
    ord_total_usd = bootstrap_ord_comparison(
        timelines_by_n, x_attr="total_usd", n_grid=n_grid, n_boot=n_boot, seed=bootstrap_seed
    )
    milestone_rows = compute_milestones(timelines_by_n, milestones, x_attr="agent_total_tokens")

    # Equal-budget ladder summary at the shared terminal compute budget T_common.
    equal_budget_rows: list[dict[str, Any]] = []
    if ord_tokens.grid:
        t_common = ord_tokens.grid[-1]
        for n in sorted(timelines_by_n):
            sw_curve = ord_tokens.ladder_curves.get(f"swarm_n{n}", [])
            sw_last = sw_curve[-1] if sw_curve else {}
            wor_curve = ord_tokens.ladder_curves.get(f"indep_wor_k{n}", [])
            iid_curve = ord_tokens.ladder_curves.get(f"indep_iid_k{n}", [])
            indep_wor_f1 = wor_curve[-1]["mean_test_f1"] if wor_curve else (sw_last.get("mean_test_f1") if n == 1 else None)
            indep_iid_f1 = iid_curve[-1]["mean_test_f1"] if iid_curve else (sw_last.get("mean_test_f1") if n == 1 else None)
            mean_test = sw_last.get("mean_test_f1")
            mean_dev = sw_last.get("mean_dev_f1")
            equal_budget_rows.append(
                {
                    "agents": n,
                    "seeds": len(timelines_by_n[n]),
                    "common_tokens": round(t_common, 1),
                    "swarm_mean_test_f1": round(mean_test, 6) if mean_test is not None else None,
                    "swarm_min_test_f1": round(sw_last["min_test_f1"], 6) if sw_last.get("min_test_f1") is not None else None,
                    "swarm_max_test_f1": round(sw_last["max_test_f1"], 6) if sw_last.get("max_test_f1") is not None else None,
                    "swarm_mean_dev_f1": round(mean_dev, 6) if mean_dev is not None else None,
                    "generalization_gap": (
                        round(mean_test - mean_dev, 6) if mean_test is not None and mean_dev is not None else None
                    ),
                    "indep_wor_test_f1": round(indep_wor_f1, 6) if indep_wor_f1 is not None else None,
                    "indep_iid_test_f1": round(indep_iid_f1, 6) if indep_iid_f1 is not None else None,
                    "swarm_minus_indep_wor": (
                        round(mean_test - indep_wor_f1, 6)
                        if mean_test is not None and indep_wor_f1 is not None
                        else None
                    ),
                }
            )

    diagnostics_by_n_summary: list[dict[str, Any]] = []
    for n in sorted(diagnostics_by_n):
        ds = diagnostics_by_n[n]
        m = len(ds)
        diagnostics_by_n_summary.append(
            {
                "agents": n,
                "seeds": m,
                "mean_promoted_count": round(sum(d.lineage.promoted_count for d in ds) / m, 2),
                "mean_git_cross_agent_rate": round(sum(d.lineage.git_cross_agent_rate for d in ds) / m, 4),
                "mean_artifact_cross_agent_rate": round(sum(d.lineage.artifact_cross_agent_rate for d in ds) / m, 4),
                "mean_combined_cross_agent_rate": round(sum(d.lineage.combined_cross_agent_rate for d in ds) / m, 4),
                "mean_causal_dag_cycling_rate": round(
                    sum(d.causal_dag_cycling.line_reintroduction_rate for d in ds) / m, 4
                ),
                "mean_promoted_main_cycling_rate": round(
                    sum(d.promoted_main_cycling.line_reintroduction_rate for d in ds) / m, 4
                ),
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "sweep_id": manifest.sweep_id,
        "model": manifest.model,
        "mode": manifest.mode,
        "min_delta_f1": manifest.min_delta_f1,
        "target_budget_usd": manifest.target_budget_usd,
        "manifest_path": str(manifest_path),
        "preflight_warnings": preflight_warnings,
        "runs": per_run_rows,
        "ord_axes": {
            "agent_total_tokens": asdict(ord_tokens),
            "agent_usd": asdict(ord_agent_usd),
            "total_usd": asdict(ord_total_usd),
        },
        "equal_budget_ladder": equal_budget_rows,
        "milestones": [asdict(m) for m in milestone_rows],
        "diagnostics_by_n": diagnostics_by_n_summary,
    }


def _fmt(val: float | None, fmt: str = ".4f", missing: str = "n/a") -> str:
    return format(val, fmt) if val is not None else missing


def _fmt_ci(ci: dict[str, Any]) -> str:
    est = ci.get("estimate")
    lo = ci.get("ci_low")
    hi = ci.get("ci_high")
    if est is None:
        return "degenerate"
    if lo is None or hi is None:
        return f"{est:.3f} (no CI)"
    return f"{est:.3f} [{lo:.3f}, {hi:.3f}]"


def render_report_markdown(report: dict[str, Any]) -> str:
    """Render a clean GitHub-flavored Markdown report from `analyze_sweep()` output."""
    lines: list[str] = [
        f"# Swarm Scaling Report: `{report['sweep_id']}`",
        "",
        f"- **Model:** `{report['model']}` | **Mode:** `{report['mode']}` | **min_delta_f1:** `{report['min_delta_f1']}` | **Target Agent Budget:** `${report['target_budget_usd']:.2f}`",
        f"- **Runs analyzed:** {len(report['runs'])}",
        "",
    ]

    warnings = report.get("preflight_warnings") or []
    if warnings:
        lines.append("## Preflight Integrity Warnings")
        lines.append("")
        for w in warnings:
            lines.append(f"- {w}")
        lines.append("")

    lines.extend(
        [
            "## 1. Run Integrity & Stop-Reason Audit",
            "",
            "| Run ID | N | Seed | Backend | Stop | Agent $ | Overshoot | Tokens (M) | Cache % | World $ | Final Dev F1 | Main Test F1 | Checksum |",
            "|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for r in report["runs"]:
        lines.append(
            f"| `{r['run_id']}` | {r['agents']} | {r['seed']} | `{r.get('backend', 'modal')}` | `{r['stop_reason']}` | "
            f"${r['agent_usd']:.2f} | {r['overshoot_ratio']:.2f}x | {r['agent_total_tokens'] / 1e6:.2f} | "
            f"{r['cache_read_share'] * 100:.1f}% | ${r['world_usd']:.2f} | "
            f"{r['final_dev_f1']:.4f} | {r['final_main_test_f1']:.4f} | {'OK' if r['checksum_ok'] else 'FAIL'} |"
        )
    lines.append("")

    lines.extend(
        [
            "## 2. Toby Ord Scaling Exponent (90% Seed-Cluster Bootstrap CIs)",
            "",
            "| Compute Axis | λ_swarm (90% CI) | λ_indep WOR (point) | Δλ WOR (point) | λ_indep i.i.d. (90% CI) | Δλ i.i.d. (90% CI) | R² (Swarm) |",
            "|---|---|---|---|---|---|---:|",
        ]
    )
    for axis_key in ("agent_total_tokens", "agent_usd", "total_usd"):
        ax = report["ord_axes"][axis_key]
        lines.append(
            f"| `{axis_key}` | {_fmt_ci(ax['lambda_swarm'])} | {_fmt_ci(ax['lambda_indep_wor'])} | "
            f"{_fmt_ci(ax['delta_lambda_wor'])} | {_fmt_ci(ax['lambda_indep_iid_sensitivity'])} | "
            f"{_fmt_ci(ax['delta_lambda_iid_sensitivity'])} | "
            f"{_fmt(ax['swarm_fit']['r_squared'], '.3f')} |"
        )
    lines.append("")

    lines.extend(
        [
            "## 3. Equal-Budget Ladder at Shared Token Ceiling",
            "",
            "| N | Seeds | Shared Tokens (M) | Swarm Test F1 (min–max) | Indep BoK WOR | Indep BoK i.i.d. | Swarm − BoK WOR | Gen Gap (Test−Dev) |",
            "|---:|---:|---:|---|---:|---:|---:|---:|",
        ]
    )
    for row in report["equal_budget_ladder"]:
        rng_str = (
            f"{row['swarm_mean_test_f1']:.4f} ({row['swarm_min_test_f1']:.4f}–{row['swarm_max_test_f1']:.4f})"
            if row["swarm_mean_test_f1"] is not None
            else "n/a"
        )
        lines.append(
            f"| {row['agents']} | {row['seeds']} | {row['common_tokens'] / 1e6:.2f} | {rng_str} | "
            f"{_fmt(row['indep_wor_test_f1'])} | {_fmt(row['indep_iid_test_f1'])} | "
            f"{_fmt(row['swarm_minus_indep_wor'], '+.4f')} | {_fmt(row['generalization_gap'], '+.4f')} |"
        )
    lines.append("")

    lines.extend(
        [
            "## 4. Hidden-Test F1 Milestones (Censored Medians)",
            "",
            "| Milestone F1 | N | Reached | Censored Median Wall (s) | Wall Speedup vs N=1 | Censored Median Tokens (M) | Compute Multiplier vs N=1 |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for m in report["milestones"]:
        med_w = f"{m['censored_median_wall_s']:.1f}" if m["censored_median_wall_s"] is not None else "censored"
        med_t = f"{m['censored_median_x'] / 1e6:.2f}" if m["censored_median_x"] is not None else "censored"
        sp = (
            f"{m['wall_speedup_vs_n1']:.2f}x"
            if m["wall_speedup_vs_n1"] is not None
            else ("censored" if m["censored_median_wall_s"] is None else "n/a")
        )
        cm = (
            f"{m['compute_multiplier_vs_n1']:.2f}x"
            if m["compute_multiplier_vs_n1"] is not None
            else ("censored" if m["censored_median_x"] is None else "n/a")
        )
        lines.append(
            f"| {m['milestone_f1']:.2f} | {m['agents']} | {m['reached_count']}/{m['total_seeds']} | "
            f"{med_w} | {sp} | {med_t} | {cm} |"
        )
    lines.append("")

    lines.extend(
        [
            "## 5. Structural Diagnostics (Cross-Agent Lineage & EvoTrace Code Cycling)",
            "",
            "| N | Seeds | Mean Promoted | Git Cross-Agent | Artifact Cross-Agent | Combined Cross-Agent | Causal-DAG Cycling | Promoted Main Cycling |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for d in report["diagnostics_by_n"]:
        lines.append(
            f"| {d['agents']} | {d['seeds']} | {d['mean_promoted_count']:.1f} | "
            f"{d['mean_git_cross_agent_rate'] * 100:.1f}% | {d['mean_artifact_cross_agent_rate'] * 100:.1f}% | "
            f"{d['mean_combined_cross_agent_rate'] * 100:.1f}% | {d['mean_causal_dag_cycling_rate'] * 100:.1f}% | "
            f"{d['mean_promoted_main_cycling_rate'] * 100:.1f}% |"
        )
    lines.append("")
    return "\n".join(lines)
