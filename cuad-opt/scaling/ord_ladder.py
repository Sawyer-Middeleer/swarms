"""Pure-stdlib Toby Ord lambda, Equal-Budget Ladder, and censored milestone statistics engine.

Zero imports of `numpy` or `matplotlib`:
  - Right-continuous incumbent step curves (`current_main_test_f1`, never `cummax(test_f1)`).
  - Anti-leakage Independent Best-of-k synthesized from `N=1` seeds at `T/k` per seed,
    selecting winners by `running_best_dev_f1` (strict without-replacement for `k <= S`,
    plus closed-form exact i.i.d. empirical-CDF sensitivity when `k > S`).
  - 3x3 normal-equations OLS for `F1(N, T) = a + b * log2(T) - c * log2(N)` -> `lambda = 1 - c / b`.
  - Paired stratified seed-cluster bootstrap 90% CIs (`[p5, p95]`) sharing `N=1` draws across
    `swarm` and `indep` for exact `delta_lambda` variance cancellation.
  - Censored median wall-clock speedup and compute multiplier to fixed hidden-test F1 milestones.
"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from scaling.timeline import AlignedEvent, RunTimeline, cumulative_agent_spend_at, parse_iso_epoch

_FINAL_ATTR_FOR_X = {
    "agent_total_tokens": "final_agent_tokens",
    "agent_usd": "final_agent_usd",
    "total_usd": "final_total_usd",
    "wall_seconds": "final_wall_seconds",
}


@dataclass(frozen=True)
class OrdFit:
    """3-parameter OLS fit for `F1(N, T) = a + b * log2(T) - c * log2(N)`."""

    a: float | None
    b: float | None
    c: float | None
    lambda_hat: float | None
    r_squared: float | None
    rmse: float | None
    n_points: int
    degenerate: bool
    reason: str | None = None


@dataclass(frozen=True)
class BootstrapCI:
    """Point estimate and 90% percentile CI (`[p5, p95]`)."""

    estimate: float | None
    ci_low: float | None
    ci_high: float | None
    valid_draws: int
    total_draws: int


@dataclass(frozen=True)
class OrdAxisAnalysis:
    """Full Ord lambda comparison on one compute axis (`agent_total_tokens`, `agent_usd`, or `total_usd`)."""

    x_axis: str
    grid: tuple[float, ...]
    n_values_swarm: tuple[int, ...]
    n_values_indep_wor: tuple[int, ...]
    n_values_indep_iid: tuple[int, ...]
    n1_seed_count: int
    swarm_fit: OrdFit
    indep_wor_fit: OrdFit
    indep_iid_fit: OrdFit
    lambda_swarm: BootstrapCI
    lambda_indep_wor: BootstrapCI
    delta_lambda_wor: BootstrapCI
    lambda_indep_iid_sensitivity: BootstrapCI
    delta_lambda_iid_sensitivity: BootstrapCI
    degenerate_draws_swarm: int
    degenerate_draws_indep_wor: int
    degenerate_draws_indep_iid: int
    ladder_curves: dict[str, list[dict[str, float | None]]]


@dataclass(frozen=True)
class MilestoneArmStats:
    """Censored milestone metrics for one swarm size `N` at one hidden-test F1 threshold."""

    milestone_f1: float
    agents: int
    reached_count: int
    total_seeds: int
    reached_fraction: float
    censored_median_wall_s: float | None
    censored_median_x: float | None
    wall_speedup_vs_n1: float | None
    compute_multiplier_vs_n1: float | None


def eval_step_at(
    events: Sequence[AlignedEvent],
    *,
    x_attr: str,
    y_attr: str,
    x_query: float,
) -> float:
    """Right-continuous step function returning `y_attr` of latest event with `x_attr <= x_query`."""
    if not events:
        return 0.0
    val = float(getattr(events[0], y_attr))
    for ev in events:
        if float(getattr(ev, x_attr)) <= x_query + 1e-12:
            val = float(getattr(ev, y_attr))
        else:
            break
    return val


def build_shared_log2_grid(
    timelines: Sequence[RunTimeline],
    *,
    x_attr: str = "agent_total_tokens",
    n_grid: int = 25,
) -> list[float]:
    """Build a balanced log2-spaced grid over the shared overlap domain `[x_lo, x_common]` (no extrapolation)."""
    if not timelines or n_grid < 2:
        return []

    floor_val = 1.0 if "tokens" in x_attr else 1e-3
    final_attr = _FINAL_ATTR_FOR_X.get(x_attr)

    finals: list[float] = []
    first_pos: list[float] = []
    for tl in timelines:
        end_x = float(getattr(tl, final_attr)) if final_attr else (
            float(getattr(tl.events[-1], x_attr)) if tl.events else 0.0
        )
        finals.append(end_x)
        for ev in tl.events:
            if not ev.is_baseline:
                xv = float(getattr(ev, x_attr))
                if xv > floor_val:
                    first_pos.append(xv)
                    break

    x_hi = min(finals) if finals else 0.0
    if x_hi <= floor_val:
        return []

    if first_pos:
        ordered_first = sorted(first_pos)
        mid = len(ordered_first) // 2
        median_first = (
            ordered_first[mid]
            if len(ordered_first) % 2 == 1
            else 0.5 * (ordered_first[mid - 1] + ordered_first[mid])
        )
        raw_lo = max(median_first, x_hi / 32.0)
    else:
        raw_lo = x_hi / 32.0
    x_lo = max(floor_val, min(raw_lo, x_hi * 0.5))
    if x_lo >= x_hi:
        x_lo = max(floor_val, x_hi * 0.25)
    if x_lo >= x_hi:
        return [x_hi]

    lo2 = math.log2(x_lo)
    hi2 = math.log2(x_hi)
    step = (hi2 - lo2) / (n_grid - 1)
    return [2.0 ** (lo2 + i * step) for i in range(n_grid)]


def _eval_wall_seconds_at(tl: RunTimeline, *, x_attr: str, x_query: float) -> float:
    """Interpolate wall-clock seconds at `x_query` via `tl.turn_segments` (falling back to `tl.events`)."""
    if x_attr == "wall_seconds":
        return max(0.0, min(x_query, tl.final_wall_seconds))
    if not tl.turn_segments or x_attr not in ("agent_total_tokens", "agent_usd", "total_usd"):
        return eval_step_at(tl.events, x_attr=x_attr, y_attr="wall_seconds", x_query=x_query)
    if x_query <= 0.0:
        return 0.0

    t0_epoch = parse_iso_epoch(tl.t0_ts)
    t_lo = min(t0_epoch, min(s.start_ts for s in tl.turn_segments))
    t_hi = max(t0_epoch + tl.final_wall_seconds, max(s.end_ts for s in tl.turn_segments))

    def _x_at(t_epoch: float) -> float:
        counts, ag_usd = cumulative_agent_spend_at(tl.turn_segments, t_epoch, prorate_subturn=True)
        if x_attr == "agent_total_tokens":
            return float(counts.total_tokens)
        if x_attr == "agent_usd":
            return float(ag_usd)
        return float(ag_usd) + eval_step_at(tl.events, x_attr="ts_epoch", y_attr="world_usd", x_query=t_epoch)

    if x_query >= _x_at(t_hi) - 1e-12:
        return tl.final_wall_seconds
    lo, hi = t_lo, t_hi
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if _x_at(mid) >= x_query - 1e-12:
            hi = mid
        else:
            lo = mid
    return round(max(0.0, hi - t0_epoch), 3)


def _select_dev_winner_test_f1(
    seed_pairs: Sequence[tuple[float, float, float]],
) -> tuple[float, float, float]:
    """Given `(dev_f1, test_f1, wall_s)` per seed in a subset, return `(dev_selected_test_f1, oracle_test_f1, max_wall_s)`."""
    max_dev = max(p[0] for p in seed_pairs)
    tied = [p[1] for p in seed_pairs if abs(p[0] - max_dev) <= 1e-12]
    dev_selected_test = sum(tied) / len(tied)
    oracle_test = max(p[1] for p in seed_pairs)
    max_wall = max(p[2] for p in seed_pairs)
    return dev_selected_test, oracle_test, max_wall


def synthesize_indep_bok_without_replacement(
    n1_timelines: Sequence[RunTimeline],
    k: int,
    grid: Sequence[float],
    *,
    x_attr: str = "agent_total_tokens",
    max_combos: int = 2000,
    rng: random.Random | None = None,
) -> list[dict[str, float]]:
    """Exact without-replacement dev-selected Independent Best-of-k from `N=1` seeds at `T/k` per seed."""
    s = len(n1_timelines)
    if k < 1 or k > s:
        raise ValueError(f"Without-replacement Best-of-{k} requires at least {k} N=1 seeds (have {s})")

    total_combos = math.comb(s, k)
    if total_combos <= max_combos:
        subsets = list(itertools.combinations(range(s), k))
    else:
        r = rng or random.Random(0)
        seen: set[tuple[int, ...]] = set()
        subsets = []
        while len(subsets) < max_combos:
            comb = tuple(sorted(r.sample(range(s), k)))
            if comb not in seen:
                seen.add(comb)
                subsets.append(comb)

    # Pre-evaluate every seed at `T / k` across the grid.
    per_t_seed: list[list[tuple[float, float, float]]] = []
    for t_val in grid:
        per_seed_budget = t_val / k
        vals = [
            (
                eval_step_at(tl.events, x_attr=x_attr, y_attr="running_best_dev_f1", x_query=per_seed_budget),
                eval_step_at(tl.events, x_attr=x_attr, y_attr="current_main_test_f1", x_query=per_seed_budget),
                _eval_wall_seconds_at(tl, x_attr=x_attr, x_query=per_seed_budget),
            )
            for tl in n1_timelines
        ]
        per_t_seed.append(vals)

    out: list[dict[str, float]] = []
    for t_val, vals in zip(grid, per_t_seed, strict=True):
        dev_sel_sum = 0.0
        oracle_sum = 0.0
        wall_sum = 0.0
        for idxs in subsets:
            ds, orc, wl = _select_dev_winner_test_f1([vals[i] for i in idxs])
            dev_sel_sum += ds
            oracle_sum += orc
            wall_sum += wl
        m = len(subsets)
        out.append(
            {
                "x": t_val,
                "test_f1": dev_sel_sum / m,
                "oracle_test_f1": oracle_sum / m,
                "wall_seconds": wall_sum / m,
            }
        )
    return out


def synthesize_indep_bok_iid_exact(
    n1_timelines: Sequence[RunTimeline],
    k: int,
    grid: Sequence[float],
    *,
    x_attr: str = "agent_total_tokens",
) -> list[dict[str, float]]:
    """Closed-form exact i.i.d. empirical-CDF expectation of dev-selected Independent Best-of-k.

    Formula over `S` `N=1` seeds grouped & sorted by `dev_f1` at `T/k` (averaging `test_f1`
    within any dev-score tie group):
        E[BoK_dev(k, T)] = sum_{m=1..S} [ (m/S)^k - ((m-1)/S)^k ] * y_{(m)}(T/k)
    Works cleanly for any `k >= 1`, including `k > S` (flagged as extrapolated with replacement).
    """
    s = len(n1_timelines)
    if s < 1 or k < 1:
        return []

    out: list[dict[str, float]] = []
    for t_val in grid:
        per_seed_budget = t_val / k
        pairs = [
            (
                eval_step_at(tl.events, x_attr=x_attr, y_attr="running_best_dev_f1", x_query=per_seed_budget),
                eval_step_at(tl.events, x_attr=x_attr, y_attr="current_main_test_f1", x_query=per_seed_budget),
                _eval_wall_seconds_at(tl, x_attr=x_attr, x_query=per_seed_budget),
            )
            for tl in n1_timelines
        ]

        # Sort by dev_f1 ascending and average test_f1 within exact dev-score tie groups.
        pairs.sort(key=lambda p: p[0])
        y_tied: list[float] = []
        i = 0
        while i < s:
            j = i + 1
            while j < s and abs(pairs[j][0] - pairs[i][0]) <= 1e-12:
                j += 1
            mean_y = sum(pairs[idx][1] for idx in range(i, j)) / (j - i)
            y_tied.extend([mean_y] * (j - i))
            i = j

        # Exact i.i.d. order-statistic weights for dev-selected winner, oracle test max, and max wall time.
        exp_dev_sel = 0.0
        test_sorted = sorted(p[1] for p in pairs)
        wall_sorted = sorted(p[2] for p in pairs)
        exp_oracle = 0.0
        exp_wall = 0.0
        for m in range(1, s + 1):
            w = (m / s) ** k - ((m - 1) / s) ** k
            exp_dev_sel += w * y_tied[m - 1]
            exp_oracle += w * test_sorted[m - 1]
            exp_wall += w * wall_sorted[m - 1]

        out.append(
            {
                "x": t_val,
                "test_f1": exp_dev_sel,
                "oracle_test_f1": exp_oracle,
                "wall_seconds": exp_wall,
            }
        )
    return out


def _solve_3x3(a_mat: list[list[float]], b_vec: list[float]) -> list[float] | None:
    """Solve 3x3 linear system `A x = b` via Gaussian elimination with partial pivoting."""
    m = [row[:] + [rhs] for row, rhs in zip(a_mat, b_vec, strict=True)]
    for col in range(3):
        pivot_row = max(range(col, 3), key=lambda r: abs(m[r][col]))
        if abs(m[pivot_row][col]) < 1e-12:
            return None
        m[col], m[pivot_row] = m[pivot_row], m[col]
        piv = m[col][col]
        for j in range(col, 4):
            m[col][j] /= piv
        for r in range(3):
            if r != col:
                factor = m[r][col]
                for j in range(col, 4):
                    m[r][j] -= factor * m[col][j]
    return [m[0][3], m[1][3], m[2][3]]


def fit_ord_ols(
    samples: Sequence[tuple[int, float, float]],
    *,
    min_slope_b: float = 1e-4,
) -> OrdFit:
    """Fit `F1(N, T) = a + b * log2(T) - c * log2(N)` -> `lambda = 1 - c / b` (pure stdlib OLS)."""
    valid = [(n, t, y) for n, t, y in samples if n >= 1 and t > 0.0 and math.isfinite(y)]
    if len(valid) < 3:
        return OrdFit(None, None, None, None, None, None, len(valid), True, "fewer than 3 valid points")

    distinct_n = {n for n, _, _ in valid}
    distinct_t = {round(math.log2(t), 9) for _, t, _ in valid}
    if len(distinct_n) < 2:
        return OrdFit(None, None, None, None, None, None, len(valid), True, "fewer than 2 distinct N values")
    if len(distinct_t) < 2:
        return OrdFit(None, None, None, None, None, None, len(valid), True, "fewer than 2 distinct compute values")

    # Design matrix rows: [1.0, log2(T), -log2(N)] so beta = [a, b, c] directly!
    xtx = [[0.0, 0.0, 0.0] for _ in range(3)]
    xty = [0.0, 0.0, 0.0]
    ys: list[float] = []
    design: list[tuple[float, float, float]] = []

    for n, t, y in valid:
        x1 = math.log2(t)
        x2 = -math.log2(n)
        row = (1.0, x1, x2)
        design.append(row)
        ys.append(y)
        for i in range(3):
            xty[i] += row[i] * y
            for j in range(3):
                xtx[i][j] += row[i] * row[j]

    beta = _solve_3x3(xtx, xty)
    if beta is None:
        return OrdFit(None, None, None, None, None, None, len(valid), True, "singular design matrix")

    a, b, c = beta
    mean_y = sum(ys) / len(ys)
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    ss_res = sum((y - (a + b * r[1] + c * r[2])) ** 2 for r, y in zip(design, ys, strict=True))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-15 else 1.0
    rmse = math.sqrt(ss_res / len(ys))

    if b <= min_slope_b:
        return OrdFit(
            a=a,
            b=b,
            c=c,
            lambda_hat=None,
            r_squared=r2,
            rmse=rmse,
            n_points=len(valid),
            degenerate=True,
            reason=f"compute slope b={b:.6g} <= {min_slope_b:g}",
        )

    lam = 1.0 - (c / b)
    return OrdFit(
        a=a,
        b=b,
        c=c,
        lambda_hat=lam,
        r_squared=r2,
        rmse=rmse,
        n_points=len(valid),
        degenerate=False,
        reason=None,
    )


def _percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = q * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _make_ci(estimate: float | None, draws: Sequence[float], total_draws: int) -> BootstrapCI:
    return BootstrapCI(
        estimate=round(estimate, 6) if estimate is not None else None,
        ci_low=round(lo, 6) if (lo := _percentile(draws, 0.05)) is not None else None,
        ci_high=round(hi, 6) if (hi := _percentile(draws, 0.95)) is not None else None,
        valid_draws=len(draws),
        total_draws=total_draws,
    )


def _fit_arms_on_sample(
    sample_by_n: Mapping[int, Sequence[RunTimeline]],
    grid: Sequence[float],
    *,
    x_attr: str,
    rng: random.Random,
    include_wor: bool = True,
) -> tuple[OrdFit, OrdFit | None, OrdFit]:
    n_sorted = sorted(sample_by_n)
    swarm_samples: list[tuple[int, float, float]] = []
    for n in n_sorted:
        tls = sample_by_n[n]
        for t_val in grid:
            mean_f1 = sum(
                eval_step_at(tl.events, x_attr=x_attr, y_attr="current_main_test_f1", x_query=t_val)
                for tl in tls
            ) / len(tls)
            swarm_samples.append((n, t_val, mean_f1))
    swarm_fit = fit_ord_ols(swarm_samples)

    n1_tls = list(sample_by_n.get(1, ()))
    if not n1_tls:
        empty = OrdFit(None, None, None, None, None, None, 0, True, "no N=1 seeds available")
        return swarm_fit, (empty if include_wor else None), empty

    s = len(n1_tls)
    wor_samples: list[tuple[int, float, float]] = []
    iid_samples: list[tuple[int, float, float]] = []

    for n in n_sorted:
        if n == 1:
            for t_val in grid:
                mean_f1 = sum(
                    eval_step_at(tl.events, x_attr=x_attr, y_attr="current_main_test_f1", x_query=t_val)
                    for tl in n1_tls
                ) / s
                if include_wor:
                    wor_samples.append((1, t_val, mean_f1))
                iid_samples.append((1, t_val, mean_f1))
        else:
            if include_wor and n <= s:
                wor_curve = synthesize_indep_bok_without_replacement(
                    n1_tls, n, grid, x_attr=x_attr, rng=rng
                )
                for pt in wor_curve:
                    wor_samples.append((n, pt["x"], pt["test_f1"]))
            iid_curve = synthesize_indep_bok_iid_exact(n1_tls, n, grid, x_attr=x_attr)
            for pt in iid_curve:
                iid_samples.append((n, pt["x"], pt["test_f1"]))

    wor_fit = fit_ord_ols(wor_samples) if include_wor else None
    return swarm_fit, wor_fit, fit_ord_ols(iid_samples)


def bootstrap_ord_comparison(
    timelines_by_n: Mapping[int, Sequence[RunTimeline]],
    *,
    x_attr: str = "agent_total_tokens",
    n_grid: int = 25,
    n_boot: int = 2000,
    seed: int = 0,
) -> OrdAxisAnalysis:
    """Compute Ord lambda for Swarm vs dev-selected Independent Best-of-k with paired seed-cluster 90% CIs."""
    all_tls = [tl for n in sorted(timelines_by_n) for tl in timelines_by_n[n]]
    grid = build_shared_log2_grid(all_tls, x_attr=x_attr, n_grid=n_grid)
    n_sorted = tuple(sorted(timelines_by_n))
    n1_tls = list(timelines_by_n.get(1, ()))
    s = len(n1_tls)
    n_indep_wor = tuple(n for n in n_sorted if n == 1 or n <= s) if s >= 1 else ()
    n_indep_iid = n_sorted if s >= 1 else ()

    rng = random.Random(seed)
    swarm_fit, wor_fit, iid_fit = _fit_arms_on_sample(
        timelines_by_n, grid, x_attr=x_attr, rng=rng, include_wor=True
    )
    assert wor_fit is not None

    # Build ladder curves for plotting & tables.
    ladder_curves: dict[str, list[dict[str, float | None]]] = {}
    for n in n_sorted:
        tls = timelines_by_n[n]
        pts: list[dict[str, float | None]] = []
        for t_val in grid:
            vals = [eval_step_at(tl.events, x_attr=x_attr, y_attr="current_main_test_f1", x_query=t_val) for tl in tls]
            devs = [eval_step_at(tl.events, x_attr=x_attr, y_attr="running_best_dev_f1", x_query=t_val) for tl in tls]
            pts.append(
                {
                    "x": t_val,
                    "mean_test_f1": sum(vals) / len(vals),
                    "min_test_f1": min(vals),
                    "max_test_f1": max(vals),
                    "mean_dev_f1": sum(devs) / len(devs),
                }
            )
        ladder_curves[f"swarm_n{n}"] = pts

    if s >= 1 and grid:
        for n in n_sorted:
            if n == 1:
                continue
            if n <= s:
                wor_pts = synthesize_indep_bok_without_replacement(n1_tls, n, grid, x_attr=x_attr, rng=rng)
                ladder_curves[f"indep_wor_k{n}"] = [
                    {
                        "x": p["x"],
                        "mean_test_f1": p["test_f1"],
                        "oracle_test_f1": p["oracle_test_f1"],
                        "wall_seconds": p["wall_seconds"],
                    }
                    for p in wor_pts
                ]
            iid_pts = synthesize_indep_bok_iid_exact(n1_tls, n, grid, x_attr=x_attr)
            ladder_curves[f"indep_iid_k{n}"] = [
                {
                    "x": p["x"],
                    "mean_test_f1": p["test_f1"],
                    "oracle_test_f1": p["oracle_test_f1"],
                    "wall_seconds": p["wall_seconds"],
                    "extrapolated_with_replacement": 1.0 if n > s else 0.0,
                }
                for p in iid_pts
            ]

    # Paired stratified seed-cluster bootstrap: resample whole runs within each N stratum.
    # WOR is excluded inside with-replacement bootstrap draws (resampling N=1 seeds with replacement
    # violates without-replacement semantics); paired CIs are computed on the exact i.i.d. functional.
    sw_draws: list[float] = []
    iid_draws: list[float] = []
    diid_draws: list[float] = []
    deg_sw = 0
    deg_iid = 0

    for _ in range(n_boot):
        boot_by_n = {
            n: [rng.choice(timelines_by_n[n]) for _ in range(len(timelines_by_n[n]))]
            for n in n_sorted
        }
        b_sw, _, b_iid = _fit_arms_on_sample(boot_by_n, grid, x_attr=x_attr, rng=rng, include_wor=False)
        if b_sw.lambda_hat is not None:
            sw_draws.append(b_sw.lambda_hat)
        else:
            deg_sw += 1
        if b_iid.lambda_hat is not None:
            iid_draws.append(b_iid.lambda_hat)
            if b_sw.lambda_hat is not None:
                diid_draws.append(b_sw.lambda_hat - b_iid.lambda_hat)
        else:
            deg_iid += 1

    delta_wor_est = (
        swarm_fit.lambda_hat - wor_fit.lambda_hat
        if swarm_fit.lambda_hat is not None and wor_fit.lambda_hat is not None
        else None
    )
    delta_iid_est = (
        swarm_fit.lambda_hat - iid_fit.lambda_hat
        if swarm_fit.lambda_hat is not None and iid_fit.lambda_hat is not None
        else None
    )

    return OrdAxisAnalysis(
        x_axis=x_attr,
        grid=tuple(grid),
        n_values_swarm=n_sorted,
        n_values_indep_wor=n_indep_wor,
        n_values_indep_iid=n_indep_iid,
        n1_seed_count=s,
        swarm_fit=swarm_fit,
        indep_wor_fit=wor_fit,
        indep_iid_fit=iid_fit,
        lambda_swarm=_make_ci(swarm_fit.lambda_hat, sw_draws, n_boot),
        lambda_indep_wor=BootstrapCI(
            estimate=round(wor_fit.lambda_hat, 6) if wor_fit.lambda_hat is not None else None,
            ci_low=None,
            ci_high=None,
            valid_draws=0,
            total_draws=0,
        ),
        delta_lambda_wor=BootstrapCI(
            estimate=round(delta_wor_est, 6) if delta_wor_est is not None else None,
            ci_low=None,
            ci_high=None,
            valid_draws=0,
            total_draws=0,
        ),
        lambda_indep_iid_sensitivity=_make_ci(iid_fit.lambda_hat, iid_draws, n_boot),
        delta_lambda_iid_sensitivity=_make_ci(delta_iid_est, diid_draws, n_boot),
        degenerate_draws_swarm=deg_sw,
        degenerate_draws_indep_wor=0,
        degenerate_draws_indep_iid=deg_iid,
        ladder_curves=ladder_curves,
    )


def _censored_median(values: Sequence[float]) -> float | None:
    """Exact censored median over all seeds (unreached = +inf; returns None if >=50% unreached)."""
    if not values:
        return None
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        val = ordered[mid]
        return val if math.isfinite(val) else None
    lo, hi = ordered[mid - 1], ordered[mid]
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return None
    return 0.5 * (lo + hi)


def compute_milestones(
    timelines_by_n: Mapping[int, Sequence[RunTimeline]],
    milestones: Sequence[float],
    *,
    x_attr: str = "agent_total_tokens",
) -> list[MilestoneArmStats]:
    """Compute censored wall-clock speedup and compute multiplier to fixed hidden-test F1 milestones."""
    n_sorted = sorted(timelines_by_n)
    out: list[MilestoneArmStats] = []

    for m_f1 in milestones:
        raw_by_n: dict[int, tuple[int, int, float | None, float | None]] = {}
        for n in n_sorted:
            tls = timelines_by_n[n]
            walls: list[float] = []
            xs: list[float] = []
            reached = 0
            for tl in tls:
                hit_ev = next((ev for ev in tl.events if ev.current_main_test_f1 >= m_f1 - 1e-12), None)
                if hit_ev is not None:
                    reached += 1
                    walls.append(hit_ev.wall_seconds)
                    xs.append(float(getattr(hit_ev, x_attr)))
                else:
                    walls.append(math.inf)
                    xs.append(math.inf)
            raw_by_n[n] = (reached, len(tls), _censored_median(walls), _censored_median(xs))

        n1_wall = raw_by_n[1][2] if 1 in raw_by_n else None
        n1_x = raw_by_n[1][3] if 1 in raw_by_n else None

        for n in n_sorted:
            reached, total, med_w, med_x = raw_by_n[n]
            speedup = (
                round(n1_wall / med_w, 4)
                if n1_wall is not None and med_w is not None and med_w > 0
                else None
            )
            mult = (
                round(med_x / n1_x, 4)
                if n1_x is not None and med_x is not None and n1_x > 0
                else None
            )
            out.append(
                MilestoneArmStats(
                    milestone_f1=float(m_f1),
                    agents=n,
                    reached_count=reached,
                    total_seeds=total,
                    reached_fraction=round(reached / total, 4) if total else 0.0,
                    censored_median_wall_s=round(med_w, 2) if med_w is not None else None,
                    censored_median_x=round(med_x, 4) if med_x is not None else None,
                    wall_speedup_vs_n1=speedup,
                    compute_multiplier_vs_n1=mult,
                )
            )
    return out
