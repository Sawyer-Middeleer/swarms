# Slice 5 — Ord $\lambda$, Equal-Budget Ladder, Reports & Optional Figures

## 1. Contract Unlocked

`scaling/ord_ladder.py`, `scaling/report.py`, `scaling/figures.py`, and `scripts/analyze_scaling.py` consume `scaling_manifest.json` across $N \in \{1, 2, 4, 8\}$ × multi-seed runs and produce:

1. **Machine-readable `scaling_report.json`** and **publication-ready `scaling_report.md`** (100% pure Python stdlib — zero `numpy`/`matplotlib` dependency, always tested in CI), containing:
   - **Run Integrity Audit table:** per-run `stop_reason`, `budget_stop`, `agent_usd` & overshoot ratio, `cache_read_share`, `world_usd` & utilization, token/USD checksum status, and clock-skew flags.
   - **Toby Ord $\lambda$ Scaling Fits & 90% CIs:** $\text{F1}(N, T) \approx a + b \log_2(T) - c \log_2(N) \Rightarrow \lambda = 1 - c/b$ for **Swarm** ($\lambda_{\text{swarm}}$), **Pooled Independent Best-of-$k$** ($\lambda_{\text{indep}}$), and **Coordination Gain** ($\Delta\lambda = \lambda_{\text{swarm}} - \lambda_{\text{indep}}$), with paired stratified seed-cluster bootstrap 90% CIs (`[p5, p95]`). Primary fit on **cumulative `agent_total_tokens`**, plus parallel sensitivity fits on **`agent_usd`** and **`total_usd`** (exposing any cache-hit-rate confound).
   - **Equal-Budget Ladder table (Level 3 check, `arXiv:2611.32606`):** Hidden-test F1 (`current_main_test_f1`) for each $N$ vs. **dev-selected Independent Best-of-$N$** synthesized from `N=1` seeds at $T/N$ per seed (zero extra runs, zero hidden-test leakage), plus generalization gap (`test - dev`).
   - **Censored Hidden-Test F1 Milestone table:** `reached_fraction`, censored median wall-clock time & **wall-clock speedup** vs `N=1`, and censored median total tokens & **compute multiplier** ($T_N / T_1$) vs `N=1`.
   - **Structural Diagnostics table:** Dual-channel cross-agent lineage & causal-DAG / linear-`main` EvoTrace code-cycling aggregated by $N$.
2. **Optional publication PNG figures** via `--figures` (`scaling/figures.py`, lazy `numpy`/`matplotlib` imports behind `uv sync --extra analysis`).

---

## 2. API Seam & Module Ownership

### New Pure-Stdlib Core: `cuad-opt/scaling/ord_ladder.py`
Zero imports of `numpy`, `matplotlib`, `httpx`, or `modal`.

- **Step-function evaluation:**
  - `eval_step_at(events: Sequence[AlignedEvent], *, x_attr: str, y_attr: str, x_query: float) -> float`: right-continuous step function returning `y` of the latest event with `event.<x_attr> <= x_query` (anchored at baseline event `x = 0.0`).
  - `build_shared_log2_grid(timelines: Sequence[RunTimeline], *, x_attr: str, n_grid: int = 25) -> list[float]`:
    - `x_lo`: smallest positive `x_attr` across all non-baseline promoted events (floored at `1.0` for tokens, `1e-3` for USD).
    - `x_hi`: `min(getattr(tl, final_attr) for tl in timelines)` — **shared overlap domain, zero extrapolation past shortest run**.
    - Returns `n_grid` log2-spaced points `[2**(log2(x_lo) + i * step) for i in range(n_grid)]`.
- **Anti-leakage Independent Best-of-$k$ synthesis (zero extra runs):**
  - `synthesize_indep_bok_without_replacement(n1_timelines: Sequence[RunTimeline], k: int, grid: Sequence[float], *, x_attr: str, max_combos: int = 2000, rng: random.Random) -> list[dict[str, float]]`:
    - Requires `k <= len(n1_timelines)`.
    - Enumerates all $\binom{S}{k}$ without-replacement subsets (or deterministic `max_combos` sample if $\binom{S}{k} > \text{max\_combos}$).
    - For each subset $I$ and budget $T$: evaluates each seed $j \in I$ at $T / k$. Selects winner(s) maximizing **`dev_combined_f1` (`running_best_dev_f1`)** (averaging `current_main_test_f1` across dev ties — strictly NO hidden-test peeking!). Also records `oracle_test_f1 = max_{j \in I} test_f1_j(T/k)` as a separate labeled diagnostic and `wall_seconds = max_{j \in I} wall_s_j(T/k)`.
  - `synthesize_indep_bok_iid_exact(n1_timelines: Sequence[RunTimeline], k: int, grid: Sequence[float], *, x_attr: str) -> list[dict[str, float]]`:
    - Closed-form exact i.i.d. empirical-CDF expectation over $S$ `N=1` seeds sorted by `running_best_dev_f1` at $T/k$ (averaging `current_main_test_f1` across tied dev ranks):
      $$\mathbb{E}[\text{BoK}_{\text{dev}}(k, T)] = \sum_{m=1}^{S} \left[\left(\frac{m}{S}\right)^k - \left(\frac{m-1}{S}\right)^k\right] y_{(m)}(T/k)$$
    - Used as a **clearly labeled sensitivity field** when $k > S$ (e.g., $S=4$ seeds, $k=8$) so primary without-replacement $\lambda_{\text{indep}}$ never silently mixes replacement regimes.
- **Pure-stdlib 3×3 OLS Ord $\lambda$ solver:**
  - `fit_ord_ols(samples: Sequence[tuple[int, float, float]], *, min_slope_b: float = 1e-4) -> OrdFit`:
    - Inputs: `(N, T, f1)` triples with `N >= 1, T > 0`.
    - Fits $\text{F1}(N, T) = a + b \log_2(T) - c \log_2(N)$ by solving the 3×3 normal equations $X^T X \beta = X^T y$ via Gaussian elimination with partial pivoting (pure stdlib `math`).
    - Returns `OrdFit(a, b, c, lambda_hat, r_squared, rmse, n_points, degenerate, reason)`: sets `lambda_hat = 1.0 - c / b` when matrix is nonsingular and `b > min_slope_b`, else `lambda_hat = None, degenerate = True`.
- **Paired stratified seed-cluster bootstrap:**
  - `bootstrap_ord_comparison(timelines_by_n: Mapping[int, Sequence[RunTimeline]], grid: Sequence[float], *, x_attr: str, n_boot: int = 2000, seed: int = 0) -> OrdComparison`:
    - Deterministically seeded `random.Random(seed)`.
    - In each draw $b \in \{1, \dots, B\}$: resamples whole runs **with replacement within each $N$ stratum**; the resampled `N=1` seeds simultaneously supply (a) the $N=1$ arm of `swarm`, (b) the $N=1$ arm of `indep`, and (c) the pool for `indep` Best-of-$k$ ($k \le S$ primary without-replacement; full $k \in \mathcal{N}$ via exact i.i.d. formula in `iid_sensitivity`).
    - Computes point estimates + 90% percentile CIs (`[p5, p95]`) for `lambda_swarm`, `lambda_indep`, and `delta_lambda = lambda_swarm - lambda_indep`, plus `degenerate_draws` count.
- **Censored F1 milestones:**
  - `compute_milestones(timelines_by_n: Mapping[int, Sequence[RunTimeline]], milestones: Sequence[float], *, x_attr: str = "agent_total_tokens") -> list[MilestoneRow]`:
    - For each milestone $m$ and each $N$: finds first event where `current_main_test_f1 >= m` per seed (or `math.inf` if unreached).
    - Computes `reached_count`, `total_seeds`, `reached_fraction`.
    - Computes **censored median** wall-clock seconds and `x_attr` (treating unreached seeds as `+\infty`; returns `None` / `"censored"` whenever `< 50%` of seeds reach $m$).
    - Computes `wall_speedup_vs_n1 = median_wall_n1 / median_wall_n` and `compute_multiplier_vs_n1 = median_x_n / median_x_n1` when both medians are finite.

### New Pure-Stdlib Report Assembler: `cuad-opt/scaling/report.py`
- `analyze_sweep(manifest_path: Path, *, milestones: Sequence[float] = (0.55, 0.60, 0.65, 0.70, 0.72), n_boot: int = 2000, bootstrap_seed: int = 0, strict_checksum: bool = True) -> dict[str, Any]`:
  - Loads & validates `scaling_manifest.json` (hard cutover across all 7 required run files).
  - Runs `build_run_timeline` (Slice 3) + `analyze_run_diagnostics` (Slice 4) per run.
  - Runs `bootstrap_ord_comparison` on primary axis `agent_total_tokens` AND sensitivity axes `agent_usd` and `total_usd`.
  - Runs `compute_milestones`, Equal-Budget Ladder summary at shared budget checkpoints, and per-$N$ diagnostic aggregates.
  - Emits explicit `preflight_warnings` for any run with `stop_reason != "budget"`, `world_budget_exhausted == True`, `budget_overshoot_ratio > 1.15`, `not checksum_ok`, `clock_skew_warning`, or mixed `backend` values (`local` + `modal`) within the same sweep.
- `render_report_markdown(report: dict[str, Any]) -> str`:
  - Clean GitHub-flavored Markdown with 5 structured sections: (1) Run Integrity & Stop-Reason Audit, (2) Toby Ord $\lambda$ & Coordination Gain (90% CIs, Token + USD sensitivity), (3) Equal-Budget Ladder (Swarm vs. Dev-Selected Independent Best-of-$k$), (4) Hidden-Test F1 Milestones (Speedup & Compute Multiplier), (5) Structural Diagnostics (Cross-Agent Lineage & Causal-DAG / Main EvoTrace Cycling).

### Optional Plotting Module: `cuad-opt/scaling/figures.py`
- Zero top-level imports of `numpy` or `matplotlib` (imported lazily inside `render_scaling_figures(...)`; raises clear `ImportError("Optional plotting dependencies missing. Install with: uv sync --extra analysis")` if absent).
- Reuses the warm-paper light editorial palette from `scripts/make_report_figures.py` (`BG="#FAF9F6"`, `PANEL="#FFFFFF"`, `INK="#141413"`).
- Generates 4 high-DPI PNGs into `out_dir / "figures"`:
  1. `fig1_equal_budget_ladder_tokens.png` — Hidden-test F1 (`current_main_test_f1`) vs. $\log_2(\text{Agent Total Tokens})$ for $N \in \{1,2,4,8\}$ (seed mean + min/max band) overlaid with dashed dev-selected Independent Best-of-$k$ curves.
  2. `fig2_equal_budget_ladder_usd.png` — Same ladder plotted against $\log_2(\text{Total USD})$ (`agent_usd + world_usd`) to reveal any cache-hit-rate or GPU-spend divergence.
  3. `fig3_ord_lambda_and_milestones.png` — Left: $\lambda_{\text{swarm}}$, $\lambda_{\text{indep}}$, and $\Delta\lambda$ with 90% CI bars (token & USD axes); Right: wall-clock speedup vs. compute multiplier to fixed hidden-test F1 milestones (annotated with `reached_fraction`).
  4. `fig4_diagnostics_vs_n.png` — Left: dual-channel cross-agent lineage (git, artifact, combined) vs. $N$; Right: causal-DAG & linear-`main` EvoTrace code-cycling rate vs. $N$.

### New Thin CLI: `cuad-opt/scripts/analyze_scaling.py`
- Flags:
  - `--manifest` (required `Path` to `scaling_manifest.json`)
  - `--out-dir` (required `Path`, e.g. `reports/scaling`)
  - `--milestones` (`nargs="+"`, `type=float`, default `[0.55, 0.60, 0.65, 0.70, 0.72]`)
  - `--n-boot` (`int`, default `2000`)
  - `--bootstrap-seed` (`int`, default `0`)
  - `--figures` (`action="store_true"`, default `False`)
- Writes `out_dir / "scaling_report.json"` and `out_dir / "scaling_report.md"` atomically.
- Imports and calls `scaling.figures.render_scaling_figures` ONLY when `--figures` is passed; catches `ImportError` and prints install hint to `stderr` with exit code `2`.

---

## 3. Human-Runnable Surface

```bash
cd cuad-opt
# Pure stdlib JSON + Markdown report (always works in base/dev env):
uv run python scripts/analyze_scaling.py --manifest scaling_manifest.json --out-dir reports/scaling

# With optional matplotlib figures:
uv sync --extra analysis
uv run --extra analysis python scripts/analyze_scaling.py --manifest scaling_manifest.json --out-dir reports/scaling --figures
```

---

## 4. Verification Gates

Create `cuad-opt/tests/test_scaling_ord_ladder.py`:
1. **Exact mathematical Ord $\lambda$ recovery:** Synthesize noiseless curves $\text{F1}(N, T) = a + b \log_2(T) - c \log_2(N)$ across $N \in \{1, 2, 4, 8\}$ for ground-truth $\lambda \in \{0.0, 0.5, 0.75, 1.0, 1.25\}$ -> assert $|\hat\lambda - \lambda| < 10^{-8}$ and $R^2 > 0.999999$.
2. **Anti-leakage Independent Best-of-$k$ test:** Construct 3 `N=1` seeds where seed #3 has the highest `dev_f1` at $T/2$ (`0.70`) but lower `test_f1` (`0.61`) than seed #2 (`dev=0.68, test=0.66`) -> assert dev-selected BoK selects seed #3's `0.61` (proving zero test peeking!), while `oracle_test_f1` separately reports `0.66`; verify exact closed-form i.i.d. formula matches brute-force $S^k$ enumeration to `< 1e-12` (including dev-tie averaging).
3. **Without-replacement vs. $k > S$ separation test:** With $S=3$ `N=1` seeds and sweep $N \in \{1, 2, 4, 8\}$, verify primary without-replacement `indep` covers $k \in \{1, 2\}$ cleanly without silent replacement, while `iid_sensitivity` covers full $k \in \{1, 2, 4, 8\}$ with explicit `extrapolated_with_replacement = True` flag.
4. **Paired cluster bootstrap determinism & degeneracy tests:** Same `--bootstrap-seed` yields bit-identical JSON output; `ci_low <= point_estimate <= ci_high` on well-behaved data; flat $b = 0$ curves increment `degenerate_draws` cleanly without `ZeroDivisionError` or `NaN` in JSON.
5. **Censored milestone test:** 1 of 3 seeds reaches `0.72` -> `reached_fraction == 1/3` and censored median is `None` (`"censored"` in Markdown); 2 of 3 seeds reach `0.65` -> finite censored median equals the 2nd-fastest seed (exact order statistic, zero survivorship bias).
6. **End-to-end pure-stdlib sweep test with `numpy`/`matplotlib` blocked:** Block `numpy` and `matplotlib` via `sys.meta_path` hook; build a complete synthetic 4×2 sweep (`N ∈ {1, 2, 4, 8}`, 2 seeds, real git bundles, all 7 required files per run + `scaling_manifest.json`) and invoke `scripts.analyze_scaling.main(...)` -> verify `scaling_report.json` and `scaling_report.md` render cleanly with zero third-party plotting imports, and `--figures` exits code `2` with the `uv sync --extra analysis` hint.
7. **Hard-cutover failure test:** Deleting `legion_events.jsonl`, `run_meta.json`, or `test_trajectory.json` from any manifest run causes `analyze_scaling` to fail immediately naming the missing file.
8. **Optional figures test (`pytest.importorskip("matplotlib")`):** Renders all 4 PNGs into `tmp_path` and verifies valid non-empty PNG files.

### Visual Verification Gate (When `--figures` Is Executed)
Whenever `scaling/figures.py` renders PNGs (during Slice 5 development with `--extra analysis` or on real sweep data):
1. **Mandatory independent critique:** Run an unprimed `screenshot-critique` pass on all 4 generated PNGs to check label collisions, legend clipping, axis readability, CI bar visibility, and figure hierarchy before accepting `scaling/figures.py`.
2. **Non-blocking human preview checkpoint:** Open the 4 PNGs via `preview-shots` (on macOS) or present the paths clearly, allow ~5 min if interactive for taste feedback, then close windows / record decisions in the spec README and proceed without stalling.

### Final Full-Suite Verification (Once All 5 Slices Land)
```bash
cd cuad-opt
uv run --frozen --extra dev ruff check ..
PYTHONPATH=".:../legion/src" uv run --frozen --extra dev pytest -v
```
Inspect the actual generated `scaling_report.md` and `scaling_report.json` from the synthetic sweep fixture before marking the spec ready for `close-spec`.

---

## 5. Delegated Decisions & Must-Stay-Green

- **Delegated to implementer:** Exact matplotlib axis tick formatting, legend placement, figure dimensions, and Markdown table column alignment (subject to passing `screenshot-critique` for figures).
- **Must stay green:** Full `cuad-opt` test suite (`pytest -v`), `ruff check ..`, `uv.lock` frozen consistency, and zero changes to `services/` or `legion/`.
- **Human feedback that would change this slice:** Adding/removing default hidden-test F1 milestones (`0.55, 0.60, 0.65, 0.70, 0.72`), changing CI width (90% `[p5, p95]` vs 95%), or adjusting figure panel layout.
