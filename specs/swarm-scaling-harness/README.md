# Swarm-Scaling Harness (`cuad-opt`)

## Next Agent Prompt

You are implementing the `cuad-opt` swarm-scaling harness specification on `Sawyer-Middeleer/swarms`.

- **Status:** Slices 1–6 implemented on branch `feat/slice-6-local-backend` (`1 CPU / 2 GiB` agent sandboxes in `task/*/task.toml`; zero changes to `cuad-opt/services/` or `infra/`). Both `--backend modal` (default) and `--backend local` (Docker + local GPU) are supported.
- **Last updated:** 2026-12-03
- **Exact next pickup point:** Merge `feat/slice-6-local-backend` via PR, then run the `N in {1, 4, 16}` sweep on Modal (`--backend modal`) or locally (`scripts/local_stack.py --build && scripts/local_stack.py up`, then `scripts/run.py --backend local ...`), followed by `scripts/eval_test.py`, `scripts/archive_run.py`, and `scripts/analyze_scaling.py`.
- **Active constraints & warnings:**
  - **Hard cutover (no legacy shims).** The new timeline and scaling-analysis modules require the v1 sweep schema (`run_meta.json`, `legion_run.json`, `legion_events.jsonl`, `events.jsonl`, `export.json`, `pipeline.bundle`, `test_trajectory.json`) and fail fast with explicit errors on missing files or invalid schema versions.
  - **Pure stdlib core.** Everything under `cuad-opt/scaling/` except `scaling/figures.py` MUST import zero third-party plotting/numerical libraries (`numpy`, `matplotlib`). Optional plotting lives behind `[project.optional-dependencies] analysis = ["numpy>=1.26", "matplotlib>=3.9"]`.
  - **Humans merge.** Land each slice (or coherent PR group) on a branch via PR; never commit directly to `main`.
  - **Keep CI green:** `uv run --frozen --extra dev ruff check ..` and `PYTHONPATH=".:../legion/src" uv run --frozen --extra dev pytest -v`.

### Global TODO Checklist

- [x] **Slice 1** (`slices/01-launch-archive-and-contracts.md`) — Added `[analysis]` extra in `pyproject.toml`, parameterized `spec-no-llm.yaml` & `spec-acc-n1.yaml` (`AGENT_MAX_TURNS:-50`, `TRIAL_HOURS:-16`, `BUDGET_USD:-2.0`), neutralized hardcoded 2h/\$5 text in `prompts/team-*.md`, added `scaling/{schemas,launch,manifest}.py`, extracted shared `scripts/_common.py`, updated `scripts/run.py` (`world-bot`, baseline eval, `--dry-run`, `--reuse-run`, `--task-dir` overrides) & `scripts/archive_run.py`, and set `1 CPU / 2 GiB` agent sandboxes in `task/*/task.toml`.
- [x] **Slice 2** (`slices/02-hidden-test-trajectory.md`) — Added `scaling/test_eval.py` and updated `scripts/eval_test.py` for fast `/_admin/state` promoted-history scoring, idempotent resume, adaptive `bump_budget_usd`, and crash-safe incremental writes to `test_trajectory.json`.
- [x] **Slice 3** (`slices/03-token-cost-timeline.md`) — Added `scaling/timeline.py` with exact `legion/controller/health.py` & `prices.py` token/cost parity (pinned by CI parity test), sub-turn `[turn_started, turn_ended]` proration, `spend_ledger` World spend excluding post-run `test-*` rows, and `current_main_test_f1(t)` incumbent trajectories.
- [x] **Slice 4** (`slices/04-trajectory-diagnostics.md`) — Added `scaling/diagnostics.py` computing dual-channel cross-agent lineage (git ancestry + trained-artifact references) and causal-DAG + linear-`main` EvoTrace code-cycling rates from `export.json` + `pipeline.bundle`.
- [x] **Slice 5** (`slices/05-ord-ladder-and-reporting.md`) — Added `scaling/ord_ladder.py` (anti-leakage dev-selected Independent Best-of-$k$, pure-stdlib 3×3 OLS Ord $\lambda$, paired stratified seed-cluster bootstrap 90% CIs, censored F1 milestones), `scaling/report.py`, `scaling/figures.py`, and `scripts/analyze_scaling.py`.
- [x] **Slice 6 (Optional)** (`slices/06-local-execution-backend.md`) — Added `local_backend/` (`world_server.py`, `msgboard_server.py`, `worker_entry.py`, `docker/Dockerfile.{eval,gpu}`), `spec-no-llm-local.yaml`, `spec-acc-n1-local.yaml`, `scripts/local_stack.py`, `--backend local|modal` support across `scaling/{schemas,launch,report}.py` and `scripts/{run,eval_test,archive_run}.py`, and `tests/test_local_backend.py` (with Windows `msvcrt` `fcntl.flock` shim for local Msgboard and zero edits to `services/` or `infra/`).

> **Handoff instruction:** Before ending your pass, update the **Status**, **Last updated**, **Exact next pickup point**, and **Global TODO Checklist** above with the exact commit/PR state and any newly discovered edge cases.

---

## Goal & Scope

Update the `cuad-opt` experiment harness to execute and rigorously analyze a matched-compute **Toby Ord Swarm Scaling** + **Equal-Budget Ladder** sweep ($N \in \{1, 4, 16\}$ agents × multi-seed, matched total agent budget e.g. \$2.00, `no_llm_accuracy` mode on `thinkingmachines/inkling-2-mini`, `min_delta_f1=0.005`) **without expanding experimental scope**.

### Explicitly Out of Scope
- Automated multi-run sweep orchestrator loops (operators run individual single-run `scripts/run.py` commands and track them in `scaling_manifest.json`).
- New experimental arms (periodic forgetting / context resets, multi-model / heterogeneous swarms, prompt ablations, Pareto-mode sweeps).
- Legacy fallback compatibility shims for older archived runs lacking `legion_events.jsonl`, `run_meta.json`, or `test_trajectory.json`.
- Changes to `cuad-opt/services/` or `legion/` (zero Modal redeployment required).

---

## Reference Literature Grounding This Design

- **Toby Ord (2026), *Swarm Scaling*** (`https://www.tobyord.com/writing/swarm-scaling`) — Stepping-on-toes exponent $\lambda \in [0, 1]$ from $\text{F1}(N, T) \approx a + b \log_2(T) - c \log_2(N)$ with $\lambda = 1 - c/b$, measuring how much of an $N$-fold parallel team converts into effective compute speedup versus coordination loss.
- **Hugging Face (2026), *Training Swarms*** (`https://huggingface.co/blog/training-swarms`) — Shared-artifact vs. isolated peer scaling trajectories and wall-clock speedup vs. compute multiplier framing.
- **Equal-Budget Ladder (`arXiv:2611.32606`) & Token-Matched Evals (`arXiv:2610.23977`)** — Primary x-axes must be cumulative total agent tokens and total USD (never proposal/eval count); Level-3 coordination proof requires beating pooled **Independent Best-of-$k$** synthesized from `N=1` seeds at $T/k$ compute per seed.
- **SwarmWorld (`arXiv:2608.26081`) & SwarmRSI (`arXiv:2610.20431`)** — Cross-agent lineage rate (combining commits and shared artifacts across $\ge 2$ agents) separates genuine collaborative discovery from parallel independent search.
- **EvoTrace (`arXiv:2605.20086`)** — Line re-introduction / code-cycling rate along causal commit lineages detects wasted exploration and oscillation under fixed compute budgets.

---

## Architecture & Single-Owner Invariants

The design reads as if `cuad-opt` were built for matched-compute scaling experiments from day one — zero bolted-on wrappers, zero duplicated helpers, and clean separation between remote Modal runtime (`services/`), pure offline science (`scaling/`), and thin CLI adapters (`scripts/`).

```text
cuad-opt/
├── pyproject.toml                   # [project.optional-dependencies] analysis = ["numpy>=1.26", "matplotlib>=3.9"]
├── spec-no-llm.yaml                 # Parameterized BUDGET_USD, LOOP_UNTIL, RUN_TIMEOUT_S, TRIAL_HOURS, AGENT_MAX_TURNS
├── spec-acc-n1.yaml                 # Same env vars; solo no-msgboard spec for N=1
├── prompts/
│   ├── team-no-llm.md               # Neutralized budget/clock sentence (no hardcoded "2-hour clock and $5.00")
│   └── team-acc-n1.md               # Neutralized budget/clock sentence + min_delta_f1 alignment
├── scaling/                         # Pure-stdlib + Pydantic core library (ZERO Modal/httpx/numpy/matplotlib top-level imports)
│   ├── __init__.py                  # Package marker
│   ├── schemas.py                   # Layer 0: Frozen Pydantic v2 models, schema_version=1, strict loaders/validators
│   ├── launch.py                    # Layer 1: LaunchPlan (N=1 vs N>=2), limit checks, safe .legion copy, RunMeta writer
│   ├── manifest.py                  # Layer 1: scaling_manifest.json load, validation, atomic upsert
│   ├── test_eval.py                 # Layer 1: Chronological promoted targets, idempotent diff, headroom bump policy
│   ├── timeline.py                  # Layer 1: Legion token/cost parity engine, sub-turn proration, spend_ledger alignment
│   ├── diagnostics.py               # Layer 1: Dual-channel cross-agent lineage + causal-DAG & main EvoTrace cycling
│   ├── ord_ladder.py                # Layer 2: Step curves, dev-selected BoK, 3x3 OLS lambda, paired cluster bootstrap, milestones
│   ├── report.py                    # Layer 3: Sweep assembly -> scaling_report.json + scaling_report.md
│   └── figures.py                   # Layer 3: Optional matplotlib/numpy PNG suite (lazy imports inside functions)
├── scripts/                         # Layer 4: Thin CLI & HTTP/subprocess adapters
│   ├── _common.py                   # Shared load_env(), ensure_pipeline_bundle(), provision_world_bot()
│   ├── run.py                       # Single-run launcher -> delegates to scaling.launch + optional scaling.manifest
│   ├── archive_run.py               # Active-run-guarded archiver -> shares scaling.launch.archive_legion_bundle
│   ├── eval_test.py                 # Idempotent hidden-test trajectory runner -> delegates to scaling.test_eval
│   └── analyze_scaling.py           # Offline sweep analyzer CLI -> delegates to scaling.report (+ optional scaling.figures)
└── tests/
    ├── test_scripts.py              # Existing + updated launcher/archiver contract tests
    ├── test_scaling_schemas.py      # Slice 1: schema round-trips & hard-cutover errors
    ├── test_scaling_launch.py       # Slice 1: spec validation, N=1/N>=2 auto-select, regex .legion match, manifest
    ├── test_scaling_test_eval.py    # Slice 2: chronological promoted selection, idempotent skip, adaptive bump
    ├── test_scaling_timeline.py     # Slice 3: Legion Health/prices parity, sub-turn proration, test-* exclusion, checksum
    ├── test_scaling_diagnostics.py  # Slice 4: dual-channel lineage + causal-DAG vs parallel-branch EvoTrace cycling
    └── test_scaling_ord_ladder.py   # Slice 5: exact lambda recovery, BoK anti-leakage, cluster bootstrap, stdlib-only CLI
```

### Single-Owner Table

| Concept | Sole Owner | Rule |
|---|---|---|
| Artifact schemas & strict validation (`schema_version=1`) | `scaling/schemas.py` | No ad-hoc dict validation or silent defaults in `scripts/` or downstream modules. |
| Spec auto-selection, limit checks, `.legion/` regex copy | `scaling/launch.py` | Shared by `scripts/run.py` and `scripts/archive_run.py`; deletes old `_copy_legion_run_json`. |
| `scaling_manifest.json` CRUD & cross-run checks | `scaling/manifest.py` | Atomic writes; unique `run_id` and `(agents, seed)`. |
| Hidden-test target selection & budget bump policy | `scaling/test_eval.py` | `scripts/eval_test.py` owns only CLI args and `httpx` calls. |
| Legion token/cost accounting & World alignment | `scaling/timeline.py` | Pinned to `legion/controller/health.py` & `prices.py` by CI parity test. |
| Git-bundle lineage & EvoTrace code cycling | `scaling/diagnostics.py` | Pure diff/lineage math separated from read-only `git` bundle adapter. |
| Step curves, Independent Best-of-$k$, Ord OLS, bootstrap | `scaling/ord_ladder.py` | 100% pure stdlib; zero `numpy`/`matplotlib` imports. |
| Sweep report JSON/Markdown rendering | `scaling/report.py` | Single source of truth for all reported tables & integrity audits. |
| Matplotlib PNG chart generation | `scaling/figures.py` | Lazy imports inside functions; only imported when `--figures` is passed. |
| Optional local World + Msgboard + Docker workers | `local_backend/` + `scripts/local_stack.py` | Deferred to Slice 6; zero edits to `services/`. |
| Remote Modal World, proxy, eval & GPU workers | `services/` | **Untouched** by this spec. |

---

## Slice Dependency Graph & Review Map

```mermaid
flowchart LR
    S1["Slice 1: Contracts, Specs & Launch/Archive"] --> S2["Slice 2: Idempotent Hidden-Test Trajectory"]
    S1 --> S3["Slice 3: Token & Cost Timeline"]
    S2 --> S3
    S1 --> S4["Slice 4: Trajectory Diagnostics"]
    S3 --> S5["Slice 5: Ord Lambda, Ladder & Reports"]
    S4 --> S5
    S1 --> S6["Slice 6: Optional Local Execution Backend"]
```

| Slice | Unlocks | Human-Runnable Checkpoint |
|---|---|---|
| **[01 — Launch, Archive & Contracts](slices/01-launch-archive-and-contracts.md)** | Matched-compute single runs + 7-file archived run bundle + manifest tracking | `uv run python scripts/run.py --agents 1 --dry-run` and `--agents 4 --dry-run` |
| **[02 — Hidden-Test Trajectory](slices/02-hidden-test-trajectory.md)** | Resumable chronological hidden-test scoring of `baseline-v0` + all `promoted=1` checkpoints | `uv run python scripts/eval_test.py --run-id <id>` (produces `test_trajectory.json`) — **real sweep can start here** |
| **[03 — Token & Cost Timeline](slices/03-token-cost-timeline.md)** | Verified turn-level token/USD/World timeline + incumbent `current_main_test_f1(t)` | Parity pytest against `legion.controller.health` + CLI/API dump on first run |
| **[04 — Trajectory Diagnostics](slices/04-trajectory-diagnostics.md)** | Dual-channel cross-agent lineage & causal-DAG/main EvoTrace code-cycling metrics | Synthetic multi-agent git-bundle test + offline run inspection |
| **[05 — Ord $\lambda$ & Reporting](slices/05-ord-ladder-and-reporting.md)** | Full Equal-Budget Ladder, $\lambda_{\text{swarm}}$, $\lambda_{\text{indep}}$, $\Delta\lambda$ (90% CIs), milestones, MD/JSON + optional PNGs | `uv run python scripts/analyze_scaling.py --manifest <path> --out-dir <dir> [--figures]` |
| **[06 — Local Execution Backend](slices/06-local-execution-backend.md)** | Optional `--backend local` (Docker sandboxes + local Msgboard + local CPU/RTX-GPU World, \$0 Modal) — deferred | `uv run python scripts/local_stack.py up` (after Slice 6 is implemented) |

---

## Locked Data Contracts (Hard Cutover, `schema_version = 1`)

Every completed run directory `runs/<run_id>/` MUST contain **all 7 files**:
1. `run_meta.json` — sweep coordinates (`agents`, `seed`, `mode`, `min_delta_f1`, `budget_usd`, `world_budget_usd`), limits (`trial_hours`, `agent_max_turns`, `loop_until`, `run_timeout_s`), `spec_path`, `task_dir`, `stop_reason`, `budget_stop`, `legion_run_dir`, `started_at`, `ended_at`, `elapsed_seconds`, `exit_code`, `world_spent_at_exit_usd`, `world_budget_exhausted`.
2. `legion_run.json` — verbatim copy of `.legion/<run_id>-<stamp>/run.json`.
3. `legion_events.jsonl` — verbatim copy of `.legion/<run_id>-<stamp>/events.jsonl`.
4. `events.jsonl` — exported World event stream.
5. `export.json` — exported World state (`candidates`, `artifacts`, `spend_ledger`, `budget`, `mode`, `min_delta_f1`).
6. `pipeline.bundle` — full `--all` git bundle of World's bare repo.
7. `test_trajectory.json` — chronological hidden-test evaluation of `baseline-v0` + every `promoted=1` dev candidate (plus optional unpromoted `#1 dev` tagged `is_promoted=false, is_dev_best=true`).

`scaling_manifest.json` tracks all runs in a sweep with repo-relative `runs_dir` / `path` entries and enforces unique `run_id` and unique `(agents, seed)`.

---

## Code-Verified Risk Register (Addressed Explicitly by Slice)

1. **Per-turn `agent_max_turns` token lag & budget overshoot (`legion/harbor/agent.py:242-260`, `worker/agents.py:604`):** Pi only downloads `pi.txt` and emits `usage`/`turn_ended` (and `localrun` only checks `limits.budget_usd`) at turn end, then seamlessly resumes `--continue` on `reason == "max_turns"`. **Fix:** Slice 1 sets default `AGENT_MAX_TURNS:-50` (instead of 250 or 1000) for tight budget stopping and 2–4 min turn checkpoints; Slice 3 linearly prorates active turns across `[turn_started, turn_ended]` so mid-turn evals never collapse to `T = 0`.
2. **Modal 24h sandbox cap (`legion/harbor/spec.py:232-241`):** `trial_hours * 3600 + turn_timeout (1800s) + 600 < 86400` requires `trial_hours < 23.33`, and `run_timeout_seconds > parse_duration(loop.while.until)`. **Fix:** Slice 1 defaults `TRIAL_HOURS:-16`, `LOOP_UNTIL:-12h`, `RUN_TIMEOUT_S:-45000`, `BUDGET_USD:-2.0`, `world_budget_usd=15.0` and validates locally before touching Modal.
3. **`.legion/` prefix collision (`scripts/run.py:48`):** `p.name.startswith(run_id)` collides `cuad-n1-s1` with `cuad-n1-s10-...`. **Fix:** Slice 1 uses strict timestamp regex `^{re.escape(run_id)}-\d{8}-\d{6}(?:-\d+)?$` plus pre-launch directory snapshotting in `scaling/launch.py`.
4. **`scripts/run.py` misconfigurations:** Wrong default `--task-dir` (`task/agent`), mandatory Msgboard reset on `N=1`, missing `mode`/`min_delta_f1`/`world-bot`/`baseline-v0` on fresh `/_admin/reset`, and `--dry-run` mutating `pipeline.bundle`. **Fix:** Slice 1 derives default `--task-dir` from chosen spec's `task.path`, skips Msgboard when spec omits `message_board`, provisions `world-bot` + evaluates baseline anchor on fresh resets, and defers bundle creation past `--dry-run`.
5. **Active-run overwrite & `dev_leaderboard` truncation (`services/world.py:785-808, 1038`):** `dev_leaderboard` omits `promoted` and truncates at `LIMIT 200` (prior runs exceeded 215 evals). **Fix:** Slices 1 & 2 guard active `run_id` via `GET /_admin/state`, and Slice 2 reads untruncated `state["candidates"]`.
6. **SQLite PK collision & budget exhaustion on `eval_test.py` retry:** Re-posting `test-<cid>` fails `PRIMARY KEY` *after* paying for 60-PDF eval, and bumping budget only on `idx == 0` fails mid-batch. **Fix:** Slice 2 skips existing `split == "test"` rows in `state["candidates"]`, dynamically bumps whenever `remaining_usd < headroom_usd`, and atomically checkpoints `test_trajectory.json` after each candidate.
7. **Token double-counting, EOF loss & `test-*` spend pollution:** Pi `reasoning` is already inside `output`; `cache_write` bills at `input` price; killed turns at shutdown need EOF flush; failed GPU training jobs write `spend_ledger` without `events.jsonl`; post-run `eval_test.py` appends `test-*` rows to `spend_ledger`. **Fix:** Slice 3 mirrors `health.py`/`prices.py` exactly (verified by CI parity test), flushes at EOF, computes `world_usd` from `spend_ledger` excluding `split == "test"` evals, and verifies checksum against `legion_run.json`.
8. **Hidden-test peeking, oracle Best-of-$k$, and autocorrelated bootstrap CIs:** Taking `cummax(test_f1)` or oracle `max(test_f1)` cheats on hidden test; bootstrapping trajectory points yields overconfident CIs; parallel-branch chronological diffs fabricate $O(N)$ code cycling. **Fix:** Slice 4 computes causal-DAG + linear-`main` cycling and dual-channel lineage; Slice 5 uses incumbent `current_main_test_f1(T)`, dev-selected Independent Best-of-$k$, paired stratified seed-cluster bootstrap, balanced log2-spaced shared compute grid (token + USD sensitivity), and censored F1 milestones.

---

## Visual Verification Gate (Optional `--figures` in Slice 5)

Slice 5's core deliverable (JSON/Markdown stats) is pure stdlib and text-verified. Whenever optional matplotlib figures are rendered (`uv run --extra analysis python scripts/analyze_scaling.py ... --figures`), the implementing contributor should:
1. Visually inspect every generated PNG for label collisions, clipping, and readability before accepting the figure layout.
2. Share or preview the rendered PNG paths for human review when interactive.

---

## Known Unknowns & Deferred Choices

- **Exact `N=1` burn rate at `AGENT_MAX_TURNS=50`:** Prior `N=1` burned \$1.24 in 2h (`~0.62/hr`), projecting ~6.5h for \$4.00. Defaults (`12h` loop, `16h` trial, `12.5h` timeout) give ~2× headroom; if the first real `N=1` pilot burns slower or faster, `LOOP_UNTIL`/`TRIAL_HOURS` can be tuned via CLI flags without code changes.
- **Number of `N=1` seeds ($S$) vs max $N=16$:** With $S \ge 16$ `N=1` seeds, strict without-replacement Independent Best-of-$k$ covers the entire $k \in \{4, 16\}$ ladder; with $S \in \{3, 4\}$ seeds, strict without-replacement covers $k \le S$ and Slice 5 automatically reports the closed-form i.i.d. empirical-CDF estimate for $k > S$ in a clearly labeled sensitivity section with paired bootstrap CIs (never silently mixing replacement regimes).
- **Deferred (future work, explicitly outside this spec):** Periodic context resets/forgetting (`arXiv:2610.20563`), heterogeneous model-family swarms, and Pareto-mode scaling sweeps.
