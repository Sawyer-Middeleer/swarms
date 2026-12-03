# Slice 2 — Idempotent Promoted-History Hidden-Test Evaluator

## 1. Contract Unlocked

`scripts/eval_test.py` evaluates `baseline-v0` plus every `promoted == 1` dev candidate chronologically (and optionally the unpromoted `#1 dev` candidate, clearly tagged `is_promoted=false, is_dev_best=true`) on the 60 hidden `test` PDFs, producing `runs/<run_id>/test_trajectory.json` (`schema_version = 1`).

Fixes four production hazards in the current `scripts/eval_test.py`:
1. **No `dev_leaderboard` truncation or missing `promoted` column:** Reads fast read-only `GET /_admin/state` -> `state["candidates"]` (untruncated, chronological `ts` order, includes `promoted`) instead of `dev_leaderboard` (`LIMIT 200`, omits `promoted`) or slow tar `GET /_admin/export`.
2. **Idempotent / resumable retries:** Checks existing `split == "test"` rows in `state["candidates"]` (`test-<cid>`) before posting `/_admin/eval_split`, preventing SQLite `PRIMARY KEY` `IntegrityError` crashes *after* paying for a 60-PDF eval.
3. **Adaptive World budget headroom:** Checks live `remaining_usd` before *every* uncached eval and sends `bump_budget_usd` whenever `remaining_usd < headroom_usd` (instead of bumping only on `idx == 0`).
4. **Active-run guard & crash-safe checkpointing:** Verifies World's active `run_id` matches `--run-id` (if given) and atomically writes `runs/<run_id>/test_trajectory.json` after each candidate completes.

> **Operational milestone:** Once Slices 1 and 2 land, an operator can immediately execute and hidden-test-score the full $N \in \{1, 2, 4, 8\}$ × multi-seed sweep while Slices 3–5 are implemented in parallel.

---

## 2. API Seam & Module Ownership

### New Pure-Stdlib Module: `cuad-opt/scaling/test_eval.py`
Contains all pure target-selection, idempotent partitioning, budget-bump, and trajectory-assembly logic (zero `httpx` or CLI code):

- `select_trajectory_targets(candidates: list[dict[str, Any]], *, explicit_ids: list[str] | None = None, include_dev_best: bool = True) -> list[dict[str, Any]]`:
  - Filters `split == "dev"` rows from `state["candidates"]` (preserves full untruncated history, >200 rows safe).
  - If `explicit_ids` is provided: selects those exact dev `candidate_id`s in chronological `dev_ts` order (raising `ValueError` if any requested ID is absent from `split == "dev"`).
  - Default (promoted-history mode):
    1. Identifies baseline dev anchor (`candidate_id == "baseline-v0"`, or first `candidate_id.startswith("baseline-")` if present), tagged `is_baseline = True`.
    2. Collects all `split == "dev"` candidates with `int(c.get("promoted", 0)) == 1`, sorted chronologically by `(ts, candidate_id)`.
    3. Identifies the highest `combined_f1` dev candidate (`#1 dev`, tie-broken by earliest `ts`). If `include_dev_best` is `True` and `#1 dev` is not already in the target list (e.g., beat `main` by `+0.004 < min_delta_f1`), appends it in chronological position tagged `is_promoted = False, is_dev_best = True`.
    4. Deduplicates by `candidate_id` while preserving `(ts, candidate_id)` chronological order and baseline-first anchor.
- `partition_existing_tests(targets: list[dict[str, Any]], candidates: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]`:
  - Indexes `split == "test"` rows in `candidates` by `candidate_id`.
  - For each target `dev_cid`, checks `test_cid = f"test-{dev_cid}"`.
  - Returns `(cached_by_dev_cid, pending_targets)`.
- `compute_budget_bump(*, remaining_usd: float, headroom_usd: float, bump_step_usd: float) -> float`:
  - Returns `bump_step_usd` when `remaining_usd < headroom_usd`, else `0.0`.
- `make_trajectory_point(dev_row: dict[str, Any], test_row: dict[str, Any], *, order: int, is_baseline: bool, is_promoted: bool, is_dev_best: bool, cached: bool) -> TestTrajectoryPoint`:
  - Produces frozen `TestTrajectoryPoint` (defined in `scaling/schemas.py`):
    ```json
    {
      "order": 0,
      "dev_candidate_id": "baseline-v0",
      "test_candidate_id": "test-baseline-v0",
      "dev_ts": "2026-12-01T00:01:00+00:00",
      "agent": "baseline",
      "parent_id": "main",
      "commit_sha": "abc123...",
      "note": "v0 baseline (BM25 + regex)",
      "is_baseline": true,
      "is_promoted": false,
      "is_dev_best": false,
      "dev_combined_f1": 0.5225,
      "dev_presence_f1": 0.6800,
      "dev_span_f1": 0.3650,
      "test_combined_f1": 0.4570,
      "test_presence_f1": 0.6570,
      "test_span_f1": 0.2570,
      "test_micro_presence_f1": 0.6400,
      "test_micro_span_f1": 0.2500,
      "test_hallucination_rate": 0.0,
      "test_eval_cost_usd": 0.0,
      "test_usd_per_1k_docs": 0.0,
      "test_p50_s": 0.2,
      "test_p95_s": 0.6,
      "n_docs": 60,
      "error_count": 0,
      "cached": false
    }
    ```
- `build_test_trajectory(run_id: str, mode: str, min_delta_f1: float, points: list[TestTrajectoryPoint], *, evaluated_at: str) -> TestTrajectory`:
  - Produces frozen `TestTrajectory` (`schema_version = 1`, `run_id`, `split = "test"`, `mode`, `min_delta_f1`, `evaluated_at`, `test_eval_spend_usd = round(sum(p.test_eval_cost_usd for p in points), 6)`, `points` sorted by `order`).

### Thin CLI Update: `cuad-opt/scripts/eval_test.py`
- Flags:
  - `--run-id` (optional str): if provided, asserts `state["run_id"] == args.run_id` before any eval call (exits non-zero on mismatch).
  - `--candidates` (optional `nargs="*"`): explicit dev candidate IDs override; omitted = promoted-history mode (default).
  - `--no-dev-best` (action `store_true`): disables appending unpromoted `#1 dev` candidate.
  - `--headroom-usd` (float, default `1.0`): minimum remaining World USD headroom before triggering a budget bump.
  - `--bump-step-usd` (float, default `2.0`): USD bump passed to `POST /_admin/eval_split` when remaining `< headroom_usd`.
  - `--dry-run` (action `store_true`): prints planned target queue (`cached` vs `pending` count, commit SHAs, dev F1s) and exits `0` without evaluating.
- Execution flow:
  1. `GET /_admin/state` (fast JSON, no tar bundle download).
  2. Verify `--run-id` if supplied.
  3. Call `select_trajectory_targets` and `partition_existing_tests`.
  4. Write initial `runs/<run_id>/test_trajectory.json` atomically if any cached points exist, then loop over `pending_targets`:
     - Compute `bump = compute_budget_bump(remaining_usd=..., headroom_usd=..., bump_step_usd=...)`.
     - `POST /_admin/eval_split` with `candidate_id=f"test-{cid}"`, `parent_id=cid`, `split="test"`, `promote_if_pareto=False`, `bump_budget_usd=bump` (only when `bump > 0`).
     - Update `remaining_usd` from `res["budget"]["remaining_usd"]`.
     - Atomically re-save `runs/<run_id>/test_trajectory.json` immediately after each completed candidate.
  5. Do **not** mutate `run_meta.json["world_budget_usd"]` (keep optimization budget metadata untouched).
  6. Print a clean summary table showing dev F1, hidden-test F1, generalization gap (`test - dev`), `is_promoted`, `is_dev_best`, and `cached`.

---

## 3. Human-Runnable Surface

```bash
cd cuad-opt
uv run python scripts/eval_test.py --run-id <active_run_id> --dry-run
uv run python scripts/eval_test.py --run-id <active_run_id>
```
Dry-run displays the exact chronological checkpoint queue (which checkpoints are already cached on World vs. pending evaluation). Running it writes `runs/<run_id>/test_trajectory.json` incrementally and can be re-run safely after any interruption with zero duplicate evals.

---

## 4. Verification Gates

Create `cuad-opt/tests/test_scaling_test_eval.py`:
1. **>200-candidate untruncated selection test:** Construct a mocked `state["candidates"]` with 225 dev candidates (including `baseline-v0` with `promoted=0`, 8 `promoted=1` rows including #215 and #224, and an unpromoted `#1 dev` at #225 with `+0.003` gain) -> verify `baseline-v0` is first, all 8 `promoted=1` rows appear in chronological `ts` order, and #225 is included with `is_promoted=False, is_dev_best=True`.
2. **Idempotent retry test:** Pre-populate `test-baseline-v0` and `test-c1` in mocked `/_admin/state` (`split == "test"`) -> run `eval_test.main()` -> verify ZERO `POST /_admin/eval_split` calls for cached IDs, POSTs only for remaining pending targets, and complete `test_trajectory.json` includes both cached (`cached=True`) and newly scored (`cached=False`) entries in chronological order.
3. **Adaptive budget bump test:** Mock `remaining_usd` starting at `2.5` and dropping by `0.9` per eval (`headroom_usd=1.0`, `bump_step_usd=2.0`) across 5 targets -> assert `bump_budget_usd` is NOT sent on eval #1, IS sent on eval #3 when `remaining_usd` falls below `1.0`, and updates cleanly from each response's `budget`.
4. **Mid-batch crash preservation test:** Mock eval #3 raising `httpx.ReadTimeout` -> verify `runs/<run_id>/test_trajectory.json` already contains valid atomic JSON for evals #1 and #2.
5. **Active `--run-id` mismatch test:** Mock `/_admin/state` returning `run_id="other-run"` while CLI passes `--run-id target-run` -> exits non-zero with zero POST calls.
6. **Hard-cutover schema test:** Loading `test_trajectory.json` via `scaling.schemas.load_test_trajectory` validates `schema_version == 1` and all required fields.

Commands:
```bash
cd cuad-opt
uv run --frozen --extra dev ruff check ..
PYTHONPATH=".:../legion/src" uv run --frozen --extra dev pytest -v tests/test_scaling_test_eval.py
```

---

## 5. Delegated Decisions & Must-Stay-Green

- **Delegated to implementer:** Exact stdout column formatting of the summary table and internal helper decomposition within `scripts/eval_test.py`.
- **Must stay green:** Slice 1 tests (`test_scaling_schemas.py`, `test_scaling_launch.py`, `test_scripts.py`), `ruff check ..`, and zero changes to `services/`.
- **Human feedback that would change this slice:** Whether to drop `test_results.json` completely (this slice writes ONLY `test_trajectory.json` per hard cutover; no legacy `test_results.json` output) or change default `headroom_usd` (\$1.00) / `bump_step_usd` (\$2.00).
