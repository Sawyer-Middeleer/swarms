# Slice 3 — Turn-Level Token, Cost & World-Spend Timeline Builder

## 1. Contract Unlocked

`scaling/timeline.py` deterministically converts a single archived run directory (`runs/<run_id>/`) into a verified `RunTimeline` aligning every World optimization event (`evaluate` on `dev`/`smoke`, `train_artifact`) and every hidden-test checkpoint (`test_trajectory.json`) to exact cumulative:

- `agent_input_tokens`
- `agent_output_tokens`
- `agent_cached_tokens` (`cache_read`)
- `agent_cache_write_tokens` (`cache_write`)
- `agent_total_tokens` (`input + output + cache_read + cache_write` — never double-counting `reasoning`)
- `agent_usd`
- `world_usd` (from `spend_ledger`, excluding post-run `split == "test"` evaluations)
- `total_usd` (`agent_usd + world_usd`)
- `wall_seconds` (anchored strictly at `legion_run.json["started_at"]`)
- `current_main_test_f1` (unbiased right-continuous incumbent hidden-test F1 — never `cummax(test_f1)`)

Eliminates five silent accounting hazards:
1. Replicates `legion/controller/health.py` and `prices.py` exact accounting (camelCase/snake_case normalization, `cache_write = input`, `reasoning` inside `output`, `price_for` lookup order, EOF flush for killed-at-shutdown turns), verified by a direct CI parity test against vendored `legion`.
2. Checksums reconstructed tokens and USD against `legion_run.json["totals"]` (including `removed_agents`) and fails loudly on mismatch when `strict=True`.
3. Linearly prorates an active turn's authoritative tokens/USD across `[turn_started_ts, turn_ended_ts]` when a World event occurs mid-turn, preventing the `T = 0` collapse caused by Pi emitting turn usage only at turn end (`legion/harbor/agent.py:242-260`).
4. Computes `world_usd` from `export.json["spend_ledger"]` (capturing failed GPU training jobs & smoke evals absent from `events.jsonl`) while strictly excluding post-run `split == "test"` / `test-*` rows.
5. Enforces hard cutover: missing any required run artifact (`run_meta.json`, `legion_run.json`, `legion_events.jsonl`, `events.jsonl`, `export.json`, `test_trajectory.json`) raises `MissingRunArtifactError` immediately — zero legacy shims.

---

## 2. API Seam & Module Ownership

### New Pure-Stdlib Module: `cuad-opt/scaling/timeline.py`

#### Data Structures (Frozen Dataclasses)
- `TokenCounts(input: int = 0, output: int = 0, cache_read: int = 0, cache_write: int = 0, reasoning: int = 0)`
  - Property `total_tokens -> int`: returns `self.input + self.output + self.cache_read + self.cache_write` (`reasoning` is already included in `output` per `legion/controller/prices.py:8-9`).
- `ModelPrice(input: float, output: float, cache_read: float, cache_write: float)`
- `TurnSpendSegment`:
  - `agent: str`, `model: str`, `start_ts: float`, `end_ts: float`, `tokens: TokenCounts`, `usd: float`, `source: Literal["turn_total", "message_fallback", "eof_flush"]`
- `TimelineIntegrity`:
  - `checksum_ok: bool`
  - `parsed_tokens: TokenCounts`, `reported_tokens: TokenCounts`, `token_delta: TokenCounts`
  - `parsed_agent_usd: float`, `reported_agent_usd: float`, `usd_delta: float`
  - `budget_overshoot_ratio: float` (`parsed_agent_usd / run_meta.budget_usd`)
  - `cache_read_share: float` (`cache_read / max(1, total_tokens)`)
  - `world_budget_utilization: float` (`final_opt_world_usd / run_meta.world_budget_usd`)
  - `attribution_mode: Literal["subturn_linear", "discrete_turn_end"]`
  - `clock_skew_warning: str | None` (flags if any World optimization event precedes `legion_run["started_at"] - 30s` or trails `ended_at + 60s`)
  - `warnings: tuple[str, ...]`
- `AlignedEvent`:
  - `ts: str`, `ts_epoch: float`, `wall_seconds: float` (`max(0.0, ts_epoch - t0_epoch)`)
  - `kind: Literal["baseline", "evaluate", "train_artifact"]`
  - `split: str` (`"dev"`, `"smoke"`, or `""` for `train_artifact`)
  - `candidate_id: str | None`, `artifact_name: str | None`, `agent: str`
  - `is_baseline: bool`, `is_promoted: bool`, `is_dev_best: bool`
  - `dev_combined_f1: float | None`, `test_combined_f1: float | None`
  - `running_best_dev_f1: float`
  - `current_main_test_f1: float` (incumbent `main` hidden-test F1 — advances ONLY on `is_baseline` or `is_promoted` checkpoints, NEVER `cummax`!)
  - `best_seen_test_f1: float` (secondary diagnostic only)
  - `agent_input_tokens: int`, `agent_output_tokens: int`, `agent_cached_tokens: int`, `agent_cache_write_tokens: int`, `agent_total_tokens: int`
  - `agent_usd: float`, `world_usd: float`, `total_usd: float`
- `RunTimeline`:
  - `schema_version: int = 1`
  - `run_meta: RunMeta`, `t0_ts: str`
  - `integrity: TimelineIntegrity`
  - `turn_segments: tuple[TurnSpendSegment, ...]`
  - `events: tuple[AlignedEvent, ...]` (always starts with baseline anchor at `wall_seconds=0.0, agent_*=0, world_usd=0.0`)
  - `final_agent_tokens: int`, `final_agent_usd: float`, `final_world_usd: float`, `final_total_usd: float`, `final_wall_seconds: float`
  - `to_dict() -> dict[str, Any]`

#### Public Functions
- `extract_price_tables(legion_run: dict[str, Any]) -> tuple[dict[str, dict[str, ModelPrice]], dict[str, str]]`:
  - Builds per-type price tables from `legion_run["spec"]["types"][t]` (`resolved_model.pricing` or `pricing`, `[input, output, cached]` -> `cache_write = input`), plus `agent_name -> agent_type` map from `legion_run["agents"]` and `legion_run["removed_agents"]`.
  - Default fallback price matches `legion/controller/prices.py:39` (`ModelPrice(15.0, 75.0, 1.5, 18.75)`).
- `price_for_model(model: str, table: dict[str, ModelPrice]) -> ModelPrice`:
  - Replicates `legion/controller/prices.py:54-65` exact lookup order: exact match -> substring after first `/` -> longest key prefixing either -> `"default"`.
- `parse_legion_turn_segments(legion_events_path: Path, legion_run: dict[str, Any]) -> tuple[list[TurnSpendSegment], TimelineIntegrity]`:
  - Tracks per-agent `_turn_start_ts[agent]` (updated on `turn_started`) and `_held_usage[agent][model]` (accumulated on `message` with `role == "assistant"` and dict `usage`, supporting both snake_case `cache_read`/`cache_write` and Pi camelCase `cacheRead`/`cacheWrite`).
  - On `turn_ended` or `turn_interrupted`: pops `_held_usage[agent]` and `_turn_start_ts[agent]`; reads `data.data.tokens[model]`; if any model has non-zero counts, uses turn totals (`source="turn_total"`), else falls back to popped `_held_usage` (`source="message_fallback"`). Emits one `TurnSpendSegment` per model with `start_ts = turn_start_ts or event_ts`, `end_ts = event_ts`.
  - On `turn_started` or `type.startswith("session_")`: flushes any orphaned `_held_usage[agent]` at `event_ts`.
  - At EOF: flushes any remaining `_held_usage[agent]` (`source="eof_flush"`) so turns killed during `grace` shutdown are never silently dropped.
  - Computes checksum against `legion_run["totals"]["tokens"]` + `removed_agents[*]["tokens"]` and `legion_run["totals"]["cost_usd"]`.
- `cumulative_agent_spend_at(segments: Sequence[TurnSpendSegment], ts_epoch: float, *, prorate_subturn: bool = True) -> tuple[TokenCounts, float]`:
  - For each segment:
    - `end_ts <= ts_epoch`: weight `1.0`.
    - `start_ts >= ts_epoch`: weight `0.0`.
    - `start_ts < ts_epoch < end_ts`: if `prorate_subturn` and `end_ts > start_ts`, weight `(ts_epoch - start_ts) / (end_ts - start_ts)` (integer tokens via `round()`, exact float USD), else `0.0`.
  - Guarantees exact discrete match at every `end_ts` and monotonically non-decreasing cumulative tokens/USD across all `ts_epoch`.
- `build_run_timeline(run_dir: Path, *, strict_checksum: bool = True, usd_tol_abs: float = 0.02, usd_tol_rel: float = 0.01, prorate_subturn: bool = True) -> RunTimeline`:
  - Validates presence of `run_meta.json`, `legion_run.json`, `legion_events.jsonl`, `events.jsonl`, `export.json`, `test_trajectory.json` (hard cutover -> `MissingRunArtifactError`).
  - Parses Legion segments and checks checksum (raises `TimelineIntegrityError(ValueError)` if `strict_checksum=True` and `not integrity.checksum_ok`).
  - Filters `export.json["spend_ledger"]` to exclude all rows whose `eval_id` matches a `split == "test"` candidate in `export.json["candidates"]` or starts with `"test-"`.
  - Joins `events.jsonl` (`evaluate` where `split != "test"`, plus `train_artifact`) with `test_trajectory.json` by `dev_candidate_id`.
  - Anchors `t0_epoch = parse_ts(legion_run["started_at"])`. Prepends baseline anchor (`baseline-v0`) at `wall_seconds = 0.0`, `agent_* = 0`, `world_usd = 0.0`, `current_main_test_f1 = baseline.test_combined_f1`.
  - For every event in chronological `ts` order, computes cumulative agent tokens/USD via `cumulative_agent_spend_at`, cumulative `world_usd` from filtered `spend_ledger` (`row.ts <= event.ts`), and updates `current_main_test_f1` ONLY when `is_baseline` or `is_promoted` (preserving exact incumbent `main` score even if a late promotion overfits and drops on hidden test!).

---

## 3. Human-Runnable Surface

```bash
cd cuad-opt
PYTHONPATH=".:../legion/src" uv run --frozen --extra dev pytest -v tests/test_scaling_timeline.py
```
And on any real archived run directory `runs/<run_id>/`, a 3-line Python snippet (and later Slice 5's `scripts/analyze_scaling.py`) prints the full checksum audit, overshoot ratio, cache-read share, and aligned `(wall_seconds, agent_total_tokens, total_usd, current_main_test_f1)` trajectory.

---

## 4. Verification Gates

Create `cuad-opt/tests/test_scaling_timeline.py`:
1. **Direct CI parity test against vendored `legion`:** Construct a realistic multi-agent event stream containing:
   - normal `turn_ended` with snake_case `cache_read`/`cache_write`/`reasoning`
   - empty `turn_ended` falling back to assistant `message.usage` with Pi camelCase `cacheRead`/`cacheWrite`
   - `turn_interrupted` with partial tokens
   - orphaned assistant `message` flushed by a subsequent `turn_started`
   - provider-prefixed model ID (`openrouter/thinkingmachines/inkling-2-mini`) matched against pinned `[0.10, 0.40, 0.015]` pricing
   Feed this exact stream through BOTH `legion.controller.health.Health` + `legion.controller.prices.cost_usd` AND `scaling.timeline.parse_legion_turn_segments` — assert **exact token-for-token and USD-for-USD equality**.
2. **EOF flush & no-double-count tests:** Verify killed-at-EOF assistant `message.usage` is flushed; verify `reasoning` tokens are NOT double-counted in `agent_total_tokens` or `agent_usd`; verify `cache_write` is billed at `input` price (`0.10/1M`), not `cache_read` (`0.015/1M`).
3. **Sub-turn proration test:** Agent runs one 10-minute turn spending 100k tokens and submits two `dev` evals at `t=3m` and `t=7m` -> assert eval #1 aligns to ~30k tokens, eval #2 aligns to ~70k tokens, and at `t=10m` total equals exactly 100k tokens (no `T = 0` collapse!).
4. **`spend_ledger` & `test-*` exclusion test:** Fixture with a failed `gpu_train` row in `spend_ledger` (no `train_artifact` in `events.jsonl`) AND post-run `test-baseline-v0` / `test-c1` rows in `spend_ledger` -> assert failed `gpu_train` IS included in `world_usd` while `test-*` spend is strictly excluded.
5. **No hidden-test peeking test:** Promoted candidate `c1` scores `test_f1 = 0.70`, later promoted `c2` overfits `dev` and scores `test_f1 = 0.67` -> assert `current_main_test_f1` drops from `0.70` to `0.67` (NOT `0.70`!), while `best_seen_test_f1` separately records `0.70`.
6. **Checksum & hard-cutover failure tests:** Tampered `legion_run.json` totals raise `TimelineIntegrityError` when `strict_checksum=True`; deleting `legion_events.jsonl`, `run_meta.json`, or `test_trajectory.json` raises `MissingRunArtifactError`.
7. **Import-isolation guard:** Passes with `numpy` and `matplotlib` blocked.

Commands:
```bash
cd cuad-opt
uv run --frozen --extra dev ruff check ..
PYTHONPATH=".:../legion/src" uv run --frozen --extra dev pytest -v tests/test_scaling_timeline.py
```

---

## 5. Delegated Decisions & Must-Stay-Green

- **Delegated to implementer:** Internal data structures for merge-scanning `spend_ledger` and `TurnSpendSegment`s, and timestamp parsing helper naming.
- **Must stay green:** Slices 1–2 tests, `ruff check ..`, zero changes to `services/` or `legion/`.
- **Human feedback that would change this slice:** Changing default checksum tolerance (`max($0.02, 1%)`) or toggling sub-turn linear proration vs. discrete turn-end alignment as the default.
