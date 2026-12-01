# Slice 1 — Contracts, Parameterized Specs & Launch/Archive Seams

## 1. Contract Unlocked

Every single-run launch (`scripts/run.py`) and post-run archive (`scripts/archive_run.py`) produces a complete, self-describing, matched-compute run directory (`runs/<run_id>/`) with strict v1 schemas (`run_meta.json`, `legion_run.json`, `legion_events.jsonl`, `events.jsonl`, `export.json`, `pipeline.bundle`) and optional atomic registration in `scaling_manifest.json`.

Fixes five real harness hazards before any live sweep money is spent:
1. Parameterizes `TRIAL_HOURS`, `AGENT_MAX_TURNS`, `RUN_TIMEOUT_S`, `LOOP_UNTIL`, and `BUDGET_USD` so `limits.budget_usd` (not wall clock or Modal's 24h cap) is the binding stop condition across $N \in \{1, 2, 4, 8\}$, using `AGENT_MAX_TURNS:-50` as a per-turn checkpoint stride (`legion/worker/agents.py:604`) for tight budget stops and dense turn-level token timestamps.
2. Auto-selects the solo no-Msgboard spec (`spec-acc-n1.yaml` + `task/agent-acc-n1`) for `N=1` and the peer swarm spec (`spec-no-llm.yaml` + `task/agent-no-llm`) for `N>=2`, deriving `--task-dir` from the chosen spec's `task.path` and skipping Msgboard env/reset when `message_board` is absent.
3. Passes `mode`, `min_delta_f1`, and `world-bot` headers on fresh `/_admin/reset` calls, and pulls authoritative `mode`/`min_delta_f1`/`world_budget_usd` from `/_admin/state` on `--reuse-run`.
4. Replaces naive `.legion/` `startswith(run_id)` matching (`scripts/run.py:48`, which collides `n1` with `n10`) with a single-owner strict timestamp regex + pre-launch directory snapshot in `scaling/launch.py`, copying **both** `run.json` and `events.jsonl`.
5. Guards `archive_run.py` against accidentally overwriting `runs/<run_id>/` when World's active `run_id` differs, and removes hardcoded `"2-hour clock and $5.00"` text from `prompts/team-no-llm.md` and `prompts/team-acc-n1.md`.

---

## 2. API Seam & Module Ownership

### Modified Files
- **`cuad-opt/pyproject.toml` (+ refreshed `cuad-opt/uv.lock`):**
  - Add `[project.optional-dependencies]` entry:
    ```toml
    analysis = ["numpy>=1.26", "matplotlib>=3.9"]
    ```
  - Keep existing `dev = ["pytest>=8", "pytest-asyncio>=0.23", "ruff>=0.8"]` unchanged.
- **`cuad-opt/spec-no-llm.yaml` & `cuad-opt/spec-acc-n1.yaml`:**
  - Parameterize `limits` and `loop.while.until`:
    ```yaml
    limits:
      run_timeout_seconds: ${RUN_TIMEOUT_S:-45000}
      trial_hours: ${TRIAL_HOURS:-16}
      agent_max_turns: ${AGENT_MAX_TURNS:-50}
      budget_usd: ${BUDGET_USD:-4.0}
    loop:
      ...
      while:
        until: ${LOOP_UNTIL:-12h}
    ```
  - Keep `pricing: [0.10, 0.40, 0.015]`, `model: thinkingmachines/inkling-2-mini`, and `spec-acc-n1.yaml` `AGENT_COUNT:-1` (no `message_board`), `spec-no-llm.yaml` `AGENT_COUNT:-4` (with `message_board`).
- **`cuad-opt/prompts/team-no-llm.md` & `cuad-opt/prompts/team-acc-n1.md`:**
  - Replace hardcoded `"within the **2-hour clock** and **$5.00 [shared] World compute budget**"` with neutral wording: *"within your run's compute budget (check `world.get_status()` for live remaining World budget)"*.
  - In `prompts/team-acc-n1.md`, align line 8 with `min_delta_f1` promotion semantics (`world.get_status()` reports `min_delta_f1`) so `N=1` and `N>=2` have symmetric promotion guidance. Leave all toolkit/strategy instructions untouched.

### New Pure-Stdlib Package: `cuad-opt/scaling/`
- **`cuad-opt/scaling/__init__.py`:** Re-exports schema types and exception classes (`SCHEMA_VERSION`, `ScalingSchemaError`, `MissingRunArtifactError`).
- **`cuad-opt/scaling/schemas.py`** *(sole owner of all v1 JSON contracts)*:
  - `SCHEMA_VERSION = 1`
  - Exceptions: `ScalingSchemaError(ValueError)`, `MissingRunArtifactError(FileNotFoundError)`.
  - `REQUIRED_RUN_FILES: tuple[str, ...] = ("run_meta.json", "legion_run.json", "legion_events.jsonl", "events.jsonl", "export.json", "pipeline.bundle", "test_trajectory.json")`
  - Frozen dataclasses with strict `.to_dict()` / `.from_dict(data)` and `load_*()` / `save_*_atomic()` helpers:
    - `RunMeta`: `schema_version`, `run_id`, `backend` (`Literal["modal", "local"]`, default `"modal"`), `agents`, `seed`, `mode`, `min_delta_f1`, `budget_usd`, `world_budget_usd`, `trial_hours`, `agent_max_turns`, `loop_until`, `run_timeout_s`, `spec_path`, `task_dir`, `stop_reason`, `budget_stop`, `legion_run_dir`, `started_at`, `ended_at`, `elapsed_seconds`, `exit_code`, `world_spent_at_exit_usd`, `world_budget_exhausted`.
    - `ManifestRunEntry`: `run_id`, `agents`, `seed`, `path` (optional explicit relative path; defaults to `<runs_dir>/<run_id>`), `notes`.
    - `ScalingManifest`: `schema_version`, `sweep_id`, `model`, `mode`, `min_delta_f1`, `target_budget_usd`, `world_budget_usd`, `runs_dir`, `runs: tuple[ManifestRunEntry, ...]`.
    - `TestTrajectoryPoint` & `TestTrajectory` (frozen dataclass definitions used by Slices 2, 3, and 5; exact fields listed in Slice 2).
- **`cuad-opt/scaling/launch.py`** *(sole owner of launch config, limit checks & `.legion/` copying)*:
  - `MODAL_SANDBOX_MAX_S = 86400`, `DEFAULT_TURN_TIMEOUT_S = 1800`, `MODAL_SETUP_S = 600`.
  - `parse_duration_seconds(expr: str) -> float` (supports `Ns`, `Nm`, `Nh`, matching Legion's `parse_duration`).
  - `resolve_spec_and_task(project_root: Path, *, agents: int, mode: str, spec_arg: str | None, task_dir_arg: str | None) -> tuple[Path, Path, bool]`:
    - When `spec_arg` is omitted: `no_llm_accuracy` + `agents == 1` -> `spec-acc-n1.yaml`; `no_llm_accuracy` + `agents >= 2` -> `spec-no-llm.yaml`; `pareto` -> `spec.yaml`.
    - Reads chosen YAML to detect `has_msgboard = "message_board" in (doc.get("resources") or {})` and default `task_dir = (project_root / doc["task"]["path"]).resolve()` when `task_dir_arg` is omitted.
  - `validate_launch_limits(*, agents: int, budget_usd: float, world_budget_usd: float, loop_until: str, run_timeout_s: int, trial_hours: float, agent_max_turns: int) -> None`:
    - Rejects `agents < 1`, `budget_usd <= 0`, `world_budget_usd <= 0`, `agent_max_turns < 1`.
    - Rejects `run_timeout_s <= parse_duration_seconds(loop_until)` (mirrors `legion/harbor/spec.py:214`).
    - Rejects `trial_hours * 3600 + DEFAULT_TURN_TIMEOUT_S + MODAL_SETUP_S >= MODAL_SANDBOX_MAX_S` (mirrors `legion/harbor/spec.py:236`).
  - `find_legion_run_dir(legion_root: Path, run_id: str, *, before_dirs: set[str] | None = None, explicit_dir: str | None = None) -> Path | None`:
    - Matches strict regex `rf"^{re.escape(run_id)}-\d{{8}}-\d{{6}}(?:-\d+)?$"` (prevents `n1` vs `n10` collision!).
    - Prefers newly created dirs (`name not in before_dirs`) when `before_dirs` is given; picks newest by mtime/name containing `run.json`.
  - `archive_legion_bundle(legion_root: Path, run_id: str, run_out: Path, *, before_dirs: set[str] | None = None, explicit_dir: str | None = None) -> dict[str, Any]`:
    - Copies `run.json` -> `run_out / "legion_run.json"` AND `events.jsonl` -> `run_out / "legion_events.jsonl"` (raising `MissingRunArtifactError` if `run.json` exists without `events.jsonl`).
    - Extracts and returns `{legion_run_dir, stop_reason, budget_stop, started_at, ended_at}` from `legion_run.json`.
- **`cuad-opt/scaling/manifest.py`** *(sole owner of `scaling_manifest.json`)*:
  - `load_manifest(path: Path) -> ScalingManifest` — validates `schema_version == 1`, unique `run_id`, and unique `(agents, seed)`.
  - `resolve_run_dir(manifest: ScalingManifest, entry: ManifestRunEntry, manifest_path: Path) -> Path`.
  - `upsert_manifest_run(path: Path, entry: ManifestRunEntry, *, defaults: dict[str, Any] | None = None) -> ScalingManifest` — creates manifest if missing (using `defaults`), updates entry by `run_id` idempotently, rejects conflicting `(agents, seed)` owned by a different `run_id`, writes atomically via temp file + `os.replace`.
  - `validate_manifest_runs(manifest: ScalingManifest, manifest_path: Path) -> list[Path]` — verifies all 7 `REQUIRED_RUN_FILES` exist for every entry and cross-checks `run_meta.json` (`run_id`, `agents`, `seed`) against the manifest entry.

### Thin CLI Updates
- **`cuad-opt/scripts/run.py`:**
  - Preserve existing monkeypatchable module attributes (`PROJECT_ROOT`, `_load_env`, `httpx`, `subprocess`) and explicit `--spec`/`--task-dir` overrides so existing `tests/test_scripts.py` tests keep passing cleanly.
  - New/updated flags:
    - `--agents` (int, default `4`)
    - `--seed` (int, default `1`)
    - `--mode` (`no_llm_accuracy | accuracy | pareto`, default `no_llm_accuracy`)
    - `--min-delta-f1` (float, default `0.005`)
    - `--agent-budget` (float, default `4.0`)
    - `--world-budget` (float, default `15.0`)
    - `--loop-until` (str, default `12h`)
    - `--timeout` (int, default `45000`)
    - `--trial-hours` (float, default `16.0`)
    - `--agent-max-turns` (int, default `50`)
    - `--spec` (optional; auto-selected via `resolve_spec_and_task` when omitted)
    - `--task-dir` (optional; derived from chosen spec's `task.path` when omitted)
    - `--manifest` (optional `Path` to `scaling_manifest.json` to upsert on completion)
  - Pre-launch: calls `validate_launch_limits(...)` BEFORE any network call or bundle build.
  - Env checks: only require `MSGBOARD_URL`/`MSGBOARD_OPERATOR_TOKEN` (and reset Msgboard + provision `world-bot`) when `has_msgboard` is `True`.
  - Fresh reset (`not --reuse-run`): passes `mode`, `min_delta_f1`, `budget_cap_usd` and `bot_headers` (if `has_msgboard`) to `POST /_admin/reset`.
  - Reuse run (`--reuse-run`): calls `GET /_admin/state`, verifies `state["run_id"] == reuse_run`, and populates authoritative `mode`, `min_delta_f1`, and `world_budget_usd` for `RunMeta`.
  - Snapshots `.legion/` dirs before launching `legion.controller.localrun`, passes `TRIAL_HOURS`, `AGENT_MAX_TURNS`, `RUN_TIMEOUT_S`, `LOOP_UNTIL`, `BUDGET_USD`, `AGENT_COUNT`, `RUN_NAME` in `legion_env`.
  - Post-run: archives World export, calls `scaling.launch.archive_legion_bundle(...)`, reads World spend summary from exported `export.json` (`world_spent_at_exit_usd`, `world_budget_exhausted`), writes `RunMeta` to `runs/<run_id>/run_meta.json`, and calls `upsert_manifest_run` if `--manifest` was provided.
  - Remove old `_copy_legion_run_json` helper (replaced by `scaling.launch.archive_legion_bundle`).
- **`cuad-opt/scripts/archive_run.py`:**
  - Add `--force` (default `False`) and `--skip-msgboard` (default `False`).
  - Fetch `GET /_admin/state` first and refuse to export if `state["run_id"] != args.run_id` unless `--force` is passed (prevents accidental cross-run overwrite!).
  - Call `scaling.launch.archive_legion_bundle(...)` (using existing `run_meta.json["legion_run_dir"]` if present) so `legion_run.json` and `legion_events.jsonl` are always archived together.
  - Reconcile/refresh `run_meta.json` (`stop_reason`, `budget_stop`, `legion_run_dir`, `started_at`, `ended_at`, `mode`, `min_delta_f1`, `world_spent_at_exit_usd`, `world_budget_exhausted`) if `run_meta.json` already exists, preserving `seed`/`agents`/`budget_usd`.
  - Automatically skip Msgboard export when `run_meta.json["agents"] == 1` or `--skip-msgboard`.

---

## 3. Human-Runnable Surface

```bash
cd cuad-opt
uv run python scripts/run.py --agents 1 --seed 1 --dry-run
uv run python scripts/run.py --agents 4 --seed 1 --dry-run
```
Both dry-runs print the resolved spec (`spec-acc-n1.yaml` vs `spec-no-llm.yaml`), derived task dir, validated limit env vars (`TRIAL_HOURS=16`, `AGENT_MAX_TURNS=50`, `LOOP_UNTIL=12h`, `RUN_TIMEOUT_S=45000`, `BUDGET_USD=4.0`), and exact `legion.controller.localrun` command without hitting Modal or Msgboard.

---

## 4. Verification Gates

Create `cuad-opt/tests/test_scaling_schemas.py` and `cuad-opt/tests/test_scaling_launch.py`, and update `cuad-opt/tests/test_scripts.py`:
1. **Real Legion spec validation:** Load both `spec-acc-n1.yaml` and `spec-no-llm.yaml` through `legion.harbor.spec.Spec.load()` (or `legion.ops.harbor_spec`) across $N \in \{1, 2, 4, 8\}$ with default and custom env vars — verify `Spec.checks()` passes, numeric env vars coerce cleanly to `int`/`float`, and `spec-acc-n1.yaml` has no `message_board` resource.
2. **Limit guardrail tests:** `validate_launch_limits` rejects `trial_hours=24`, `run_timeout_s <= loop_until`, `agents=0`, and `agent_max_turns=0` before any HTTP call.
3. **Auto-selection & reset tests:** `scripts/run.py` with `--agents 1` selects `spec-acc-n1.yaml` + `task/agent-acc-n1` and skips Msgboard env/reset; `--agents 4` selects `spec-no-llm.yaml` + `task/agent-no-llm` and sends `mode`, `min_delta_f1`, and `world-bot` headers on fresh `/_admin/reset`.
4. **`.legion/` prefix collision & artifact copy tests:** Given `.legion/cuad-n1-s10-20261201-010000` and `.legion/cuad-n1-s1-20261201-005000`, `archive_legion_bundle(..., "cuad-n1-s1", ...)` picks ONLY `cuad-n1-s1-...`, copies BOTH `legion_run.json` and `legion_events.jsonl`, and fails loudly if `events.jsonl` is missing.
5. **Active-`run_id` guard in `archive_run.py`:** Refuses non-matching active World `run_id` with non-zero exit unless `--force` is passed.
6. **Manifest tests:** Atomic upsert creates and updates `scaling_manifest.json`, rejects duplicate `(agents, seed)` under a different `run_id`, and `validate_manifest_runs` raises `MissingRunArtifactError` if any of the 7 required files is absent.
7. **Import-isolation guard:** Importing `scaling.schemas`, `scaling.launch`, `scaling.manifest` with `numpy`/`matplotlib` blocked succeeds with zero third-party plotting imports.

Commands:
```bash
cd cuad-opt
uv run --frozen --extra dev ruff check ..
PYTHONPATH=".:../legion/src" uv run --frozen --extra dev pytest -v tests/test_scaling_schemas.py tests/test_scaling_launch.py tests/test_scripts.py
```

---

## 5. Delegated Decisions & Must-Stay-Green

- **Delegated to implementer:** Exact formatting of `--dry-run` stdout summary, helper function names internal to `scaling/launch.py`, and exact error message wording (as long as the missing file or violated limit is named clearly).
- **Must stay green:** All existing tests in `tests/test_scripts.py`, `tests/test_world.py`, `tests/test_modal_app.py`, `tests/test_scorer.py`, `tests/test_msgboard_app.py`; `ruff check ..`; `uv.lock` synchronized with `pyproject.toml` so `uv run --frozen` passes.
- **Human feedback that would change this slice:** Changing default `AGENT_MAX_TURNS` (50) or `BUDGET_USD` (\$4.00) / `world_budget_usd` (\$15.00) defaults, or adding a Pareto-mode sweep profile.
