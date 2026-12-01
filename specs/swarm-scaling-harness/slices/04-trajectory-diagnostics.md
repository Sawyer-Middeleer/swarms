# Slice 4 — Offline Trajectory Diagnostics (Cross-Agent Lineage & EvoTrace Cycling)

## 1. Contract Unlocked

`scaling/diagnostics.py` computes two zero-extra-run, post-hoc structural diagnostics over each archived run's `export.json` + `pipeline.bundle`:

1. **Dual-channel cross-agent lineage (`SwarmWorld` / `SwarmRSI` metric):** Measures the fraction of promoted commits that genuinely synthesize contributions from $\ge 2$ distinct coding agents across:
   - **Git commit ancestry** (`git_cross_agent_rate` and `direct_handoff_rate`),
   - **Shared trained-artifact composition** (`artifact_cross_agent_rate` — e.g. Agent B ensembling a LightGBM/DeBERTa artifact trained by Agent A), and
   - **Combined lineage** (`combined_cross_agent_rate`: `len(git_ancestor_agents | referenced_artifact_authors) >= 2`).
   Guaranteed `0.0` for solo `N=1` runs.
2. **Causal-DAG & linear-`main` code-cycling (`EvoTrace` metric, `arXiv:2605.20086`):** Measures line re-introduction rate (`reintroduced_lines / total_added_lines`) and exact git tree-revisit rate across:
   - **Causal `parent -> child` DAG ancestor paths** across all `split == "dev"` commits (immune to false $O(N)$ cycling when parallel agents alternate commits from different branches!), and
   - **Linear promoted `main` sequence** (captures swarm-level oscillation on `main`).

---

## 2. API Seam & Module Ownership

### New Pure-Stdlib Module: `cuad-opt/scaling/diagnostics.py`

Split cleanly into **pure computational functions** (unit-testable with zero subprocess/git calls) and a **thin read-only git-bundle adapter** (cloning `pipeline.bundle` into a `TemporaryDirectory` bare repo with Windows-safe readonly cleanup):

#### Data Structures (Frozen Dataclasses)
- `CandidateLineageDetail`:
  - `candidate_id: str`, `agent: str`, `parent_id: str`, `commit_sha: str`
  - `git_ancestor_agents: tuple[str, ...]` (distinct non-baseline agents along ancestry including self)
  - `referenced_artifacts: tuple[str, ...]`, `artifact_authors: tuple[str, ...]`
  - `is_direct_handoff: bool` (immediate non-baseline parent authored by a different agent)
  - `is_git_cross_agent: bool` (`len(git_ancestor_agents) >= 2`)
  - `is_artifact_cross_agent: bool` (references $\ge 1$ artifact whose author `!= agent`)
  - `is_combined_cross_agent: bool` (`len(set(git_ancestor_agents) | set(artifact_authors)) >= 2`)
- `LineageMetrics`:
  - `promoted_count: int`
  - `direct_handoff_rate: float`
  - `git_cross_agent_rate: float`
  - `artifact_cross_agent_rate: float`
  - `combined_cross_agent_rate: float`
  - `total_artifacts_trained: int`, `cross_agent_artifact_reuse_count: int`, `cross_agent_artifact_reuse_rate: float`
  - `details: tuple[CandidateLineageDetail, ...]`
- `CommitDiffLines`:
  - `candidate_id: str`, `parent_id: str`, `commit_sha: str`, `tree_sha: str`, `agent: str`, `promoted: bool`
  - `added_lines: tuple[tuple[str, str], ...]` (`(rel_path, normalized_line)`)
  - `deleted_lines: tuple[tuple[str, str], ...]` (`(rel_path, normalized_line)`)
- `CodeCyclingScopeMetrics`:
  - `scope: Literal["causal_dag_dev", "linear_promoted_main"]`
  - `commits_analyzed: int`
  - `total_added_lines: int`, `total_deleted_lines: int`, `reintroduced_lines: int`
  - `line_reintroduction_rate: float` (`reintroduced_lines / total_added_lines`, `0.0` if `total_added_lines == 0`)
  - `cycling_commit_count: int`, `cycling_commit_rate: float`
  - `tree_revisit_count: int`, `tree_revisit_rate: float`
- `RunDiagnostics`:
  - `schema_version: int = 1`, `run_id: str`, `agents: int`, `seed: int`
  - `lineage: LineageMetrics`
  - `causal_dag_cycling: CodeCyclingScopeMetrics`
  - `promoted_main_cycling: CodeCyclingScopeMetrics`
  - `to_dict() -> dict[str, Any]`

#### Public Functions
- `normalize_code_line(line: str) -> str | None`:
  - Strips leading/trailing whitespace; returns `None` for empty lines and pure Python comment lines (`stripped.startswith("#")`).
- `find_referenced_artifacts(python_sources: Mapping[str, str], artifact_names: Iterable[str]) -> tuple[str, ...]`:
  - Scans `.py` file contents for exact identifier/string boundary matches of each known `artifact_name` from `export.json["artifacts"]` (using `(?<![A-Za-z0-9_-])` / `(?![A-Za-z0-9_-])` boundaries so `lgbm-v1` never falsely matches `lgbm-v10`).
- `compute_lineage_metrics(candidates: Sequence[dict[str, Any]], artifacts: Sequence[dict[str, Any]], commit_artifact_refs: Mapping[str, Sequence[str]]) -> LineageMetrics`:
  - Operates on `split == "dev" and int(promoted) == 1` candidates (excluding `baseline-*` and `agent == "baseline"`).
  - Walks `parent_id` chain in `candidates` (resolving `"main"` to the latest promoted candidate prior to `cand["ts"]`, or falling back to git parent mapping passed by the bundle adapter) to compute `git_ancestor_agents` (excluding `"baseline"` and `"operator"`).
  - Joins `commit_artifact_refs[commit_sha]` with `artifacts` (`artifact_name -> agent`) to compute `artifact_authors`, `is_artifact_cross_agent`, `is_combined_cross_agent`, and artifact reuse rates.
- `compute_causal_dag_cycling(commits: Sequence[CommitDiffLines], parent_map: Mapping[str, str | None]) -> CodeCyclingScopeMetrics`:
  - For each dev commit `c`, computes `ancestor_deleted_set` as the union of `deleted_lines` strictly along `c`'s causal ancestor chain in `parent_map` (NOT unrelated sibling branches!).
  - Counts every `(path, line)` in `c.added_lines` present in `ancestor_deleted_set` as a re-introduced line; counts `tree_revisit` if `c.tree_sha` equals the `tree_sha` of any strict ancestor of `c`.
- `compute_linear_main_cycling(promoted_commits: Sequence[CommitDiffLines]) -> CodeCyclingScopeMetrics`:
  - Walks chronological `promoted == 1` commits on `main`, maintaining cumulative `previously_deleted` and `seen_trees`; scores each commit's `added_lines` against `previously_deleted` BEFORE updating `previously_deleted` with the commit's `deleted_lines`.
- `extract_bundle_facts(bundle_path: Path, dev_candidates: Sequence[dict[str, Any]], artifact_names: Sequence[str]) -> tuple[list[CommitDiffLines], dict[str, str | None], dict[str, tuple[str, ...]]]`:
  - Clones `bundle_path` via `git clone --bare` into a `tempfile.TemporaryDirectory` (with Windows-safe `chmod(0o700)` cleanup on exit, mirroring `services/world.py:_rmtree_force`).
  - For each dev candidate `commit_sha`: reads first git parent (`git rev-list --parents -n 1 <sha>`), `tree_sha` (`git rev-parse <sha>^{tree}`), `git diff --unified=0 <parent_sha> <sha> -- *.py` (parsed into normalized added/deleted `(path, line)` pairs), and Python file contents (`git ls-tree -r --name-only <sha>` + `git show`) for `find_referenced_artifacts`.
- `analyze_run_diagnostics(run_dir: Path) -> RunDiagnostics`:
  - Validates `run_meta.json`, `export.json`, `pipeline.bundle` exist (hard cutover -> `MissingRunArtifactError`).
  - Runs `extract_bundle_facts`, `compute_lineage_metrics`, `compute_causal_dag_cycling`, and `compute_linear_main_cycling`.

---

## 3. Human-Runnable Surface

```bash
cd cuad-opt
PYTHONPATH=".:../legion/src" uv run --frozen --extra dev pytest -v tests/test_scaling_diagnostics.py
```
And invoked automatically per run by Slice 5's `scripts/analyze_scaling.py`, printing cross-agent lineage and code-cycling rates across $N \in \{1, 2, 4, 8\}$.

---

## 4. Verification Gates

Create `cuad-opt/tests/test_scaling_diagnostics.py`:
1. **Parallel-branch anti-artifact test (CRITICAL):** Build a synthetic git bundle where Agent A commits `c1` off `main` (adds line X, deletes line Y) and Agent B independently commits `c2` off `main` (adds line Y, deletes line X), alternating back and forth -> assert `causal_dag_cycling.line_reintroduction_rate == 0.0` (proving zero false $O(N)$ parallel-branch cycling!).
2. **True cycling & tree-revisit test:** Along a single causal chain `baseline -> c1 (add L1) -> c2 (delete L1) -> c3 (re-add L1 + new L2)` -> assert `reintroduced_lines == 1`, `total_added_lines == 3`, `line_reintroduction_rate == 1/3`, and `tree_revisit_count == 1` when `c3` reverts cleanly to `c1`'s tree.
3. **Dual-channel lineage test:** Real temp `git bundle` with 3 commits:
   - `c1` (agent `a1`, parent `baseline`): `is_git_cross_agent=False`, `is_combined_cross_agent=False`.
   - `c2` (agent `a1`, parent `c1`, references artifact `lgbm-v2` trained by `a2`): `is_git_cross_agent=False`, `is_artifact_cross_agent=True`, `is_combined_cross_agent=True`.
   - `c3` (agent `a2`, parent `c2`): `is_direct_handoff=True`, `is_git_cross_agent=True`, `is_combined_cross_agent=True`.
   Assert exact rates: `git_cross_agent_rate == 1/3`, `artifact_cross_agent_rate == 1/3`, `combined_cross_agent_rate == 2/3`.
4. **Artifact name boundary test:** `lgbm-v1` does NOT match `lgbm-v10` in source code.
5. **Solo `N=1` invariant test:** Single-agent bundle yields `0.0` across all cross-agent lineage rates.
6. **Hard-cutover & Windows cleanup test:** Missing `pipeline.bundle` raises `MissingRunArtifactError`; temp git dir cleans up cleanly on Windows.
7. **Import-isolation guard:** Passes with `numpy` and `matplotlib` blocked.

Commands:
```bash
cd cuad-opt
uv run --frozen --extra dev ruff check ..
PYTHONPATH=".:../legion/src" uv run --frozen --extra dev pytest -v tests/test_scaling_diagnostics.py
```

---

## 5. Delegated Decisions & Must-Stay-Green

- **Delegated to implementer:** Unified-diff hunk parsing implementation details and git CLI invocation helper structure.
- **Must stay green:** Slices 1–3 tests, `ruff check ..`, zero changes to `services/` or `legion/`.
- **Human feedback that would change this slice:** Whether to include non-`.py` files (e.g. `.json`/`.yaml` configs) in code-cycling diffs (default is `*.py` only to focus on pipeline code).
