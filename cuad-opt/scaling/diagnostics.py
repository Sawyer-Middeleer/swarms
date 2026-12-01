"""Offline trajectory diagnostics: dual-channel cross-agent lineage & EvoTrace code cycling.

Computes:
  1. Cross-agent lineage across promoted commits combining BOTH git commit ancestry
     and shared trained-artifact references (`SwarmWorld` / `SwarmRSI` framing).
  2. EvoTrace line re-introduction & tree-revisit rates (`arXiv:2605.20086`) along BOTH
     causal `parent -> child` DAG ancestor paths (immune to parallel-branch alternation)
     and the linear promoted `main` sequence.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from scaling.schemas import (
    SCHEMA_VERSION,
    assert_required_run_files,
    load_json_object,
    load_run_meta,
)

DIAGNOSTICS_REQUIRED_FILES: tuple[str, ...] = (
    "run_meta.json",
    "export.json",
    "pipeline.bundle",
)

_NON_CODING_AGENTS = frozenset({"", "baseline", "operator", "test-eval", "unknown"})


def _rmtree_force(path: Path) -> None:
    if not path.exists():
        return

    def _onexc(func: Any, p: str, _exc: BaseException) -> None:
        os.chmod(p, 0o700)
        func(p)

    shutil.rmtree(path, onexc=_onexc)


@dataclass(frozen=True)
class CandidateLineageDetail:
    """Per-promoted-candidate dual-channel lineage breakdown."""

    candidate_id: str
    agent: str
    parent_id: str
    commit_sha: str
    git_ancestor_agents: tuple[str, ...]
    referenced_artifacts: tuple[str, ...]
    artifact_authors: tuple[str, ...]
    is_direct_handoff: bool
    is_git_cross_agent: bool
    is_artifact_cross_agent: bool
    is_combined_cross_agent: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LineageMetrics:
    """Aggregated dual-channel cross-agent lineage metrics for one run."""

    promoted_count: int
    direct_handoff_rate: float
    git_cross_agent_rate: float
    artifact_cross_agent_rate: float
    combined_cross_agent_rate: float
    total_artifacts_trained: int
    cross_agent_artifact_reuse_count: int
    cross_agent_artifact_reuse_rate: float
    details: tuple[CandidateLineageDetail, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "promoted_count": self.promoted_count,
            "direct_handoff_rate": self.direct_handoff_rate,
            "git_cross_agent_rate": self.git_cross_agent_rate,
            "artifact_cross_agent_rate": self.artifact_cross_agent_rate,
            "combined_cross_agent_rate": self.combined_cross_agent_rate,
            "total_artifacts_trained": self.total_artifacts_trained,
            "cross_agent_artifact_reuse_count": self.cross_agent_artifact_reuse_count,
            "cross_agent_artifact_reuse_rate": self.cross_agent_artifact_reuse_rate,
            "details": [d.to_dict() for d in self.details],
        }


@dataclass(frozen=True)
class CommitDiffLines:
    """Normalized Python diff additions/deletions and git tree hash for one dev candidate."""

    candidate_id: str
    parent_id: str
    commit_sha: str
    tree_sha: str
    agent: str
    promoted: bool
    added_lines: tuple[tuple[str, str], ...]
    deleted_lines: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class CodeCyclingScopeMetrics:
    """EvoTrace code-cycling metrics for one lineage scope (`causal_dag_dev` or `linear_promoted_main`)."""

    scope: Literal["causal_dag_dev", "linear_promoted_main"]
    commits_analyzed: int
    total_added_lines: int
    total_deleted_lines: int
    reintroduced_lines: int
    line_reintroduction_rate: float
    cycling_commit_count: int
    cycling_commit_rate: float
    tree_revisit_count: int
    tree_revisit_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RunDiagnostics:
    """Complete offline structural diagnostics for one archived run."""

    run_id: str
    agents: int
    seed: int
    lineage: LineageMetrics
    causal_dag_cycling: CodeCyclingScopeMetrics
    promoted_main_cycling: CodeCyclingScopeMetrics
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "agents": self.agents,
            "seed": self.seed,
            "lineage": self.lineage.to_dict(),
            "causal_dag_cycling": self.causal_dag_cycling.to_dict(),
            "promoted_main_cycling": self.promoted_main_cycling.to_dict(),
        }


def normalize_code_line(line: str) -> str | None:
    """Normalize a Python source line; return `None` for blank or pure-comment lines."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    return stripped


def find_referenced_artifacts(
    python_sources: Mapping[str, str],
    artifact_names: Iterable[str],
) -> tuple[str, ...]:
    """Find known `artifact_names` referenced in Python source texts using identifier boundaries."""
    names = sorted({str(n).strip() for n in artifact_names if str(n).strip()})
    if not names or not python_sources:
        return ()
    combined_text = "\n".join(python_sources.values())
    found: list[str] = []
    for name in names:
        pat = re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(name)}(?![A-Za-z0-9_-])")
        if pat.search(combined_text):
            found.append(name)
    return tuple(found)


def _is_coding_agent(name: str) -> bool:
    return bool(name) and name not in _NON_CODING_AGENTS


def compute_lineage_metrics(
    candidates: Sequence[Mapping[str, Any]],
    artifacts: Sequence[Mapping[str, Any]],
    commit_artifact_refs: Mapping[str, Sequence[str]],
    *,
    git_parent_sha_map: Mapping[str, str | None] | None = None,
) -> LineageMetrics:
    """Compute dual-channel cross-agent lineage metrics across promoted dev candidates."""
    dev_cands = sorted(
        (c for c in candidates if c.get("split") == "dev"),
        key=lambda c: (str(c.get("ts") or ""), str(c.get("candidate_id") or "")),
    )
    by_cid = {str(c["candidate_id"]): c for c in dev_cands if c.get("candidate_id")}
    by_sha = {str(c["commit_sha"]): c for c in dev_cands if c.get("commit_sha")}
    art_author = {
        str(a["artifact_name"]): str(a.get("agent") or "")
        for a in artifacts
        if a.get("artifact_name")
    }

    # Build chronological promoted list so parent_id == "main" resolves to latest prior promoted candidate.
    promoted_dev: list[Mapping[str, Any]] = []
    for c in dev_cands:
        cid = str(c.get("candidate_id") or "")
        if cid == "baseline-v0" or cid.startswith("baseline-") or not _is_coding_agent(str(c.get("agent") or "")):
            continue
        if int(c.get("promoted", 0)) == 1:
            promoted_dev.append(c)

    def _resolve_parent_cand(cand: Mapping[str, Any]) -> Mapping[str, Any] | None:
        sha = str(cand.get("commit_sha") or "")
        if git_parent_sha_map and sha in git_parent_sha_map:
            p_sha = git_parent_sha_map[sha]
            if p_sha and p_sha in by_sha and by_sha[p_sha] is not cand:
                return by_sha[p_sha]
        pid = str(cand.get("parent_id") or "")
        if pid in by_cid and by_cid[pid] is not cand:
            return by_cid[pid]
        if pid == "main":
            cand_ts = str(cand.get("ts") or "")
            prior = [p for p in promoted_dev if str(p.get("ts") or "") < cand_ts and p is not cand]
            if prior:
                return prior[-1]
        return None

    details: list[CandidateLineageDetail] = []
    reused_artifacts_cross_agent: set[str] = set()

    for cand in promoted_dev:
        cid = str(cand["candidate_id"])
        agent = str(cand.get("agent") or "")
        sha = str(cand.get("commit_sha") or "")

        # Walk causal commit ancestry back to baseline.
        anc_agents: list[str] = []
        seen_cids: set[str] = set()
        cur: Mapping[str, Any] | None = cand
        immediate_parent_agent = ""
        step = 0
        while cur is not None:
            cur_id = str(cur.get("candidate_id") or "")
            if cur_id in seen_cids:
                break
            seen_cids.add(cur_id)
            cur_agent = str(cur.get("agent") or "")
            if _is_coding_agent(cur_agent) and cur_agent not in anc_agents:
                anc_agents.append(cur_agent)
            if step == 1 and _is_coding_agent(cur_agent):
                immediate_parent_agent = cur_agent
            cur = _resolve_parent_cand(cur)
            step += 1

        refs = tuple(sorted(set(commit_artifact_refs.get(sha, ()))))
        ref_authors = tuple(
            sorted({art_author[r] for r in refs if r in art_author and _is_coding_agent(art_author[r])})
        )
        for r in refs:
            a_owner = art_author.get(r, "")
            if _is_coding_agent(a_owner) and a_owner != agent:
                reused_artifacts_cross_agent.add(r)

        is_direct_handoff = bool(immediate_parent_agent and immediate_parent_agent != agent)
        is_git_cross = len(anc_agents) >= 2
        is_art_cross = any(a != agent for a in ref_authors)
        combined_agents = set(anc_agents) | set(ref_authors)
        is_combined_cross = len(combined_agents) >= 2

        details.append(
            CandidateLineageDetail(
                candidate_id=cid,
                agent=agent,
                parent_id=str(cand.get("parent_id") or ""),
                commit_sha=sha,
                git_ancestor_agents=tuple(anc_agents),
                referenced_artifacts=refs,
                artifact_authors=ref_authors,
                is_direct_handoff=is_direct_handoff,
                is_git_cross_agent=is_git_cross,
                is_artifact_cross_agent=is_art_cross,
                is_combined_cross_agent=is_combined_cross,
            )
        )

    n = len(details)
    total_arts = len(art_author)
    return LineageMetrics(
        promoted_count=n,
        direct_handoff_rate=round(sum(d.is_direct_handoff for d in details) / n, 6) if n else 0.0,
        git_cross_agent_rate=round(sum(d.is_git_cross_agent for d in details) / n, 6) if n else 0.0,
        artifact_cross_agent_rate=round(sum(d.is_artifact_cross_agent for d in details) / n, 6) if n else 0.0,
        combined_cross_agent_rate=round(sum(d.is_combined_cross_agent for d in details) / n, 6) if n else 0.0,
        total_artifacts_trained=total_arts,
        cross_agent_artifact_reuse_count=len(reused_artifacts_cross_agent),
        cross_agent_artifact_reuse_rate=(
            round(len(reused_artifacts_cross_agent) / total_arts, 6) if total_arts else 0.0
        ),
        details=tuple(details),
    )


def compute_causal_dag_cycling(
    commits: Sequence[CommitDiffLines],
    parent_sha_map: Mapping[str, str | None],
) -> CodeCyclingScopeMetrics:
    """Compute EvoTrace line re-introduction strictly along causal `parent -> child` DAG chains."""
    by_sha = {c.commit_sha: c for c in commits}

    # Memoize (ancestor_deleted_lines, ancestor_trees) per commit_sha along parent_sha_map.
    anc_deleted_cache: dict[str, set[tuple[str, str]]] = {}
    anc_trees_cache: dict[str, set[str]] = {}

    def _ancestors(sha: str, visiting: set[str]) -> tuple[set[tuple[str, str]], set[str]]:
        if sha in anc_deleted_cache:
            return anc_deleted_cache[sha], anc_trees_cache[sha]
        p_sha = parent_sha_map.get(sha)
        if not p_sha or p_sha in visiting:
            anc_deleted_cache[sha] = set()
            anc_trees_cache[sha] = set()
            return set(), set()
        visiting.add(sha)
        p_del, p_trees = _ancestors(p_sha, visiting)
        deleted = set(p_del)
        trees = set(p_trees)
        p_commit = by_sha.get(p_sha)
        if p_commit is not None:
            deleted.update(p_commit.deleted_lines)
            if p_commit.tree_sha:
                trees.add(p_commit.tree_sha)
        anc_deleted_cache[sha] = deleted
        anc_trees_cache[sha] = trees
        return deleted, trees

    total_added = 0
    total_deleted = 0
    reintroduced = 0
    cycling_commits = 0
    tree_revisits = 0

    for c in commits:
        anc_del, anc_trees = _ancestors(c.commit_sha, set())
        total_added += len(c.added_lines)
        total_deleted += len(c.deleted_lines)
        hits = sum(1 for item in c.added_lines if item in anc_del)
        reintroduced += hits
        if hits > 0:
            cycling_commits += 1
        if c.tree_sha and c.tree_sha in anc_trees:
            tree_revisits += 1

    n = len(commits)
    return CodeCyclingScopeMetrics(
        scope="causal_dag_dev",
        commits_analyzed=n,
        total_added_lines=total_added,
        total_deleted_lines=total_deleted,
        reintroduced_lines=reintroduced,
        line_reintroduction_rate=round(reintroduced / total_added, 6) if total_added else 0.0,
        cycling_commit_count=cycling_commits,
        cycling_commit_rate=round(cycling_commits / n, 6) if n else 0.0,
        tree_revisit_count=tree_revisits,
        tree_revisit_rate=round(tree_revisits / n, 6) if n else 0.0,
    )


def compute_linear_main_cycling(promoted_commits: Sequence[CommitDiffLines]) -> CodeCyclingScopeMetrics:
    """Compute EvoTrace line re-introduction along the chronological promoted `main` sequence."""
    prev_deleted: set[tuple[str, str]] = set()
    seen_trees: set[str] = set()

    total_added = 0
    total_deleted = 0
    reintroduced = 0
    cycling_commits = 0
    tree_revisits = 0

    for c in promoted_commits:
        total_added += len(c.added_lines)
        total_deleted += len(c.deleted_lines)
        hits = sum(1 for item in c.added_lines if item in prev_deleted)
        reintroduced += hits
        if hits > 0:
            cycling_commits += 1
        if c.tree_sha and c.tree_sha in seen_trees:
            tree_revisits += 1
        prev_deleted.update(c.deleted_lines)
        if c.tree_sha:
            seen_trees.add(c.tree_sha)

    n = len(promoted_commits)
    return CodeCyclingScopeMetrics(
        scope="linear_promoted_main",
        commits_analyzed=n,
        total_added_lines=total_added,
        total_deleted_lines=total_deleted,
        reintroduced_lines=reintroduced,
        line_reintroduction_rate=round(reintroduced / total_added, 6) if total_added else 0.0,
        cycling_commit_count=cycling_commits,
        cycling_commit_rate=round(cycling_commits / n, 6) if n else 0.0,
        tree_revisit_count=tree_revisits,
        tree_revisit_rate=round(tree_revisits / n, 6) if n else 0.0,
    )


def _parse_unified_diff_lines(diff_text: str) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]]:
    added: list[tuple[str, str]] = []
    deleted: list[tuple[str, str]] = []
    cur_file = ""
    for raw in diff_text.splitlines():
        if raw.startswith("+++ b/"):
            cur_file = raw[6:].strip()
            continue
        if raw.startswith("+++ ") or raw.startswith("--- ") or raw.startswith("@@ "):
            continue
        if not cur_file.endswith(".py"):
            continue
        if raw.startswith("+"):
            norm = normalize_code_line(raw[1:])
            if norm is not None:
                added.append((cur_file, norm))
        elif raw.startswith("-"):
            norm = normalize_code_line(raw[1:])
            if norm is not None:
                deleted.append((cur_file, norm))
    return tuple(added), tuple(deleted)


def _git(repo_dir: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        return ""
    return proc.stdout


def extract_bundle_facts(
    bundle_path: Path,
    dev_candidates: Sequence[Mapping[str, Any]],
    artifact_names: Sequence[str],
) -> tuple[list[CommitDiffLines], dict[str, str | None], dict[str, tuple[str, ...]]]:
    """Unpack `pipeline.bundle` read-only and extract per-commit diffs, parents, trees, and artifact refs."""
    bundle_path = Path(bundle_path)
    tmp_dir = Path(tempfile.mkdtemp(prefix="cuad-diag-"))
    try:
        bare = tmp_dir / "pipeline.git"
        proc = subprocess.run(
            ["git", "clone", "--bare", str(bundle_path), str(bare)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to clone pipeline.bundle ({bundle_path}): {proc.stderr.strip()}")

        commits: list[CommitDiffLines] = []
        parent_sha_map: dict[str, str | None] = {}
        artifact_refs_by_sha: dict[str, tuple[str, ...]] = {}

        for cand in dev_candidates:
            cid = str(cand.get("candidate_id") or "")
            sha = str(cand.get("commit_sha") or "")
            if not sha:
                continue
            # Check commit exists in bundle.
            rev_parents = _git(bare, "rev-list", "--parents", "-n", "1", sha).strip().split()
            if not rev_parents:
                continue
            parent_sha = rev_parents[1] if len(rev_parents) >= 2 else None
            parent_sha_map[sha] = parent_sha
            tree_sha = _git(bare, "rev-parse", f"{sha}^{{tree}}").strip()

            # Read Python sources at commit to detect referenced trained artifacts.
            if artifact_names:
                py_files = [
                    line.strip()
                    for line in _git(bare, "ls-tree", "-r", "--name-only", sha).splitlines()
                    if line.strip().endswith(".py")
                ]
                sources = {fp: _git(bare, "show", f"{sha}:{fp}") for fp in py_files}
                artifact_refs_by_sha[sha] = find_referenced_artifacts(sources, artifact_names)
            else:
                artifact_refs_by_sha[sha] = ()

            # Skip baseline anchor itself for diff-based cycling stats, though its tree/parent are recorded above.
            if cid == "baseline-v0" or cid.startswith("baseline-") or not _is_coding_agent(str(cand.get("agent") or "")):
                continue

            if parent_sha:
                diff_text = _git(bare, "diff", "--unified=0", "--no-ext-diff", parent_sha, sha, "--", "*.py")
                added, deleted = _parse_unified_diff_lines(diff_text)
            else:
                added, deleted = (), ()

            commits.append(
                CommitDiffLines(
                    candidate_id=cid,
                    parent_id=str(cand.get("parent_id") or ""),
                    commit_sha=sha,
                    tree_sha=tree_sha,
                    agent=str(cand.get("agent") or ""),
                    promoted=bool(int(cand.get("promoted", 0)) == 1),
                    added_lines=added,
                    deleted_lines=deleted,
                )
            )
        return commits, parent_sha_map, artifact_refs_by_sha
    finally:
        _rmtree_force(tmp_dir)


def analyze_run_diagnostics(run_dir: Path) -> RunDiagnostics:
    """Run full offline lineage and code-cycling diagnostics on an archived v1 run directory."""
    run_dir = Path(run_dir)
    assert_required_run_files(run_dir, DIAGNOSTICS_REQUIRED_FILES)

    meta = load_run_meta(run_dir)
    export_doc = load_json_object(run_dir / "export.json", "export.json")

    candidates = list(export_doc.get("candidates") or [])
    artifacts = list(export_doc.get("artifacts") or [])
    dev_cands = sorted(
        (c for c in candidates if c.get("split") == "dev"),
        key=lambda c: (str(c.get("ts") or ""), str(c.get("candidate_id") or "")),
    )
    artifact_names = [str(a["artifact_name"]) for a in artifacts if a.get("artifact_name")]

    commits, parent_sha_map, artifact_refs_by_sha = extract_bundle_facts(
        run_dir / "pipeline.bundle",
        dev_cands,
        artifact_names,
    )

    lineage = compute_lineage_metrics(
        candidates,
        artifacts,
        artifact_refs_by_sha,
        git_parent_sha_map=parent_sha_map,
    )
    causal_dag = compute_causal_dag_cycling(commits, parent_sha_map)
    promoted_commits = [c for c in commits if c.promoted]
    linear_main = compute_linear_main_cycling(promoted_commits)

    return RunDiagnostics(
        run_id=meta.run_id,
        agents=meta.agents,
        seed=meta.seed,
        lineage=lineage,
        causal_dag_cycling=causal_dag,
        promoted_main_cycling=linear_main,
    )
