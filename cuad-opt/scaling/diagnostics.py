"""Offline trajectory diagnostics: dual-channel cross-agent lineage & EvoTrace code cycling.

Computes:
  1. Cross-agent lineage across promoted commits combining BOTH git commit ancestry
     and shared trained-artifact references (`SwarmWorld` / `SwarmRSI` framing).
  2. EvoTrace line re-introduction & tree-revisit rates (`arXiv:2605.20086`) along BOTH
     causal `parent -> child` DAG ancestor paths (immune to parallel-branch alternation)
     and the linear promoted `main` sequence.
"""

from __future__ import annotations

import ast
import io
import os
import re
import shutil
import subprocess
import tempfile
import tokenize
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from scaling.schemas import (
    SCHEMA_VERSION,
    assert_required_run_files,
    is_baseline_candidate_id,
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


@dataclass(frozen=True)
class CommitDiffLines:
    """Normalized Python diff additions/deletions and git tree hash for one optimization candidate."""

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


def normalize_code_line(line: str) -> str | None:
    """Normalize a Python source line; return `None` for blank or pure-comment lines."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    return stripped


def _extract_python_string_literals(src: str) -> list[str]:
    """Extract string literal values from Python source using AST (falling back to tokenize)."""
    literals: list[str] = []
    try:
        tree = ast.parse(src)
    except SyntaxError:
        fstring_mid = getattr(tokenize, "FSTRING_MIDDLE", None)
        try:
            for tok in tokenize.generate_tokens(io.StringIO(src).readline):
                if tok.type == tokenize.STRING:
                    try:
                        val = ast.literal_eval(tok.string)
                        if isinstance(val, str):
                            literals.append(val)
                    except (SyntaxError, ValueError):
                        literals.append(tok.string)
                elif fstring_mid is not None and tok.type == fstring_mid:
                    literals.append(tok.string)
        except (tokenize.TokenError, IndentationError):
            pass
        return literals

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            literals.append(node.value)
    return literals


def find_referenced_artifacts(
    python_sources: Mapping[str, str],
    artifact_names: Iterable[str],
) -> tuple[str, ...]:
    """Find known `artifact_names` referenced inside Python string literals using identifier boundaries."""
    names = sorted({str(n).strip() for n in artifact_names if str(n).strip()})
    if not names or not python_sources:
        return ()
    literals: list[str] = []
    for src in python_sources.values():
        literals.extend(_extract_python_string_literals(src))
    if not literals:
        return ()
    found: list[str] = []
    for name in names:
        pat = re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(name)}(?![A-Za-z0-9_-])")
        if any(pat.search(lit) for lit in literals):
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
    opt_cands = sorted(
        (c for c in candidates if c.get("split") != "test"),
        key=lambda c: (str(c.get("ts") or ""), str(c.get("candidate_id") or "")),
    )
    by_cid = {str(c["candidate_id"]): c for c in opt_cands if c.get("candidate_id")}
    by_sha: dict[str, Mapping[str, Any]] = {}
    for c in opt_cands:
        sha = str(c.get("commit_sha") or "")
        if sha:
            by_sha.setdefault(sha, c)

    art_author = {
        str(a["artifact_name"]): str(a.get("agent") or "")
        for a in artifacts
        if a.get("artifact_name")
    }

    # Build chronological promoted list so parent_id == "main" resolves to latest prior promoted candidate.
    promoted_dev: list[Mapping[str, Any]] = []
    for c in opt_cands:
        if c.get("split") != "dev":
            continue
        cid = str(c.get("candidate_id") or "")
        if is_baseline_candidate_id(cid) or not _is_coding_agent(str(c.get("agent") or "")):
            continue
        if int(c.get("promoted", 0)) == 1:
            promoted_dev.append(c)

    def _resolve_parent_cand(cand: Mapping[str, Any]) -> Mapping[str, Any] | None:
        pid = str(cand.get("parent_id") or "")
        if pid in by_cid and by_cid[pid] is not cand:
            return by_cid[pid]

        sha = str(cand.get("commit_sha") or "")
        if pid == "main":
            cand_key = (str(cand.get("ts") or ""), str(cand.get("candidate_id") or ""))
            prior = [
                p
                for p in promoted_dev
                if (str(p.get("ts") or ""), str(p.get("candidate_id") or "")) < cand_key and p is not cand
            ]
            same_sha = [p for p in prior if str(p.get("commit_sha") or "") == sha]
            if same_sha:
                return same_sha[-1]
            if git_parent_sha_map and sha in git_parent_sha_map:
                p_sha = git_parent_sha_map[sha]
                if p_sha:
                    matched_promo = [p for p in prior if str(p.get("commit_sha") or "") == p_sha]
                    if matched_promo:
                        return matched_promo[-1]
                    if p_sha in by_sha and by_sha[p_sha] is not cand:
                        return by_sha[p_sha]
            if prior:
                return prior[-1]

        if git_parent_sha_map and sha in git_parent_sha_map:
            p_sha = git_parent_sha_map[sha]
            if p_sha and p_sha in by_sha and by_sha[p_sha] is not cand:
                return by_sha[p_sha]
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
    parent_cid_map: Mapping[str, str | None],
    tree_by_cid: Mapping[str, str],
) -> CodeCyclingScopeMetrics:
    """Compute EvoTrace line re-introduction strictly along causal `parent -> child` DAG chains."""
    by_cid = {c.candidate_id: c for c in commits}

    # Memoize (ancestor_deleted_lines, ancestor_trees) per candidate_id along parent_cid_map.
    anc_deleted_cache: dict[str, set[tuple[str, str]]] = {}
    anc_trees_cache: dict[str, set[str]] = {}

    def _ancestors(cid: str, visiting: set[str]) -> tuple[set[tuple[str, str]], set[str]]:
        if cid in anc_deleted_cache:
            return anc_deleted_cache[cid], anc_trees_cache[cid]
        p_cid = parent_cid_map.get(cid)
        if not p_cid or p_cid in visiting:
            anc_deleted_cache[cid] = set()
            anc_trees_cache[cid] = set()
            return set(), set()
        visiting.add(cid)
        p_del, p_trees = _ancestors(p_cid, visiting)
        deleted = set(p_del)
        trees = set(p_trees)
        p_commit = by_cid.get(p_cid)
        if p_commit is not None:
            deleted.update(p_commit.deleted_lines)
        p_tree = tree_by_cid.get(p_cid, "")
        if p_tree:
            trees.add(p_tree)
        anc_deleted_cache[cid] = deleted
        anc_trees_cache[cid] = trees
        return deleted, trees

    total_added = 0
    total_deleted = 0
    reintroduced = 0
    cycling_commits = 0
    tree_revisits = 0

    for c in commits:
        anc_del, anc_trees = _ancestors(c.candidate_id, set())
        total_added += len(c.added_lines)
        total_deleted += len(c.deleted_lines)
        hits = sum(1 for item in c.added_lines if item in anc_del)
        reintroduced += hits
        if hits > 0:
            cycling_commits += 1
        p_cid = parent_cid_map.get(c.candidate_id)
        p_tree = tree_by_cid.get(p_cid, "") if p_cid else ""
        if c.tree_sha and c.tree_sha != p_tree and c.tree_sha in anc_trees:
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


def compute_linear_main_cycling(
    promoted_commits: Sequence[CommitDiffLines],
    *,
    baseline_tree_sha: str | None = None,
) -> CodeCyclingScopeMetrics:
    """Compute EvoTrace line re-introduction along the chronological promoted `main` sequence."""
    prev_deleted: set[tuple[str, str]] = set()
    seen_trees: set[str] = {baseline_tree_sha} if baseline_tree_sha else set()
    prev_tree = baseline_tree_sha or ""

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
        if c.tree_sha and c.tree_sha != prev_tree and c.tree_sha in seen_trees:
            tree_revisits += 1
        prev_deleted.update(c.deleted_lines)
        if c.tree_sha:
            seen_trees.add(c.tree_sha)
            prev_tree = c.tree_sha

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
    src_file = ""
    dst_file = ""
    for raw in diff_text.splitlines():
        if raw.startswith("diff --git "):
            src_file = ""
            dst_file = ""
            continue
        if raw.startswith("--- a/"):
            src_file = raw[6:].strip()
            continue
        if raw.startswith("--- "):
            src_file = ""
            continue
        if raw.startswith("+++ b/"):
            dst_file = raw[6:].strip()
            continue
        if raw.startswith("+++ "):
            dst_file = ""
            continue
        if raw.startswith(("@@ ", "index ", "old mode ", "new mode ", "deleted file mode ", "new file mode ", "\\ ")):
            continue
        if raw.startswith("+"):
            if dst_file.endswith(".py"):
                norm = normalize_code_line(raw[1:])
                if norm is not None:
                    added.append((dst_file, norm))
        elif raw.startswith("-"):
            if src_file.endswith(".py"):
                norm = normalize_code_line(raw[1:])
                if norm is not None:
                    deleted.append((src_file, norm))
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
    opt_candidates: Sequence[Mapping[str, Any]],
    artifact_names: Sequence[str],
) -> tuple[
    list[CommitDiffLines],
    list[CommitDiffLines],
    dict[str, str | None],
    dict[str, str | None],
    dict[str, str],
    str | None,
    dict[str, tuple[str, ...]],
]:
    """Unpack `pipeline.bundle` read-only and extract causal-DAG diffs, promoted-main diffs, trees, and artifact refs."""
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

        cand_by_id: dict[str, Mapping[str, Any]] = {}
        first_cid_by_sha: dict[str, str] = {}
        parent_sha_map: dict[str, str | None] = {}
        tree_by_cid: dict[str, str] = {}
        artifact_refs_by_sha: dict[str, tuple[str, ...]] = {}
        ordered_cids: list[str] = []

        for cand in opt_candidates:
            cid = str(cand.get("candidate_id") or "")
            sha = str(cand.get("commit_sha") or "")
            if not cid or not sha:
                continue
            rev_parents = _git(bare, "rev-list", "--parents", "-n", "1", sha).strip().split()
            if not rev_parents:
                continue
            parent_sha = rev_parents[1] if len(rev_parents) >= 2 else None
            parent_sha_map[sha] = parent_sha
            tree_by_cid[cid] = _git(bare, "rev-parse", f"{sha}^{{tree}}").strip()
            cand_by_id[cid] = cand
            first_cid_by_sha.setdefault(sha, cid)
            ordered_cids.append(cid)

            if sha not in artifact_refs_by_sha:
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

        baseline_cid: str | None = None
        baseline_sha: str | None = None
        baseline_tree_sha: str | None = None
        for cid in ordered_cids:
            if is_baseline_candidate_id(cid):
                baseline_cid = cid
                baseline_sha = str(cand_by_id[cid].get("commit_sha") or "")
                baseline_tree_sha = tree_by_cid.get(cid) or None
                break

        commits: list[CommitDiffLines] = []
        parent_cid_map: dict[str, str | None] = {}
        promoted_dev_cands: list[Mapping[str, Any]] = []

        def _diff_commits(base_sha: str | None, head_sha: str) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]]:
            if not base_sha or base_sha == head_sha:
                return (), ()
            diff_text = _git(
                bare,
                "diff",
                "--unified=0",
                "--no-ext-diff",
                "--src-prefix=a/",
                "--dst-prefix=b/",
                "--no-renames",
                base_sha,
                head_sha,
                "--",
                "*.py",
            )
            return _parse_unified_diff_lines(diff_text)

        for cid in ordered_cids:
            cand = cand_by_id[cid]
            sha = str(cand.get("commit_sha") or "")
            pid = str(cand.get("parent_id") or "")

            parent_cid: str | None = None
            if pid in cand_by_id and pid != cid:
                parent_cid = pid
            elif pid == "main":
                same_sha_promo = [p for p in promoted_dev_cands if str(p.get("commit_sha") or "") == sha]
                if same_sha_promo:
                    parent_cid = str(same_sha_promo[-1]["candidate_id"])
                else:
                    g_parent = parent_sha_map.get(sha)
                    if g_parent:
                        matched_promo = [p for p in promoted_dev_cands if str(p.get("commit_sha") or "") == g_parent]
                        if matched_promo:
                            parent_cid = str(matched_promo[-1]["candidate_id"])
                        else:
                            cand_hit = first_cid_by_sha.get(g_parent)
                            if cand_hit and cand_hit != cid:
                                parent_cid = cand_hit
                    if parent_cid is None and promoted_dev_cands:
                        parent_cid = str(promoted_dev_cands[-1]["candidate_id"])
                    elif parent_cid is None and baseline_cid and baseline_cid != cid:
                        parent_cid = baseline_cid
            else:
                g_parent = parent_sha_map.get(sha)
                if g_parent:
                    cand_hit = first_cid_by_sha.get(g_parent)
                    if cand_hit and cand_hit != cid:
                        parent_cid = cand_hit
            parent_cid_map[cid] = parent_cid

            is_dev_promoted = (
                cand.get("split") == "dev"
                and int(cand.get("promoted", 0) or 0) == 1
                and not is_baseline_candidate_id(cid)
                and _is_coding_agent(str(cand.get("agent") or ""))
            )
            if is_dev_promoted:
                promoted_dev_cands.append(cand)

            if is_baseline_candidate_id(cid) or not _is_coding_agent(str(cand.get("agent") or "")):
                continue

            base_sha = str(cand_by_id[parent_cid]["commit_sha"]) if parent_cid else parent_sha_map.get(sha)
            added, deleted = _diff_commits(base_sha, sha)

            commits.append(
                CommitDiffLines(
                    candidate_id=cid,
                    parent_id=pid,
                    commit_sha=sha,
                    tree_sha=tree_by_cid.get(cid, ""),
                    agent=str(cand.get("agent") or ""),
                    promoted=is_dev_promoted,
                    added_lines=added,
                    deleted_lines=deleted,
                )
            )

        promoted_main_commits: list[CommitDiffLines] = []
        prev_main_sha = baseline_sha
        for cand in promoted_dev_cands:
            cid = str(cand["candidate_id"])
            sha = str(cand.get("commit_sha") or "")
            base_sha = prev_main_sha if prev_main_sha else parent_sha_map.get(sha)
            added, deleted = _diff_commits(base_sha, sha)
            promoted_main_commits.append(
                CommitDiffLines(
                    candidate_id=cid,
                    parent_id=str(cand.get("parent_id") or ""),
                    commit_sha=sha,
                    tree_sha=tree_by_cid.get(cid, ""),
                    agent=str(cand.get("agent") or ""),
                    promoted=True,
                    added_lines=added,
                    deleted_lines=deleted,
                )
            )
            prev_main_sha = sha

        return (
            commits,
            promoted_main_commits,
            parent_sha_map,
            parent_cid_map,
            tree_by_cid,
            baseline_tree_sha,
            artifact_refs_by_sha,
        )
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
    opt_cands = sorted(
        (c for c in candidates if c.get("split") != "test"),
        key=lambda c: (str(c.get("ts") or ""), str(c.get("candidate_id") or "")),
    )
    artifact_names = [str(a["artifact_name"]) for a in artifacts if a.get("artifact_name")]

    (
        commits,
        promoted_main_commits,
        parent_sha_map,
        parent_cid_map,
        tree_by_cid,
        baseline_tree_sha,
        artifact_refs_by_sha,
    ) = extract_bundle_facts(
        run_dir / "pipeline.bundle",
        opt_cands,
        artifact_names,
    )

    lineage = compute_lineage_metrics(
        candidates,
        artifacts,
        artifact_refs_by_sha,
        git_parent_sha_map=parent_sha_map,
    )
    causal_dag = compute_causal_dag_cycling(commits, parent_cid_map, tree_by_cid)
    linear_main = compute_linear_main_cycling(
        promoted_main_commits,
        baseline_tree_sha=baseline_tree_sha,
    )

    return RunDiagnostics(
        run_id=meta.run_id,
        agents=meta.agents,
        seed=meta.seed,
        lineage=lineage,
        causal_dag_cycling=causal_dag,
        promoted_main_cycling=linear_main,
    )
