"""CuadOptWorld: Legion World API v1 + metered budget ledger + Pareto leaderboard."""

from __future__ import annotations

import base64
import hmac
import io
import json
import os
import secrets
import shutil
import sqlite3
import subprocess
import tarfile
import tempfile
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from legion.world import Agent, ToolError, World, tool

from services.scorer import DocEvalInput, compute_pareto_frontier, score_predictions

L4_USD_PER_SECOND = 0.80 / 3600.0  # Modal L4 GPU list rate (~$0.80/hr)
GPU_TRAIN_RESERVE_USD = 0.02  # ~90s L4 reservation per concurrent training job


def fallback_openrouter_rates(model: str) -> tuple[float, float, float]:
    """Fallback (prompt, completion, cache_read) USD-per-token list rates if model is absent from catalog."""
    m = (model or "").lower()
    if "inkling-2-mini" in m or "flash-lite" in m or "nano" in m:
        in_p, out_p = 0.10, 0.40
    elif "mini" in m or "flash" in m or "haiku" in m:
        in_p, out_p = 0.40, 1.60
    else:
        in_p, out_p = 3.00, 15.00
    return in_p / 1_000_000.0, out_p / 1_000_000.0, (in_p * 0.25) / 1_000_000.0


def compute_cold_openrouter_cost(
    pricing_map: dict[str, tuple[float, float, float]],
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int = 0,
    doc_call_index: int = 1,
) -> float:
    """Deterministic cold marginal USD for Pareto ranking.

    - Call #1 on a doc (`doc_call_index <= 1`): ignores cross-candidate provider prefix caching so
      repeated dev evals cannot look artificially cheap.
    - Call #2+ on the same doc (`doc_call_index >= 2`): credits intra-document cached tokens at
      the model's cache-read rate, rewarding real multi-pass caching on a single contract.
    """
    rates = pricing_map.get(model) or pricing_map.get((model or "").lower()) or fallback_openrouter_rates(model)
    in_rate, out_rate, cache_rate = rates
    credited_cached = min(max(0, int(cached_tokens)), max(0, int(prompt_tokens))) if doc_call_index >= 2 else 0
    uncached_prompt = max(0, int(prompt_tokens) - credited_cached)
    return uncached_prompt * in_rate + credited_cached * cache_rate + max(0, int(completion_tokens)) * out_rate


class BudgetExceededError(RuntimeError):
    """Raised when the run's World eval + GPU spend cap has been reached."""


@dataclass
class DocEvalOutcome:
    doc_id: str
    predictions: dict[str, list[str]]
    elapsed_s: float
    error: str = ""


def _rmtree_force(path: Path) -> None:
    if not path.exists():
        return

    def _onexc(func: Any, p: str, _exc: BaseException) -> None:
        os.chmod(p, 0o700)
        func(p)

    shutil.rmtree(path, onexc=_onexc)


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return ordered[idx]


def _apply_git_patch(repo_dir: Path, patch_text: str) -> None:
    """Apply a unified git diff patch cleanly inside `repo_dir`."""
    if not patch_text.strip():
        return
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "apply", "--whitespace=nowarn", "-"],
        input=patch_text,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise ToolError(f"git apply failed: {(proc.stderr or proc.stdout).strip()[:400]}")


def _tar_repo_bytes(repo_dir: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for item in repo_dir.rglob("*"):
            if ".git" in item.parts or "__pycache__" in item.parts:
                continue
            tar.add(item, arcname=str(item.relative_to(repo_dir)))
    return buf.getvalue()


class CuadOptWorld(World):
    name = "cuad-opt"
    version = "0.1.0"
    description = (
        "CUAD commercial contract extraction optimization world: submit pipeline patches, "
        "evaluate against metered OpenRouter + Modal L4 GPU compute, train models on train/, "
        "and push the (combined_f1, usd_per_1k_docs) Pareto frontier."
    )
    concurrent = True

    def __init__(
        self,
        *,
        work_root: Path,
        data_root: Path,
        artifacts_root: Path,
        run_id: str,
        clauses: list[dict[str, str]],
        budget_cap_usd: float = 5.0,
        mode: str = "pareto",
        min_delta_f1: float = 0.0,
        eval_runner: Callable[..., list[DocEvalOutcome]] | None = None,
        train_runner: Callable[..., dict[str, Any]] | None = None,
        on_persist: Callable[[], None] | None = None,
        on_pareto_win: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.work_root = Path(work_root)
        self.data_root = Path(data_root)
        self.artifacts_root = Path(artifacts_root)
        self.run_id = run_id
        self.clauses = list(clauses)
        self.clause_names = [c["name"] for c in self.clauses]
        self.budget_cap_usd = float(budget_cap_usd)
        self.mode = mode if mode in ("pareto", "accuracy", "no_llm_accuracy") else "pareto"
        self.min_delta_f1 = max(0.0, float(min_delta_f1))
        self._eval_runner = eval_runner
        self._train_runner = train_runner
        self._on_persist = on_persist
        self._on_pareto_win = on_pareto_win

        self.run_dir = self.work_root / "runs" / run_id
        self.bare_repo = self.run_dir / "pipeline.git"
        self.db_path = self.run_dir / "world.db"
        self.events_path = self.run_dir / "events.jsonl"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.artifacts_root / run_id).mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._active_eval_tokens: dict[str, str] = {}  # token -> eval_id
        self._reserved_usd: dict[str, float] = {}  # reservation_id -> estimated USD
        self._inflight_artifacts: set[str] = set()
        self._public_base_url = ""
        self._init_db()

    def set_public_base_url(self, url: str) -> None:
        clean = url.rstrip("/")
        if clean:
            self._public_base_url = clean

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS spend_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    eval_id TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    model TEXT NOT NULL,
                    cost_usd REAL NOT NULL,
                    cold_cost_usd REAL NOT NULL DEFAULT 0.0,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    cached_tokens INTEGER NOT NULL DEFAULT 0,
                    gpu_seconds REAL NOT NULL DEFAULT 0.0,
                    latency_ms REAL NOT NULL DEFAULT 0.0
                );
                CREATE TABLE IF NOT EXISTS candidates (
                    candidate_id TEXT PRIMARY KEY,
                    ts TEXT NOT NULL,
                    agent TEXT NOT NULL,
                    parent_id TEXT NOT NULL,
                    split TEXT NOT NULL,
                    commit_sha TEXT NOT NULL,
                    note TEXT NOT NULL,
                    n_docs INTEGER NOT NULL,
                    combined_f1 REAL NOT NULL,
                    presence_f1 REAL NOT NULL,
                    span_f1 REAL NOT NULL,
                    micro_presence_f1 REAL NOT NULL,
                    micro_span_f1 REAL NOT NULL,
                    hallucination_rate REAL NOT NULL,
                    eval_cost_usd REAL NOT NULL,
                    usd_per_1k_docs REAL NOT NULL,
                    p50_s REAL NOT NULL,
                    p95_s REAL NOT NULL,
                    train_capex_usd REAL NOT NULL DEFAULT 0.0,
                    promoted INTEGER NOT NULL DEFAULT 0,
                    details_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS artifacts (
                    artifact_name TEXT PRIMARY KEY,
                    ts TEXT NOT NULL,
                    agent TEXT NOT NULL,
                    use_gpu INTEGER NOT NULL,
                    train_cost_usd REAL NOT NULL,
                    elapsed_s REAL NOT NULL,
                    note TEXT NOT NULL,
                    files_json TEXT NOT NULL
                );
                """
            )
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(spend_ledger)").fetchall()}
            if "cold_cost_usd" not in cols:
                conn.execute("ALTER TABLE spend_ledger ADD COLUMN cold_cost_usd REAL NOT NULL DEFAULT 0.0")
                conn.execute("UPDATE spend_ledger SET cold_cost_usd = cost_usd WHERE cold_cost_usd = 0.0")
            if "cached_tokens" not in cols:
                conn.execute("ALTER TABLE spend_ledger ADD COLUMN cached_tokens INTEGER NOT NULL DEFAULT 0")
            cand_cols = {row["name"] for row in conn.execute("PRAGMA table_info(candidates)").fetchall()}
            if "promoted" not in cand_cols:
                conn.execute("ALTER TABLE candidates ADD COLUMN promoted INTEGER NOT NULL DEFAULT 0")

    def _log_event(self, kind: str, payload: dict[str, Any]) -> None:
        rec = {"ts": datetime.now(UTC).isoformat(), "kind": kind, **payload}
        with self._lock:
            with self.events_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

    def _persist(self) -> None:
        if self._on_persist is not None:
            self._on_persist()

    # ------------------------------------------------------------------ Budget Ledger
    def _total_spent_locked(self) -> float:
        with self._connect() as conn:
            row = conn.execute("SELECT COALESCE(SUM(cost_usd), 0.0) AS total_usd FROM spend_ledger").fetchone()
        return float(row["total_usd"])

    def budget_summary(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COALESCE(SUM(cost_usd), 0.0) AS total_usd,
                    COALESCE(SUM(CASE WHEN kind = 'openrouter' THEN cost_usd ELSE 0.0 END), 0.0) AS openrouter_usd,
                    COALESCE(SUM(CASE WHEN kind = 'jev' THEN cost_usd ELSE 0.0 END), 0.0) AS jev_usd,
                    COALESCE(SUM(CASE WHEN kind NOT IN ('openrouter', 'jev') THEN cost_usd ELSE 0.0 END), 0.0) AS gpu_usd,
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                    COALESCE(SUM(gpu_seconds), 0.0) AS gpu_seconds
                FROM spend_ledger
                """
            ).fetchone()
            reserved = sum(self._reserved_usd.values())
        spent = float(row["total_usd"])
        return {
            "budget_cap_usd": round(self.budget_cap_usd, 6),
            "spent_usd": round(spent, 6),
            "reserved_usd": round(reserved, 6),
            "remaining_usd": round(max(0.0, self.budget_cap_usd - spent - reserved), 6),
            "openrouter_usd": round(float(row["openrouter_usd"]), 6),
            "jev_usd": round(float(row["jev_usd"]), 6),
            "gpu_usd": round(float(row["gpu_usd"]), 6),
            "prompt_tokens": int(row["prompt_tokens"]),
            "completion_tokens": int(row["completion_tokens"]),
            "gpu_seconds": round(float(row["gpu_seconds"]), 2),
        }

    def check_budget(self, reserve_usd: float = 0.0) -> None:
        est = max(0.0, float(reserve_usd))
        with self._lock:
            spent = self._total_spent_locked()
            reserved = sum(self._reserved_usd.values())
            if spent + reserved >= self.budget_cap_usd or (est > 0.0 and spent + reserved + est > self.budget_cap_usd):
                raise BudgetExceededError(
                    f"World budget exhausted (${spent:.4f} spent, ${reserved:.4f} reserved / ${self.budget_cap_usd:.2f})"
                )

    def reserve_budget(self, estimate_usd: float = 0.0) -> str:
        """Atomically verify remaining budget (`spent + reserved`) and hold `estimate_usd`."""
        est = max(0.0, float(estimate_usd))
        with self._lock:
            spent = self._total_spent_locked()
            reserved = sum(self._reserved_usd.values())
            if spent + reserved >= self.budget_cap_usd or (est > 0.0 and spent + reserved + est > self.budget_cap_usd):
                raise BudgetExceededError(
                    f"World budget exhausted (${spent:.4f} spent, ${reserved:.4f} reserved / ${self.budget_cap_usd:.2f})"
                )
            reservation_id = f"res_{secrets.token_hex(12)}"
            self._reserved_usd[reservation_id] = est
            return reservation_id

    def release_budget(self, reservation_id: str | None) -> None:
        if not reservation_id:
            return
        with self._lock:
            self._reserved_usd.pop(reservation_id, None)

    def settle_spend(
        self,
        reservation_id: str | None,
        *,
        eval_id: str,
        doc_id: str = "",
        kind: str,
        model: str = "",
        cost_usd: float,
        cold_cost_usd: float | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached_tokens: int = 0,
        gpu_seconds: float = 0.0,
        latency_ms: float = 0.0,
    ) -> dict[str, Any]:
        """Atomically release `reservation_id` and record actual spend in `spend_ledger`."""
        cold = float(cost_usd) if cold_cost_usd is None else float(cold_cost_usd)
        with self._lock:
            if reservation_id:
                self._reserved_usd.pop(reservation_id, None)
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO spend_ledger
                    (ts, eval_id, doc_id, kind, model, cost_usd, cold_cost_usd, prompt_tokens, completion_tokens, cached_tokens, gpu_seconds, latency_ms)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        datetime.now(UTC).isoformat(),
                        eval_id,
                        doc_id,
                        kind,
                        model,
                        float(cost_usd),
                        cold,
                        int(prompt_tokens),
                        int(completion_tokens),
                        int(cached_tokens),
                        float(gpu_seconds),
                        float(latency_ms),
                    ),
                )
            return self.budget_summary()

    def next_doc_call_index(self, eval_id: str, doc_id: str) -> int:
        """Return 1-indexed call sequence number for `(eval_id, doc_id)` openrouter calls."""
        if not doc_id:
            return 1
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM spend_ledger WHERE eval_id = ? AND doc_id = ? AND kind = 'openrouter'",
                (eval_id, doc_id),
            ).fetchone()
        return int(row["n"]) + 1

    def record_spend(
        self,
        *,
        eval_id: str,
        doc_id: str = "",
        kind: str,
        model: str = "",
        cost_usd: float,
        cold_cost_usd: float | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached_tokens: int = 0,
        gpu_seconds: float = 0.0,
        latency_ms: float = 0.0,
    ) -> dict[str, Any]:
        return self.settle_spend(
            None,
            eval_id=eval_id,
            doc_id=doc_id,
            kind=kind,
            model=model,
            cost_usd=cost_usd,
            cold_cost_usd=cold_cost_usd,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            gpu_seconds=gpu_seconds,
            latency_ms=latency_ms,
        )

    def eval_spend(self, eval_id: str) -> float:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0.0) AS s FROM spend_ledger WHERE eval_id = ?",
                (eval_id,),
            ).fetchone()
        return float(row["s"])

    def eval_cold_spend(self, eval_id: str) -> float:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(cold_cost_usd), 0.0) AS s FROM spend_ledger WHERE eval_id = ?",
                (eval_id,),
            ).fetchone()
        return float(row["s"])

    def mint_eval_token(self, eval_id: str) -> str:
        tok = f"ev_{secrets.token_hex(20)}"
        with self._lock:
            self._active_eval_tokens[tok] = eval_id
        return tok

    def resolve_eval_token(self, token: str) -> str | None:
        with self._lock:
            for k, v in self._active_eval_tokens.items():
                if hmac.compare_digest(k, token):
                    return v
        return None

    def revoke_eval_token(self, token: str) -> None:
        with self._lock:
            self._active_eval_tokens.pop(token, None)

    # ------------------------------------------------------------------ Git Helpers
    def seed_from_bundle_bytes(self, bundle_bytes: bytes) -> str:
        with self._lock:
            with tempfile.TemporaryDirectory(prefix="cuad-seed-") as tmpdir:
                tmp_bundle = Path(tmpdir) / "seed.bundle"
                tmp_bundle.write_bytes(bundle_bytes)
                staged_repo = Path(tmpdir) / "pipeline.git"
                subprocess.run(
                    ["git", "clone", "--bare", str(tmp_bundle), str(staged_repo)],
                    check=True,
                    capture_output=True,
                )
                check = subprocess.run(
                    ["git", "-C", str(staged_repo), "show-ref", "--verify", "refs/heads/main"],
                    capture_output=True,
                    text=True,
                )
                if check.returncode == 0:
                    subprocess.run(
                        ["git", "-C", str(staged_repo), "symbolic-ref", "HEAD", "refs/heads/main"],
                        check=True,
                        capture_output=True,
                    )
                rev = subprocess.run(
                    ["git", "-C", str(staged_repo), "rev-parse", "refs/heads/main"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if rev.returncode != 0:
                    raise ToolError("Unknown git ref 'refs/heads/main'")
                head = rev.stdout.strip()
                subprocess.run(
                    ["git", "-C", str(staged_repo), "update-ref", "refs/candidates/baseline", head],
                    check=True,
                    capture_output=True,
                )
                _rmtree_force(self.bare_repo)
                shutil.copytree(staged_repo, self.bare_repo)
                _rmtree_force(staged_repo)
            self._log_event("seed", {"run_id": self.run_id, "head_sha": head})
            return head

    def _head_sha(self, ref: str = "refs/heads/main") -> str:
        proc = subprocess.run(
            ["git", "-C", str(self.bare_repo), "rev-parse", ref],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise ToolError(f"Unknown git ref {ref!r}")
        return proc.stdout.strip()

    def _resolve_parent_ref(self, parent_id: str) -> str:
        if not self.bare_repo.exists():
            raise ToolError("World pipeline repo is not seeded yet")
        clean = (parent_id or "main").strip()
        if clean in ("main", "HEAD"):
            return "refs/heads/main"
        for ref in (f"refs/candidates/{clean}", clean):
            proc = subprocess.run(
                ["git", "-C", str(self.bare_repo), "rev-parse", "--verify", ref],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0:
                return proc.stdout.strip()
        raise ToolError(f"Unknown parent_id {parent_id!r}; use 'main', 'baseline', or a candidate_id from get_leaderboard")

    def _create_candidate_commit(self, parent_id: str, patch_text: str, agent_name: str, note: str, candidate_id: str) -> tuple[str, bytes]:
        with self._lock:
            parent_sha = self._resolve_parent_ref(parent_id)
            with tempfile.TemporaryDirectory(prefix="cuad-cand-") as tmp:
                work = Path(tmp) / "repo"
                subprocess.run(["git", "clone", str(self.bare_repo), str(work)], check=True, capture_output=True)
                subprocess.run(["git", "-C", str(work), "checkout", "--detach", parent_sha], check=True, capture_output=True)
                _apply_git_patch(work, patch_text)
                subprocess.run(["git", "-C", str(work), "config", "user.name", agent_name or "cuad-agent"], check=True)
                subprocess.run(["git", "-C", str(work), "config", "user.email", "agent@cuad-opt.local"], check=True)
                subprocess.run(["git", "-C", str(work), "add", "-A"], check=True)
                status = subprocess.run(["git", "-C", str(work), "status", "--porcelain"], capture_output=True, text=True, check=True)
                if status.stdout.strip():
                    msg = f"{candidate_id}: {note or 'candidate update'}"
                    subprocess.run(["git", "-C", str(work), "commit", "-m", msg], check=True, capture_output=True)
                commit_sha = subprocess.run(["git", "-C", str(work), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
                subprocess.run(
                    ["git", "-C", str(work), "push", str(self.bare_repo), f"HEAD:refs/candidates/{candidate_id}"],
                    check=True,
                    capture_output=True,
                )
                repo_tar = _tar_repo_bytes(work)
                return commit_sha, repo_tar

    # ------------------------------------------------------------------ Dataset Helpers
    def _load_split(self, split: str) -> list[dict[str, Any]]:
        manifest_path = self.data_root / f"{split}_manifest.json"
        if not manifest_path.is_file():
            raise ToolError(f"Split manifest missing: {manifest_path}")
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    def _split_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for split in ("train", "smoke", "dev", "test"):
            p = self.data_root / f"{split}_manifest.json"
            if p.is_file():
                counts[split] = len(json.loads(p.read_text(encoding="utf-8")))
            else:
                counts[split] = 0
        return counts

    def _total_train_capex(self) -> float:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COALESCE(SUM(train_cost_usd), 0.0) AS s FROM artifacts").fetchone()
        return float(row["s"])

    # ------------------------------------------------------------------ Core Evaluation Flow
    def evaluate_internal(
        self,
        *,
        patch: str,
        split: str,
        parent_id: str,
        agent_name: str,
        note: str,
        promote_if_pareto: bool = True,
        extra_env: dict[str, str] | None = None,
        explicit_id: str | None = None,
    ) -> dict[str, Any]:
        if split not in ("smoke", "dev", "test"):
            raise ToolError("split must be one of 'smoke', 'dev', 'test'")
        if self._eval_runner is None:
            raise ToolError("eval_runner is not configured on this world")

        try:
            self.check_budget()
        except BudgetExceededError as exc:
            raise ToolError(str(exc), code="budget_exceeded") from exc

        docs_manifest = self._load_split(split)
        if not docs_manifest:
            raise ToolError(f"Split {split!r} is empty")

        candidate_id = explicit_id or f"c-{split}-{int(time.time())}-{secrets.token_hex(3)}"
        commit_sha, repo_tar = self._create_candidate_commit(parent_id, patch, agent_name, note, candidate_id)
        eval_token = self.mint_eval_token(candidate_id)

        try:
            outcomes = self._eval_runner(
                repo_tar=repo_tar,
                docs=docs_manifest,
                clauses=self.clauses,
                eval_id=candidate_id,
                eval_token=eval_token,
                proxy_base_url=f"{self._public_base_url}/proxy/v1" if self._public_base_url else "",
                world_base_url=self._public_base_url,
                extra_env=extra_env or {},
            )
        finally:
            self.revoke_eval_token(eval_token)

        by_id = {o.doc_id: o for o in outcomes}
        eval_inputs: list[DocEvalInput] = []
        latencies: list[float] = []
        errors: list[dict[str, str]] = []
        for entry in docs_manifest:
            doc_id = entry["doc_id"]
            out = by_id.get(doc_id)
            if out is None:
                errors.append({"doc_id": doc_id, "error": "missing outcome"})
                preds: dict[str, list[str]] = {c: [] for c in self.clause_names}
                latencies.append(0.0)
            else:
                if out.error:
                    errors.append({"doc_id": doc_id, "error": out.error[:300]})
                preds = out.predictions
                latencies.append(float(out.elapsed_s))
            txt_path = self.data_root / entry["txt_rel_path"]
            canonical_text = txt_path.read_text(encoding="utf-8", errors="replace") if txt_path.is_file() else ""
            eval_inputs.append(
                DocEvalInput(
                    doc_id=doc_id,
                    canonical_text=canonical_text,
                    gold=entry["gold"],
                    pred=preds,
                )
            )

        include_slices = split in ("smoke", "dev")
        scores = score_predictions(eval_inputs, self.clause_names, include_error_slices=include_slices)
        eval_cost_usd = self.eval_spend(candidate_id)
        cold_eval_cost_usd = self.eval_cold_spend(candidate_id)
        n_docs = len(docs_manifest)
        # Pareto ranking uses deterministic cold marginal cost (immune to cross-candidate prefix caching).
        usd_per_1k = (cold_eval_cost_usd / n_docs * 1000.0) if n_docs > 0 else 0.0
        p50_s = _percentile(latencies, 0.50)
        p95_s = _percentile(latencies, 0.95)
        train_capex_usd = self._total_train_capex()

        details = {
            **scores,
            "error_count": len(errors),
            "sample_errors": errors[:5] if include_slices else [],
        }

        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT MAX(combined_f1) AS best_f1
                FROM candidates
                WHERE split = 'dev' AND (promoted = 1 OR candidate_id IN ('baseline-v0', 'baseline-v1'))
                """
            ).fetchone()
            any_dev_row = conn.execute("SELECT MAX(combined_f1) AS best_f1 FROM candidates WHERE split = 'dev'").fetchone()
        if row is not None and row["best_f1"] is not None:
            prev_main_f1 = float(row["best_f1"])
        elif any_dev_row is not None and any_dev_row["best_f1"] is not None:
            prev_main_f1 = float(any_dev_row["best_f1"])
        else:
            prev_main_f1 = -1.0

        if prev_main_f1 < 0.0:
            is_new_best_f1 = split == "dev" and scores["combined_f1"] > 0.0
        else:
            is_new_best_f1 = (
                split == "dev"
                and scores["combined_f1"] > 0.0
                and scores["combined_f1"] > prev_main_f1
                and scores["combined_f1"] >= prev_main_f1 + self.min_delta_f1 - 1e-9
            )

        promoted = False
        if split == "dev" and promote_if_pareto and is_new_best_f1:
            with self._lock:
                subprocess.run(
                    ["git", "-C", str(self.bare_repo), "update-ref", "refs/heads/main", commit_sha],
                    check=True,
                    capture_output=True,
                )
            promoted = True

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO candidates (
                    candidate_id, ts, agent, parent_id, split, commit_sha, note, n_docs,
                    combined_f1, presence_f1, span_f1, micro_presence_f1, micro_span_f1,
                    hallucination_rate, eval_cost_usd, usd_per_1k_docs, p50_s, p95_s,
                    train_capex_usd, promoted, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    candidate_id,
                    datetime.now(UTC).isoformat(),
                    agent_name,
                    parent_id,
                    split,
                    commit_sha,
                    note,
                    n_docs,
                    scores["combined_f1"],
                    scores["presence_f1"],
                    scores["span_f1"],
                    scores["micro_presence_f1"],
                    scores["micro_span_f1"],
                    scores["hallucination_rate"],
                    round(eval_cost_usd, 6),
                    round(usd_per_1k, 4),
                    round(p50_s, 3),
                    round(p95_s, 3),
                    round(train_capex_usd, 4),
                    1 if promoted else 0,
                    json.dumps(details),
                ),
            )

        if self.mode in ("accuracy", "no_llm_accuracy"):
            is_pareto = is_new_best_f1
        else:
            pareto_ids = self._pareto_ids(split)
            is_pareto = candidate_id in pareto_ids

        self._log_event(
            "evaluate",
            {
                "candidate_id": candidate_id,
                "agent": agent_name,
                "split": split,
                "combined_f1": scores["combined_f1"],
                "usd_per_1k_docs": round(usd_per_1k, 4),
                "eval_cost_usd": round(eval_cost_usd, 6),
                "is_pareto": is_pareto,
                "promoted": promoted,
            },
        )
        self._persist()

        result_payload = {
            "candidate_id": candidate_id,
            "parent_id": parent_id,
            "agent": agent_name,
            "note": note,
            "commit_sha": commit_sha,
            "split": split,
            "n_docs": n_docs,
            "combined_f1": scores["combined_f1"],
            "presence_f1": scores["presence_f1"],
            "span_f1": scores["span_f1"],
            "micro_presence_f1": scores["micro_presence_f1"],
            "micro_span_f1": scores["micro_span_f1"],
            "hallucination_rate": scores["hallucination_rate"],
            "eval_cost_usd": round(eval_cost_usd, 6),
            "usd_per_1k_docs": round(usd_per_1k, 4),
            "p50_s": round(p50_s, 3),
            "p95_s": round(p95_s, 3),
            "train_capex_usd": round(train_capex_usd, 4),
            "is_pareto": is_pareto,
            "promoted_to_main": promoted,
            "min_delta_f1": self.min_delta_f1,
            "error_count": len(errors),
            "sample_errors": errors[:5] if include_slices else [],
            "worst_clauses": scores["worst_clauses"],
            "per_clause": scores["per_clause"] if include_slices else {},
            "budget": self.budget_summary(),
        }
        if split == "dev" and is_pareto and scores["combined_f1"] > 0.0 and self._on_pareto_win is not None:
            try:
                self._on_pareto_win(result_payload)
            except Exception as exc:
                print(f"[cuad-world] on_pareto_win notification failed: {exc}", flush=True)
        return result_payload

    def _list_candidates(self, split: str = "dev", limit: int = 20) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT candidate_id, ts, agent, parent_id, split, commit_sha, note, n_docs,
                       combined_f1, presence_f1, span_f1, micro_presence_f1, micro_span_f1,
                       hallucination_rate, eval_cost_usd, usd_per_1k_docs, p50_s, p95_s, train_capex_usd
                FROM candidates
                WHERE split = ?
                ORDER BY combined_f1 DESC, usd_per_1k_docs ASC
                LIMIT ?
                """,
                (split, int(limit)),
            ).fetchall()
        items = [dict(r) for r in rows]
        if self.mode in ("accuracy", "no_llm_accuracy"):
            best_id = items[0]["candidate_id"] if items and float(items[0]["combined_f1"]) > 0.0 else None
            for item in items:
                item["is_pareto"] = item["candidate_id"] == best_id
        else:
            pareto = set(compute_pareto_frontier(items))
            for item in items:
                item["is_pareto"] = item["candidate_id"] in pareto
        return items

    def _pareto_ids(self, split: str) -> list[str]:
        all_rows = self._list_candidates(split=split, limit=500)
        return compute_pareto_frontier(all_rows)

    # ------------------------------------------------------------------ Legion World Tools
    @tool(read_only=True)
    def get_status(self) -> dict[str, Any]:
        """Return run budget, dataset split sizes, 15 target clauses, and current dev Pareto frontier."""
        dev_rows = self._list_candidates("dev", limit=100)
        pareto = [r for r in dev_rows if r["is_pareto"]]
        return {
            "run_id": self.run_id,
            "mode": self.mode,
            "min_delta_f1": self.min_delta_f1,
            "budget": self.budget_summary(),
            "splits": self._split_counts(),
            "clauses": self.clauses,
            "main_sha": self._head_sha("refs/heads/main") if self.bare_repo.exists() else "",
            "dev_candidate_count": len(dev_rows),
            "best_dev_candidate": dev_rows[0] if dev_rows else None,
            "dev_pareto_frontier": pareto,
            "artifacts": self.list_artifacts()["artifacts"],
        }

    @tool(read_only=True)
    def get_leaderboard(self, split: str = "dev", limit: int = 20) -> dict[str, Any]:
        """List evaluated candidates ranked by combined_f1 and cost, flagging Pareto-optimal entries."""
        if split not in ("smoke", "dev"):
            raise ToolError("split must be 'smoke' or 'dev'")
        rows = self._list_candidates(split=split, limit=min(max(1, limit), 100))
        return {
            "split": split,
            "candidates": rows,
            "pareto_frontier": [r for r in rows if r["is_pareto"]],
            "budget": self.budget_summary(),
        }

    @tool(read_only=True)
    def get_candidate_details(self, candidate_id: str) -> dict[str, Any]:
        """Inspect per-clause metrics, worst clauses, and anonymized error samples for a candidate."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM candidates WHERE candidate_id = ?",
                (candidate_id,),
            ).fetchone()
        if row is None:
            raise ToolError(f"Unknown candidate_id {candidate_id!r}")
        if row["split"] == "test":
            raise ToolError("Hidden test split details are not accessible to agents")
        out = dict(row)
        out["details"] = json.loads(out.pop("details_json"))
        return out

    @tool(read_only=True)
    def get_repo_bundle(self, ref: str = "main") -> dict[str, Any]:
        """Fetch a base64-encoded git bundle for `main`, `baseline`, or any `candidate_id`."""
        sha = self._resolve_parent_ref(ref)
        with self._lock, tempfile.TemporaryDirectory(prefix="cuad-bundle-") as tmp:
            bundle_path = Path(tmp) / "pipeline.bundle"
            # Create a temporary branch ref so git bundle always has a clean named ref.
            tmp_ref = f"refs/tmp/export-{secrets.token_hex(4)}"
            subprocess.run(
                ["git", "-C", str(self.bare_repo), "update-ref", tmp_ref, sha],
                check=True,
                capture_output=True,
            )
            try:
                subprocess.run(
                    ["git", "-C", str(self.bare_repo), "bundle", "create", str(bundle_path), tmp_ref],
                    check=True,
                    capture_output=True,
                )
            finally:
                subprocess.run(
                    ["git", "-C", str(self.bare_repo), "update-ref", "-d", tmp_ref],
                    check=False,
                    capture_output=True,
                )
            data = bundle_path.read_bytes()
        return {
            "ref": ref,
            "commit_sha": sha,
            "bundle_b64": base64.b64encode(data).decode("ascii"),
            "bytes": len(data),
        }

    @tool(read_only=True)
    def list_artifacts(self) -> dict[str, Any]:
        """List trained model artifacts available on the shared volume for `extract()`."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT artifact_name, ts, agent, use_gpu, train_cost_usd, elapsed_s, note, files_json FROM artifacts ORDER BY ts DESC"
            ).fetchall()
        items = []
        for r in rows:
            d = dict(r)
            d["use_gpu"] = bool(d["use_gpu"])
            d["files"] = json.loads(d.pop("files_json"))
            items.append(d)
        return {"artifacts": items}

    @tool(pool="slow")
    def run_training_job(
        self,
        agent: Agent,
        artifact_name: str,
        train_script: str,
        predict_script: str = "",
        use_gpu: bool = True,
        note: str = "",
    ) -> dict[str, Any]:
        """Run a Python training script against full `/data/train` (~400 PDFs + train_manifest.json) on Modal L4 GPU (or CPU) and save outputs to `/models/<artifact_name>`."""
        clean_name = artifact_name.strip()
        if not clean_name or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in clean_name):
            raise ToolError("artifact_name must be alphanumeric with '-' or '_' only")
        if not train_script.strip():
            raise ToolError("train_script cannot be empty")
        if self._train_runner is None:
            raise ToolError("Training runner is not configured on this world")

        with self._lock:
            with self._connect() as conn:
                existing = conn.execute(
                    "SELECT agent FROM artifacts WHERE artifact_name = ?",
                    (clean_name,),
                ).fetchone()
            if existing is not None:
                raise ToolError(
                    f"Artifact {clean_name!r} already exists (trained by {existing['agent']}). "
                    "Artifacts are immutable so existing candidates never break; choose a new versioned name (e.g. '<name>-v2')."
                )
            if clean_name in self._inflight_artifacts:
                raise ToolError(f"Artifact {clean_name!r} is already being trained concurrently.")
            try:
                res_id = self.reserve_budget(GPU_TRAIN_RESERVE_USD if use_gpu else 0.0)
            except BudgetExceededError as exc:
                raise ToolError(str(exc), code="budget_exceeded") from exc
            self._inflight_artifacts.add(clean_name)

        try:
            res = self._train_runner(
                run_id=self.run_id,
                artifact_name=clean_name,
                train_script=train_script,
                predict_script=predict_script,
                use_gpu=bool(use_gpu),
            )
            elapsed_s = float(res.get("elapsed_s", 0.0))
            cost_usd = elapsed_s * L4_USD_PER_SECOND if use_gpu else 0.0
            self.settle_spend(
                res_id,
                eval_id=f"train:{clean_name}",
                kind="gpu_train" if use_gpu else "cpu_train",
                model="modal-l4" if use_gpu else "modal-cpu",
                cost_usd=cost_usd,
                gpu_seconds=elapsed_s if use_gpu else 0.0,
                latency_ms=elapsed_s * 1000.0,
            )
            res_id = None
        finally:
            self.release_budget(res_id)
            with self._lock:
                self._inflight_artifacts.discard(clean_name)
        if int(res.get("exit_code", 1)) != 0:
            self._persist()
            raise ToolError(
                f"Training script failed (exit={res.get('exit_code')}, cost=${cost_usd:.4f}):\n{res.get('stdout_tail', '')[-1500:]}"
            )

        files = list(res.get("files", []))
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO artifacts
                (artifact_name, ts, agent, use_gpu, train_cost_usd, elapsed_s, note, files_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_name,
                    datetime.now(UTC).isoformat(),
                    agent.name,
                    1 if use_gpu else 0,
                    round(cost_usd, 6),
                    round(elapsed_s, 2),
                    note,
                    json.dumps(files),
                ),
            )
        self._log_event(
            "train_artifact",
            {"artifact_name": clean_name, "agent": agent.name, "use_gpu": use_gpu, "cost_usd": round(cost_usd, 6)},
        )
        self._persist()
        return {
            "ok": True,
            "artifact_name": clean_name,
            "use_gpu": use_gpu,
            "elapsed_s": round(elapsed_s, 2),
            "train_cost_usd": round(cost_usd, 6),
            "files": files,
            "stdout_tail": res.get("stdout_tail", "")[-2000:],
            "budget": self.budget_summary(),
        }

    @tool(pool="slow")
    def evaluate_candidate(
        self,
        agent: Agent,
        patch: str,
        split: str = "dev",
        parent_id: str = "main",
        note: str = "",
    ) -> dict[str, Any]:
        """Apply a `git diff` patch to `parent_id`, run `extract()` across `dev` (40 PDFs, default) or `smoke` (8 PDFs), and return F1, $/1k docs, latency, and per-clause error slices."""
        if split not in ("smoke", "dev"):
            raise ToolError("Agents may evaluate on 'smoke' (8 docs) or 'dev' (40 docs) only")
        return self.evaluate_internal(
            patch=patch,
            split=split,
            parent_id=parent_id,
            agent_name=agent.name,
            note=note,
            promote_if_pareto=True,
        )

    def export_state(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            ledger = [dict(r) for r in conn.execute("SELECT * FROM spend_ledger ORDER BY id").fetchall()]
            all_cands = [dict(r) for r in conn.execute("SELECT * FROM candidates ORDER BY ts").fetchall()]
        for c in all_cands:
            c["details"] = json.loads(c.pop("details_json"))
        return {
            "run_id": self.run_id,
            "mode": self.mode,
            "min_delta_f1": self.min_delta_f1,
            "budget": self.budget_summary(),
            "dev_leaderboard": self._list_candidates("dev", limit=200),
            "test_leaderboard": self._list_candidates("test", limit=200),
            "artifacts": self.list_artifacts()["artifacts"],
            "candidates": all_cands,
            "spend_ledger": ledger,
        }

    def manifest(self) -> dict[str, Any]:
        m = super().manifest()
        for t in m.get("tools") or []:
            if t.get("name") == "evaluate_candidate":
                t["x-legion-timeout_s"] = 420
            elif t.get("name") == "run_training_job":
                t["x-legion-timeout_s"] = 960
        return m

    def metrics(self) -> dict[str, float]:
        b = self.budget_summary()
        dev = self._list_candidates("dev", limit=1)
        return {
            "spent_usd": b["spent_usd"],
            "remaining_usd": b["remaining_usd"],
            "best_dev_combined_f1": float(dev[0]["combined_f1"]) if dev else 0.0,
            "best_dev_usd_per_1k": float(dev[0]["usd_per_1k_docs"]) if dev else 0.0,
        }
