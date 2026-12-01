"""Single-owner v1 schemas and strict JSON loaders/writers for the scaling harness.

Hard cutover: every artifact must carry `schema_version == 1` and all required fields.
Missing files raise `MissingRunArtifactError`; invalid/incompatible payloads raise
`ScalingSchemaError`.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

SCHEMA_VERSION = 1

REQUIRED_RUN_FILES: tuple[str, ...] = (
    "run_meta.json",
    "legion_run.json",
    "legion_events.jsonl",
    "events.jsonl",
    "export.json",
    "pipeline.bundle",
    "test_trajectory.json",
)

VALID_MODES: tuple[str, ...] = ("no_llm_accuracy", "accuracy", "pareto")
VALID_BACKENDS: tuple[str, ...] = ("modal", "local")


class ScalingSchemaError(ValueError):
    """Raised when a v1 scaling artifact fails strict schema validation."""


class MissingRunArtifactError(FileNotFoundError):
    """Raised when a required run directory file is absent (hard cutover)."""


def _require_mapping(data: Any, label: str) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ScalingSchemaError(f"{label}: expected JSON object, got {type(data).__name__}")
    return data


def _require_schema_version(data: dict[str, Any], label: str) -> int:
    ver = data.get("schema_version")
    if isinstance(ver, bool) or ver != SCHEMA_VERSION:
        raise ScalingSchemaError(f"{label}: expected schema_version={SCHEMA_VERSION}, got {ver!r}")
    return SCHEMA_VERSION


def _require_str(data: dict[str, Any], key: str, label: str, *, allow_empty: bool = False) -> str:
    if key not in data or not isinstance(data[key], str):
        raise ScalingSchemaError(f"{label}: missing or non-string field {key!r}")
    val = data[key]
    if not allow_empty and not val.strip():
        raise ScalingSchemaError(f"{label}: field {key!r} must be non-empty")
    return val


def _optional_str(data: dict[str, Any], key: str, label: str) -> str | None:
    val = data.get(key)
    if val is None:
        return None
    if not isinstance(val, str):
        raise ScalingSchemaError(f"{label}: field {key!r} must be string or null")
    return val


def _require_int(data: dict[str, Any], key: str, label: str) -> int:
    val = data.get(key)
    if isinstance(val, bool) or not isinstance(val, int):
        raise ScalingSchemaError(f"{label}: missing or non-integer field {key!r}")
    return val


def _require_float(data: dict[str, Any], key: str, label: str) -> float:
    val = data.get(key)
    if isinstance(val, bool) or not isinstance(val, int | float):
        raise ScalingSchemaError(f"{label}: missing or non-numeric field {key!r}")
    return float(val)


def _require_bool(data: dict[str, Any], key: str, label: str) -> bool:
    val = data.get(key)
    if not isinstance(val, bool):
        raise ScalingSchemaError(f"{label}: missing or non-boolean field {key!r}")
    return val


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write formatted UTF-8 JSON to `path` via same-directory temp file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text to `path`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def load_json_object(path: Path, label: str) -> dict[str, Any]:
    """Read and parse a required JSON object file, raising MissingRunArtifactError if absent."""
    path = Path(path)
    if not path.is_file():
        raise MissingRunArtifactError(f"Required {label} artifact not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ScalingSchemaError(f"{label} ({path}): invalid JSON: {exc}") from exc
    return _require_mapping(raw, f"{label} ({path})")


def assert_required_run_files(run_dir: Path, required: tuple[str, ...] = REQUIRED_RUN_FILES) -> None:
    """Hard-cutover check that every canonical run artifact exists in `run_dir`."""
    run_dir = Path(run_dir)
    missing = [name for name in required if not (run_dir / name).is_file()]
    if missing:
        raise MissingRunArtifactError(
            f"Run directory {run_dir} is missing required v1 artifact(s): {', '.join(missing)}"
        )


@dataclass(frozen=True)
class RunMeta:
    """Strict v1 metadata written to `runs/<run_id>/run_meta.json`."""

    run_id: str
    agents: int
    seed: int
    mode: Literal["no_llm_accuracy", "accuracy", "pareto"]
    min_delta_f1: float
    budget_usd: float
    world_budget_usd: float
    trial_hours: float
    agent_max_turns: int
    loop_until: str
    run_timeout_s: int
    spec_path: str
    task_dir: str
    stop_reason: str
    budget_stop: str | None
    legion_run_dir: str | None
    started_at: str
    ended_at: str
    elapsed_seconds: float
    exit_code: int
    world_spent_at_exit_usd: float
    world_budget_exhausted: bool
    backend: Literal["modal", "local"] = "modal"
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Any, *, label: str = "run_meta.json") -> RunMeta:
        d = _require_mapping(data, label)
        _require_schema_version(d, label)
        mode = _require_str(d, "mode", label)
        if mode not in VALID_MODES:
            raise ScalingSchemaError(f"{label}: invalid mode {mode!r}; expected one of {VALID_MODES}")
        backend = d.get("backend", "modal")
        if backend not in VALID_BACKENDS:
            raise ScalingSchemaError(f"{label}: invalid backend {backend!r}; expected one of {VALID_BACKENDS}")
        agents = _require_int(d, "agents", label)
        if agents < 1:
            raise ScalingSchemaError(f"{label}: agents must be >= 1, got {agents}")
        agent_max_turns = _require_int(d, "agent_max_turns", label)
        if agent_max_turns < 1:
            raise ScalingSchemaError(f"{label}: agent_max_turns must be >= 1, got {agent_max_turns}")
        return cls(
            schema_version=SCHEMA_VERSION,
            run_id=_require_str(d, "run_id", label),
            backend=backend,  # type: ignore[arg-type]
            agents=agents,
            seed=_require_int(d, "seed", label),
            mode=mode,  # type: ignore[arg-type]
            min_delta_f1=_require_float(d, "min_delta_f1", label),
            budget_usd=_require_float(d, "budget_usd", label),
            world_budget_usd=_require_float(d, "world_budget_usd", label),
            trial_hours=_require_float(d, "trial_hours", label),
            agent_max_turns=agent_max_turns,
            loop_until=_require_str(d, "loop_until", label),
            run_timeout_s=_require_int(d, "run_timeout_s", label),
            spec_path=_require_str(d, "spec_path", label),
            task_dir=_require_str(d, "task_dir", label),
            stop_reason=_require_str(d, "stop_reason", label),
            budget_stop=_optional_str(d, "budget_stop", label),
            legion_run_dir=_optional_str(d, "legion_run_dir", label),
            started_at=_require_str(d, "started_at", label),
            ended_at=_require_str(d, "ended_at", label),
            elapsed_seconds=_require_float(d, "elapsed_seconds", label),
            exit_code=_require_int(d, "exit_code", label),
            world_spent_at_exit_usd=_require_float(d, "world_spent_at_exit_usd", label),
            world_budget_exhausted=_require_bool(d, "world_budget_exhausted", label),
        )


def load_run_meta(run_dir_or_file: Path) -> RunMeta:
    path = Path(run_dir_or_file)
    if path.is_dir():
        path = path / "run_meta.json"
    return RunMeta.from_dict(load_json_object(path, "run_meta.json"), label=str(path))


def save_run_meta(path: Path, meta: RunMeta) -> None:
    atomic_write_json(path, meta.to_dict())


@dataclass(frozen=True)
class ManifestRunEntry:
    """Single run coordinate inside `scaling_manifest.json`."""

    run_id: str
    agents: int
    seed: int
    path: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Any, *, label: str = "manifest.runs[]") -> ManifestRunEntry:
        d = _require_mapping(data, label)
        agents = _require_int(d, "agents", label)
        if agents < 1:
            raise ScalingSchemaError(f"{label}: agents must be >= 1, got {agents}")
        notes = d.get("notes", "")
        if not isinstance(notes, str):
            raise ScalingSchemaError(f"{label}: notes must be string")
        return cls(
            run_id=_require_str(d, "run_id", label),
            agents=agents,
            seed=_require_int(d, "seed", label),
            path=_optional_str(d, "path", label),
            notes=notes,
        )


@dataclass(frozen=True)
class ScalingManifest:
    """Strict v1 sweep manifest tracking runs across N and seeds."""

    sweep_id: str
    model: str
    mode: Literal["no_llm_accuracy", "accuracy", "pareto"]
    min_delta_f1: float
    target_budget_usd: float
    world_budget_usd: float
    runs_dir: str = "runs"
    runs: tuple[ManifestRunEntry, ...] = ()
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["runs"] = [entry.to_dict() for entry in self.runs]
        return d

    @classmethod
    def from_dict(cls, data: Any, *, label: str = "scaling_manifest.json") -> ScalingManifest:
        d = _require_mapping(data, label)
        _require_schema_version(d, label)
        mode = _require_str(d, "mode", label)
        if mode not in VALID_MODES:
            raise ScalingSchemaError(f"{label}: invalid mode {mode!r}; expected one of {VALID_MODES}")
        raw_runs = d.get("runs")
        if not isinstance(raw_runs, list):
            raise ScalingSchemaError(f"{label}: 'runs' must be a list")
        entries = tuple(
            ManifestRunEntry.from_dict(item, label=f"{label}.runs[{i}]") for i, item in enumerate(raw_runs)
        )
        seen_ids: set[str] = set()
        seen_coords: set[tuple[int, int]] = set()
        for e in entries:
            if e.run_id in seen_ids:
                raise ScalingSchemaError(f"{label}: duplicate run_id {e.run_id!r}")
            seen_ids.add(e.run_id)
            coord = (e.agents, e.seed)
            if coord in seen_coords:
                raise ScalingSchemaError(f"{label}: duplicate (agents, seed) coordinate {coord!r}")
            seen_coords.add(coord)
        return cls(
            schema_version=SCHEMA_VERSION,
            sweep_id=_require_str(d, "sweep_id", label),
            model=_require_str(d, "model", label),
            mode=mode,  # type: ignore[arg-type]
            min_delta_f1=_require_float(d, "min_delta_f1", label),
            target_budget_usd=_require_float(d, "target_budget_usd", label),
            world_budget_usd=_require_float(d, "world_budget_usd", label),
            runs_dir=_require_str(d, "runs_dir", label),
            runs=entries,
        )


@dataclass(frozen=True)
class TestTrajectoryPoint:
    """Single chronological hidden-test checkpoint inside `test_trajectory.json`."""

    __test__ = False

    order: int
    dev_candidate_id: str
    test_candidate_id: str
    dev_ts: str
    agent: str
    parent_id: str
    commit_sha: str
    note: str
    is_baseline: bool
    is_promoted: bool
    is_dev_best: bool
    dev_combined_f1: float
    dev_presence_f1: float
    dev_span_f1: float
    test_combined_f1: float
    test_presence_f1: float
    test_span_f1: float
    test_micro_presence_f1: float
    test_micro_span_f1: float
    test_hallucination_rate: float
    test_eval_cost_usd: float
    test_usd_per_1k_docs: float
    test_p50_s: float
    test_p95_s: float
    n_docs: int
    error_count: int
    cached: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Any, *, label: str = "test_trajectory.points[]") -> TestTrajectoryPoint:
        d = _require_mapping(data, label)
        return cls(
            order=_require_int(d, "order", label),
            dev_candidate_id=_require_str(d, "dev_candidate_id", label),
            test_candidate_id=_require_str(d, "test_candidate_id", label),
            dev_ts=_require_str(d, "dev_ts", label),
            agent=_require_str(d, "agent", label),
            parent_id=_require_str(d, "parent_id", label, allow_empty=True),
            commit_sha=_require_str(d, "commit_sha", label),
            note=_require_str(d, "note", label, allow_empty=True),
            is_baseline=_require_bool(d, "is_baseline", label),
            is_promoted=_require_bool(d, "is_promoted", label),
            is_dev_best=_require_bool(d, "is_dev_best", label),
            dev_combined_f1=_require_float(d, "dev_combined_f1", label),
            dev_presence_f1=_require_float(d, "dev_presence_f1", label),
            dev_span_f1=_require_float(d, "dev_span_f1", label),
            test_combined_f1=_require_float(d, "test_combined_f1", label),
            test_presence_f1=_require_float(d, "test_presence_f1", label),
            test_span_f1=_require_float(d, "test_span_f1", label),
            test_micro_presence_f1=_require_float(d, "test_micro_presence_f1", label),
            test_micro_span_f1=_require_float(d, "test_micro_span_f1", label),
            test_hallucination_rate=_require_float(d, "test_hallucination_rate", label),
            test_eval_cost_usd=_require_float(d, "test_eval_cost_usd", label),
            test_usd_per_1k_docs=_require_float(d, "test_usd_per_1k_docs", label),
            test_p50_s=_require_float(d, "test_p50_s", label),
            test_p95_s=_require_float(d, "test_p95_s", label),
            n_docs=_require_int(d, "n_docs", label),
            error_count=_require_int(d, "error_count", label),
            cached=_require_bool(d, "cached", label),
        )


@dataclass(frozen=True)
class TestTrajectory:
    """Strict v1 hidden-test trajectory written to `runs/<run_id>/test_trajectory.json`."""

    __test__ = False

    run_id: str
    mode: Literal["no_llm_accuracy", "accuracy", "pareto"]
    min_delta_f1: float
    evaluated_at: str
    test_eval_spend_usd: float
    points: tuple[TestTrajectoryPoint, ...]
    split: Literal["test"] = "test"
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["points"] = [pt.to_dict() for pt in self.points]
        return d

    @classmethod
    def from_dict(cls, data: Any, *, label: str = "test_trajectory.json") -> TestTrajectory:
        d = _require_mapping(data, label)
        _require_schema_version(d, label)
        split = _require_str(d, "split", label)
        if split != "test":
            raise ScalingSchemaError(f"{label}: expected split='test', got {split!r}")
        mode = _require_str(d, "mode", label)
        if mode not in VALID_MODES:
            raise ScalingSchemaError(f"{label}: invalid mode {mode!r}; expected one of {VALID_MODES}")
        raw_pts = d.get("points")
        if not isinstance(raw_pts, list):
            raise ScalingSchemaError(f"{label}: 'points' must be a list")
        pts = tuple(
            TestTrajectoryPoint.from_dict(item, label=f"{label}.points[{i}]") for i, item in enumerate(raw_pts)
        )
        return cls(
            schema_version=SCHEMA_VERSION,
            run_id=_require_str(d, "run_id", label),
            split="test",
            mode=mode,  # type: ignore[arg-type]
            min_delta_f1=_require_float(d, "min_delta_f1", label),
            evaluated_at=_require_str(d, "evaluated_at", label),
            test_eval_spend_usd=_require_float(d, "test_eval_spend_usd", label),
            points=pts,
        )


def load_test_trajectory(run_dir_or_file: Path) -> TestTrajectory:
    path = Path(run_dir_or_file)
    if path.is_dir():
        path = path / "test_trajectory.json"
    return TestTrajectory.from_dict(load_json_object(path, "test_trajectory.json"), label=str(path))


def save_test_trajectory(path: Path, trajectory: TestTrajectory) -> None:
    atomic_write_json(path, trajectory.to_dict())
