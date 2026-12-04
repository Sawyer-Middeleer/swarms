"""Single-owner v1 schemas and strict JSON loaders/writers for the scaling harness.

Hard cutover: every artifact must carry `schema_version == 1` and all required fields.
Missing files raise `MissingRunArtifactError`; invalid/incompatible payloads raise
`ScalingSchemaError`.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
    field_validator,
    model_validator,
)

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


def is_baseline_candidate_id(candidate_id: str | None) -> bool:
    """Return True for any baseline anchor candidate_id (`baseline-v0`, `baseline-v1`, etc.)."""
    return bool(candidate_id) and str(candidate_id).startswith("baseline-")


def _non_empty_str(val: str) -> str:
    if not val.strip():
        raise ValueError("must be non-empty")
    return val


NonEmptyStr = Annotated[StrictStr, AfterValidator(_non_empty_str)]
PositiveInt = Annotated[StrictInt, Field(ge=1)]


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


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write formatted UTF-8 JSON to `path` via `atomic_write_text`."""
    atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def load_json_object(path: Path, label: str) -> dict[str, Any]:
    """Read and parse a required JSON object file, raising MissingRunArtifactError if absent."""
    path = Path(path)
    if not path.is_file():
        raise MissingRunArtifactError(f"Required {label} artifact not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ScalingSchemaError(f"{label} ({path}): invalid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ScalingSchemaError(f"{label} ({path}): expected JSON object, got {type(raw).__name__}")
    return raw


def assert_required_run_files(run_dir: Path, required: tuple[str, ...] = REQUIRED_RUN_FILES) -> None:
    """Hard-cutover check that every canonical run artifact exists in `run_dir`."""
    run_dir = Path(run_dir)
    missing = [name for name in required if not (run_dir / name).is_file()]
    if missing:
        raise MissingRunArtifactError(
            f"Run directory {run_dir} is missing required v1 artifact(s): {', '.join(missing)}"
        )


class _StrictSchema(BaseModel):
    model_config = ConfigDict(frozen=True)

    @classmethod
    def from_dict(cls, data: Any, *, label: str | None = None) -> Self:
        tag = label or cls.__name__
        if not isinstance(data, dict):
            raise ScalingSchemaError(f"{tag}: expected JSON object, got {type(data).__name__}")
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            raise ScalingSchemaError(f"{tag}: {exc}") from exc


class RunMeta(_StrictSchema):
    """Strict v1 metadata written to `runs/<run_id>/run_meta.json`."""

    run_id: NonEmptyStr
    agents: PositiveInt
    seed: StrictInt
    mode: Literal["no_llm_accuracy", "accuracy", "pareto"]
    min_delta_f1: StrictFloat
    budget_usd: StrictFloat
    world_budget_usd: StrictFloat
    trial_hours: StrictFloat
    agent_max_turns: PositiveInt
    loop_until: NonEmptyStr
    run_timeout_s: StrictInt
    spec_path: NonEmptyStr
    task_dir: NonEmptyStr
    stop_reason: NonEmptyStr
    budget_stop: StrictStr | None
    legion_run_dir: StrictStr | None
    started_at: NonEmptyStr
    ended_at: NonEmptyStr
    elapsed_seconds: StrictFloat
    exit_code: StrictInt
    world_spent_at_exit_usd: StrictFloat
    world_budget_exhausted: StrictBool
    backend: Literal["modal", "local"] = "modal"
    schema_version: Literal[1] = SCHEMA_VERSION

    @field_validator("schema_version", mode="before")
    @classmethod
    def _validate_schema_version(cls, v: Any) -> int:
        if isinstance(v, bool) or v != SCHEMA_VERSION:
            raise ValueError(f"expected schema_version={SCHEMA_VERSION}, got {v!r}")
        return SCHEMA_VERSION


def load_run_meta(run_dir_or_file: Path) -> RunMeta:
    path = Path(run_dir_or_file)
    if path.is_dir():
        path = path / "run_meta.json"
    return RunMeta.from_dict(load_json_object(path, "run_meta.json"), label=str(path))


def save_run_meta(path: Path, meta: RunMeta) -> None:
    atomic_write_json(path, meta.model_dump(mode="json"))


class ManifestRunEntry(_StrictSchema):
    """Single run coordinate inside `scaling_manifest.json`."""

    run_id: NonEmptyStr
    agents: PositiveInt
    seed: StrictInt
    path: StrictStr | None = None
    notes: StrictStr = ""


class ScalingManifest(_StrictSchema):
    """Strict v1 sweep manifest tracking runs across N and seeds."""

    sweep_id: NonEmptyStr
    model: NonEmptyStr
    mode: Literal["no_llm_accuracy", "accuracy", "pareto"]
    min_delta_f1: StrictFloat
    target_budget_usd: StrictFloat
    world_budget_usd: StrictFloat
    runs_dir: NonEmptyStr = "runs"
    runs: tuple[ManifestRunEntry, ...] = ()
    schema_version: Literal[1] = SCHEMA_VERSION

    @field_validator("schema_version", mode="before")
    @classmethod
    def _validate_schema_version(cls, v: Any) -> int:
        if isinstance(v, bool) or v != SCHEMA_VERSION:
            raise ValueError(f"expected schema_version={SCHEMA_VERSION}, got {v!r}")
        return SCHEMA_VERSION

    @model_validator(mode="after")
    def _validate_unique_runs(self) -> Self:
        seen_ids: set[str] = set()
        seen_coords: set[tuple[int, int]] = set()
        for e in self.runs:
            if e.run_id in seen_ids:
                raise ValueError(f"duplicate run_id {e.run_id!r}")
            seen_ids.add(e.run_id)
            coord = (e.agents, e.seed)
            if coord in seen_coords:
                raise ValueError(f"duplicate (agents, seed) coordinate {coord!r}")
            seen_coords.add(coord)
        return self


class TestTrajectoryPoint(_StrictSchema):
    """Single chronological hidden-test checkpoint inside `test_trajectory.json`."""

    __test__: ClassVar[bool] = False

    order: StrictInt
    dev_candidate_id: NonEmptyStr
    test_candidate_id: NonEmptyStr
    dev_ts: NonEmptyStr
    agent: NonEmptyStr
    parent_id: StrictStr
    commit_sha: NonEmptyStr
    note: StrictStr
    is_baseline: StrictBool
    is_promoted: StrictBool
    is_dev_best: StrictBool
    dev_combined_f1: StrictFloat
    dev_presence_f1: StrictFloat
    dev_span_f1: StrictFloat
    test_combined_f1: StrictFloat
    test_presence_f1: StrictFloat
    test_span_f1: StrictFloat
    test_micro_presence_f1: StrictFloat
    test_micro_span_f1: StrictFloat
    test_hallucination_rate: StrictFloat
    test_eval_cost_usd: StrictFloat
    test_usd_per_1k_docs: StrictFloat
    test_p50_s: StrictFloat
    test_p95_s: StrictFloat
    n_docs: StrictInt
    error_count: StrictInt
    cached: StrictBool


class TestTrajectory(_StrictSchema):
    """Strict v1 hidden-test trajectory written to `runs/<run_id>/test_trajectory.json`."""

    __test__: ClassVar[bool] = False

    run_id: NonEmptyStr
    mode: Literal["no_llm_accuracy", "accuracy", "pareto"]
    min_delta_f1: StrictFloat
    evaluated_at: NonEmptyStr
    test_eval_spend_usd: StrictFloat
    points: tuple[TestTrajectoryPoint, ...]
    split: Literal["test"] = "test"
    schema_version: Literal[1] = SCHEMA_VERSION

    @field_validator("schema_version", mode="before")
    @classmethod
    def _validate_schema_version(cls, v: Any) -> int:
        if isinstance(v, bool) or v != SCHEMA_VERSION:
            raise ValueError(f"expected schema_version={SCHEMA_VERSION}, got {v!r}")
        return SCHEMA_VERSION

    @field_validator("split", mode="before")
    @classmethod
    def _validate_split(cls, v: Any) -> str:
        if not isinstance(v, str) or v != "test":
            raise ValueError(f"expected split='test', got {v!r}")
        return "test"


def load_test_trajectory(run_dir_or_file: Path) -> TestTrajectory:
    path = Path(run_dir_or_file)
    if path.is_dir():
        path = path / "test_trajectory.json"
    return TestTrajectory.from_dict(load_json_object(path, "test_trajectory.json"), label=str(path))


def save_test_trajectory(path: Path, trajectory: TestTrajectory) -> None:
    atomic_write_json(path, trajectory.model_dump(mode="json"))
