"""Single-owner `scaling_manifest.json` loader, validator, and atomic upserter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from scaling.schemas import (
    SCHEMA_VERSION,
    ManifestRunEntry,
    RunMeta,
    ScalingManifest,
    ScalingSchemaError,
    assert_required_run_files,
    atomic_write_json,
    load_json_object,
    load_run_meta,
)


def load_manifest(path: Path) -> ScalingManifest:
    """Load and strictly validate `scaling_manifest.json`."""
    path = Path(path)
    return ScalingManifest.from_dict(load_json_object(path, "scaling_manifest.json"), label=str(path))


def save_manifest(path: Path, manifest: ScalingManifest) -> None:
    """Atomically write `scaling_manifest.json`."""
    atomic_write_json(path, manifest.to_dict())


def resolve_run_dir(manifest: ScalingManifest, entry: ManifestRunEntry, manifest_path: Path) -> Path:
    """Resolve an entry's run directory relative to the manifest's parent directory."""
    base = Path(manifest_path).resolve().parent
    if entry.path:
        p = Path(entry.path)
        return p if p.is_absolute() else (base / p).resolve()
    runs_dir = Path(manifest.runs_dir)
    root = runs_dir if runs_dir.is_absolute() else (base / runs_dir).resolve()
    return (root / entry.run_id).resolve()


def upsert_manifest_run(
    path: Path,
    entry: ManifestRunEntry,
    *,
    defaults: dict[str, Any] | None = None,
) -> ScalingManifest:
    """Create or update `scaling_manifest.json` atomically with `entry`.

    Updates existing entry with matching `run_id` idempotently; raises `ScalingSchemaError`
    if a different `run_id` already owns the same `(agents, seed)` coordinate.
    """
    path = Path(path)
    if path.is_file():
        manifest = load_manifest(path)
        runs = list(manifest.runs)
        replaced = False
        for i, existing in enumerate(runs):
            if existing.run_id == entry.run_id:
                runs[i] = entry
                replaced = True
                break
            if (existing.agents, existing.seed) == (entry.agents, entry.seed):
                raise ScalingSchemaError(
                    f"Manifest {path}: coordinate (agents={entry.agents}, seed={entry.seed}) "
                    f"already owned by run_id={existing.run_id!r}"
                )
        if not replaced:
            runs.append(entry)
        runs.sort(key=lambda r: (r.agents, r.seed, r.run_id))
        updated = ScalingManifest(
            schema_version=SCHEMA_VERSION,
            sweep_id=manifest.sweep_id,
            model=manifest.model,
            mode=manifest.mode,
            min_delta_f1=manifest.min_delta_f1,
            target_budget_usd=manifest.target_budget_usd,
            world_budget_usd=manifest.world_budget_usd,
            runs_dir=manifest.runs_dir,
            runs=tuple(runs),
        )
    else:
        cfg = dict(defaults or {})
        updated = ScalingManifest.from_dict(
            {
                "schema_version": SCHEMA_VERSION,
                "sweep_id": cfg.get("sweep_id", path.stem),
                "model": cfg.get("model", "thinkingmachines/inkling-2-mini"),
                "mode": cfg.get("mode", "no_llm_accuracy"),
                "min_delta_f1": float(cfg.get("min_delta_f1", 0.005)),
                "target_budget_usd": float(cfg.get("target_budget_usd", 2.0)),
                "world_budget_usd": float(cfg.get("world_budget_usd", 15.0)),
                "runs_dir": cfg.get("runs_dir", "runs"),
                "runs": [entry.to_dict()],
            },
            label=str(path),
        )
    save_manifest(path, updated)
    return updated


def validate_manifest_runs(
    manifest: ScalingManifest,
    manifest_path: Path,
) -> list[tuple[ManifestRunEntry, Path, RunMeta]]:
    """Hard-cutover validation of every run in `manifest`.

    Verifies all 7 canonical artifacts exist and cross-checks `run_meta.json` coordinates
    against the manifest entry.
    """
    results: list[tuple[ManifestRunEntry, Path, RunMeta]] = []
    for entry in manifest.runs:
        run_dir = resolve_run_dir(manifest, entry, manifest_path)
        assert_required_run_files(run_dir)
        meta = load_run_meta(run_dir)
        if meta.run_id != entry.run_id:
            raise ScalingSchemaError(
                f"Run {run_dir}: run_meta.run_id={meta.run_id!r} != manifest run_id={entry.run_id!r}"
            )
        if meta.agents != entry.agents or meta.seed != entry.seed:
            raise ScalingSchemaError(
                f"Run {entry.run_id}: run_meta (agents={meta.agents}, seed={meta.seed}) "
                f"!= manifest (agents={entry.agents}, seed={entry.seed})"
            )
        results.append((entry, run_dir, meta))
    return results
