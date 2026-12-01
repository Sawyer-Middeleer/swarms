"""Pure-stdlib hidden-test trajectory target selection, idempotency, and budget policy."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from scaling.schemas import TestTrajectory, TestTrajectoryPoint, is_baseline_candidate_id


@dataclass(frozen=True)
class TrajectoryTarget:
    """One chronological dev candidate selected for hidden-test scoring."""

    dev_row: dict[str, Any]
    is_baseline: bool
    is_promoted: bool
    is_dev_best: bool

    @property
    def dev_candidate_id(self) -> str:
        return str(self.dev_row["candidate_id"])

    @property
    def test_candidate_id(self) -> str:
        return f"test-{self.dev_candidate_id}"


def _is_baseline_row(row: dict[str, Any]) -> bool:
    return is_baseline_candidate_id(str(row.get("candidate_id") or ""))


def _chrono_key(row: dict[str, Any]) -> tuple[str, str]:
    return (str(row.get("ts") or ""), str(row.get("candidate_id") or ""))


def select_trajectory_targets(
    candidates: Sequence[dict[str, Any]],
    *,
    explicit_ids: Sequence[str] | None = None,
    include_dev_best: bool = True,
) -> list[TrajectoryTarget]:
    """Select chronological dev candidates from untruncated `state['candidates']`.

    Default mode selects:
      1. Baseline dev anchor (`baseline-v0`, or earliest `baseline-*` dev candidate)
      2. All `split == 'dev'` candidates with `promoted == 1`, chronologically by `(ts, candidate_id)`
      3. Optional unpromoted `#1 dev` candidate (highest `combined_f1`, tie-broken by earliest `ts`)
         tagged `is_promoted=False, is_dev_best=True`.
    """
    dev_rows = [c for c in candidates if c.get("split") == "dev"]
    by_id = {str(c["candidate_id"]): c for c in dev_rows}

    if not dev_rows:
        if explicit_ids:
            raise ValueError(f"Requested candidate_id(s) not found in dev split: {', '.join(explicit_ids)}")
        return []

    best_dev_row = max(
        dev_rows,
        key=lambda r: (float(r.get("combined_f1", 0.0)), -1 if _is_baseline_row(r) else 0),
    )
    # Deterministic earliest tie-break among max combined_f1 dev rows.
    max_f1 = float(best_dev_row.get("combined_f1", 0.0))
    tied_best = [r for r in dev_rows if abs(float(r.get("combined_f1", 0.0)) - max_f1) <= 1e-12]
    best_dev_id = str(min(tied_best, key=_chrono_key)["candidate_id"])

    if explicit_ids:
        missing = [cid for cid in explicit_ids if cid not in by_id]
        if missing:
            raise ValueError(f"Requested candidate_id(s) not found in dev split: {', '.join(missing)}")
        chosen_rows = sorted((by_id[cid] for cid in dict.fromkeys(explicit_ids)), key=_chrono_key)
        return [
            TrajectoryTarget(
                dev_row=row,
                is_baseline=_is_baseline_row(row),
                is_promoted=bool(int(row.get("promoted", 0)) == 1),
                is_dev_best=str(row["candidate_id"]) == best_dev_id,
            )
            for row in chosen_rows
        ]

    # Promoted-history mode: baseline anchor first, then chronological promoted=1 rows (+ optional #1 dev).
    baseline_row = by_id.get("baseline-v0")
    if baseline_row is None:
        baselines = sorted((r for r in dev_rows if _is_baseline_row(r)), key=_chrono_key)
        baseline_row = baselines[0] if baselines else None

    selected_ids: set[str] = set()
    ordered_rows: list[dict[str, Any]] = []

    if baseline_row is not None:
        selected_ids.add(str(baseline_row["candidate_id"]))
        ordered_rows.append(baseline_row)

    promoted_rows = sorted(
        (r for r in dev_rows if int(r.get("promoted", 0)) == 1 and str(r["candidate_id"]) not in selected_ids),
        key=_chrono_key,
    )
    for row in promoted_rows:
        cid = str(row["candidate_id"])
        selected_ids.add(cid)
        ordered_rows.append(row)

    if include_dev_best and best_dev_id not in selected_ids:
        selected_ids.add(best_dev_id)
        ordered_rows.append(by_id[best_dev_id])
        # Keep non-baseline entries in strict chronological order while keeping baseline anchor first.
        head = ordered_rows[:1] if baseline_row is not None else []
        tail = sorted(ordered_rows[1:] if baseline_row is not None else ordered_rows, key=_chrono_key)
        ordered_rows = head + tail

    return [
        TrajectoryTarget(
            dev_row=row,
            is_baseline=_is_baseline_row(row),
            is_promoted=bool(int(row.get("promoted", 0)) == 1),
            is_dev_best=str(row["candidate_id"]) == best_dev_id,
        )
        for row in ordered_rows
    ]


def partition_existing_tests(
    targets: Sequence[TrajectoryTarget],
    candidates: Sequence[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[TrajectoryTarget]]:
    """Split targets into valid cached `split == 'test'` rows (`error_count == 0`) and pending evaluations."""
    existing_test = {
        str(c["candidate_id"]): c for c in candidates if c.get("split") == "test"
    }
    cached: dict[str, dict[str, Any]] = {}
    pending: list[TrajectoryTarget] = []
    for target in targets:
        hit = existing_test.get(target.test_candidate_id)
        if hit is not None and _extract_error_count(hit) == 0:
            cached[target.dev_candidate_id] = hit
        else:
            pending.append(target)
    return cached, pending


def find_errored_tests(
    targets: Sequence[TrajectoryTarget],
    candidates: Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Return `{dev_candidate_id: test_row}` for targets with existing `split == 'test'` rows that errored."""
    existing_test = {
        str(c["candidate_id"]): c for c in candidates if c.get("split") == "test"
    }
    errored: dict[str, dict[str, Any]] = {}
    for target in targets:
        hit = existing_test.get(target.test_candidate_id)
        if hit is not None and _extract_error_count(hit) > 0:
            errored[target.dev_candidate_id] = hit
    return errored


def merge_trajectory_points(
    existing_points: Sequence[TestTrajectoryPoint],
    updated_points: Sequence[TestTrajectoryPoint],
) -> list[TestTrajectoryPoint]:
    """Merge `updated_points` into `existing_points` by `dev_candidate_id` and re-index chronologically."""
    merged: dict[str, TestTrajectoryPoint] = {p.dev_candidate_id: p for p in existing_points}
    for p in updated_points:
        merged[p.dev_candidate_id] = p
    ordered = sorted(
        merged.values(),
        key=lambda p: (0 if p.is_baseline else 1, p.dev_ts, p.dev_candidate_id),
    )
    return [p.model_copy(update={"order": idx}) for idx, p in enumerate(ordered)]


def compute_budget_bump(
    *,
    remaining_usd: float,
    headroom_usd: float,
    bump_step_usd: float,
) -> float:
    """Return `bump_step_usd` whenever remaining World headroom drops below `headroom_usd`."""
    if remaining_usd < headroom_usd:
        return round(max(0.0, float(bump_step_usd)), 6)
    return 0.0


def _extract_error_count(test_row: dict[str, Any]) -> int:
    if "error_count" in test_row and test_row["error_count"] is not None:
        return int(test_row["error_count"])
    details = test_row.get("details")
    if isinstance(details, dict) and details.get("error_count") is not None:
        return int(details["error_count"])
    return 0


def make_trajectory_point(
    target: TrajectoryTarget,
    test_row: dict[str, Any],
    *,
    order: int,
    cached: bool,
) -> TestTrajectoryPoint:
    """Combine a dev target row and its hidden-test evaluation result into a v1 point."""
    dev = target.dev_row
    return TestTrajectoryPoint(
        order=order,
        dev_candidate_id=target.dev_candidate_id,
        test_candidate_id=str(test_row.get("candidate_id") or target.test_candidate_id),
        dev_ts=str(dev.get("ts") or ""),
        agent=str(dev.get("agent") or "unknown"),
        parent_id=str(dev.get("parent_id") or ""),
        commit_sha=str(dev.get("commit_sha") or test_row.get("commit_sha") or ""),
        note=str(dev.get("note") or ""),
        is_baseline=target.is_baseline,
        is_promoted=target.is_promoted,
        is_dev_best=target.is_dev_best,
        dev_combined_f1=float(dev.get("combined_f1", 0.0)),
        dev_presence_f1=float(dev.get("presence_f1", 0.0)),
        dev_span_f1=float(dev.get("span_f1", 0.0)),
        test_combined_f1=float(test_row.get("combined_f1", 0.0)),
        test_presence_f1=float(test_row.get("presence_f1", 0.0)),
        test_span_f1=float(test_row.get("span_f1", 0.0)),
        test_micro_presence_f1=float(test_row.get("micro_presence_f1", 0.0)),
        test_micro_span_f1=float(test_row.get("micro_span_f1", 0.0)),
        test_hallucination_rate=float(test_row.get("hallucination_rate", 0.0)),
        test_eval_cost_usd=float(test_row.get("eval_cost_usd", 0.0)),
        test_usd_per_1k_docs=float(test_row.get("usd_per_1k_docs", 0.0)),
        test_p50_s=float(test_row.get("p50_s", 0.0)),
        test_p95_s=float(test_row.get("p95_s", 0.0)),
        n_docs=int(test_row.get("n_docs", 0)),
        error_count=_extract_error_count(test_row),
        cached=cached,
    )


def build_test_trajectory(
    *,
    run_id: str,
    mode: str,
    min_delta_f1: float,
    points: Sequence[TestTrajectoryPoint],
    evaluated_at: str,
) -> TestTrajectory:
    """Assemble a strict v1 `TestTrajectory` ordered by `point.order`."""
    ordered = tuple(sorted(points, key=lambda p: p.order))
    total_spend = round(sum(p.test_eval_cost_usd for p in ordered), 6)
    return TestTrajectory(
        run_id=run_id,
        mode=mode,  # type: ignore[arg-type]
        min_delta_f1=float(min_delta_f1),
        evaluated_at=evaluated_at,
        test_eval_spend_usd=total_spend,
        points=ordered,
    )
