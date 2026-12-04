"""Turn-level Legion token/cost ledger and World spend alignment (pure stdlib).

Replicates `legion/controller/health.py` and `legion/controller/prices.py` exact
token/pricing semantics, verifies checksum parity against `legion_run.json`, prorates
in-flight turns across `[turn_started, turn_ended]` to prevent mid-turn `T=0` collapse,
and aligns World `spend_ledger` (excluding post-run `split == 'test'` rows) with
unbiased incumbent `current_main_test_f1` trajectories.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from scaling.schemas import (
    SCHEMA_VERSION,
    MissingRunArtifactError,
    RunMeta,
    assert_required_run_files,
    is_baseline_candidate_id,
    load_json_object,
    load_run_meta,
    load_test_trajectory,
)

DEFAULT_MODEL = "default"
DEFAULT_PRICE_ROW = (15.0, 75.0, 1.5, 18.75)

# Matches legion/controller/health.py:TOKEN_FIELDS (snake_case + Pi camelCase).
_TOKEN_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "input": ("input",),
    "output": ("output",),
    "cache_read": ("cache_read", "cacheRead"),
    "cache_write": ("cache_write", "cacheWrite"),
    "reasoning": ("reasoning",),
}

TIMELINE_REQUIRED_FILES: tuple[str, ...] = (
    "run_meta.json",
    "legion_run.json",
    "legion_events.jsonl",
    "events.jsonl",
    "export.json",
    "test_trajectory.json",
)


class TimelineIntegrityError(ValueError):
    """Raised when reconstructed Legion token/USD totals fail checksum against `legion_run.json`."""


def parse_iso_epoch(ts: str) -> float:
    """Parse an ISO-8601 timestamp (supporting trailing 'Z') to UTC epoch seconds."""
    dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


@dataclass(frozen=True)
class TokenCounts:
    """Per-model or aggregated token counters matching `legion.models.TokenUsage`."""

    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0
    reasoning: int = 0

    @property
    def total_tokens(self) -> int:
        """Total billable tokens (`reasoning` is already inside `output` per Legion/Pi)."""
        return self.input + self.output + self.cache_read + self.cache_write

    def is_nonzero(self) -> bool:
        return bool(self.input or self.output or self.cache_read or self.cache_write or self.reasoning)

    def __add__(self, other: TokenCounts) -> TokenCounts:
        return TokenCounts(
            input=self.input + other.input,
            output=self.output + other.output,
            cache_read=self.cache_read + other.cache_read,
            cache_write=self.cache_write + other.cache_write,
            reasoning=self.reasoning + other.reasoning,
        )

    def __sub__(self, other: TokenCounts) -> TokenCounts:
        return TokenCounts(
            input=self.input - other.input,
            output=self.output - other.output,
            cache_read=self.cache_read - other.cache_read,
            cache_write=self.cache_write - other.cache_write,
            reasoning=self.reasoning - other.reasoning,
        )


@dataclass(frozen=True)
class ModelPrice:
    """USD per 1M tokens (`cache_write` defaults to `input` for pinned 3-element rows)."""

    input: float
    output: float
    cache_read: float
    cache_write: float


@dataclass(frozen=True)
class TurnSpendSegment:
    """One attributed turn's token and USD spend spanning `[start_ts, end_ts]`."""

    agent: str
    model: str
    start_ts: float
    end_ts: float
    tokens: TokenCounts
    usd: float
    source: Literal["turn_total", "message_fallback", "eof_flush"]


@dataclass(frozen=True)
class TimelineIntegrity:
    """Checksum, overshoot, cache share, and clock-skew audit for a run timeline."""

    checksum_ok: bool
    parsed_tokens: TokenCounts
    reported_tokens: TokenCounts
    token_delta: TokenCounts
    parsed_agent_usd: float
    reported_agent_usd: float
    usd_delta: float
    budget_overshoot_ratio: float
    cache_read_share: float
    world_budget_utilization: float
    attribution_mode: Literal["subturn_linear", "discrete_turn_end"]
    clock_skew_warning: str | None
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class AlignedEvent:
    """Single World optimization checkpoint aligned to cumulative agent & World compute."""

    ts: str
    ts_epoch: float
    wall_seconds: float
    kind: Literal["baseline", "evaluate", "train_artifact"]
    split: str
    candidate_id: str | None
    artifact_name: str | None
    agent: str
    is_baseline: bool
    is_promoted: bool
    is_dev_best: bool
    dev_combined_f1: float | None
    test_combined_f1: float | None
    running_best_dev_f1: float
    current_main_test_f1: float
    best_seen_test_f1: float
    agent_input_tokens: int
    agent_output_tokens: int
    agent_cached_tokens: int
    agent_cache_write_tokens: int
    agent_total_tokens: int
    agent_usd: float
    world_usd: float
    total_usd: float


@dataclass(frozen=True)
class RunTimeline:
    """Complete verified timeline for one archived sweep run."""

    run_meta: RunMeta
    t0_ts: str
    integrity: TimelineIntegrity
    turn_segments: tuple[TurnSpendSegment, ...]
    events: tuple[AlignedEvent, ...]
    final_agent_tokens: int
    final_agent_usd: float
    final_world_usd: float
    final_total_usd: float
    final_wall_seconds: float
    schema_version: int = SCHEMA_VERSION


def _extract_tokens(raw: Mapping[str, Any] | None) -> TokenCounts:
    if not isinstance(raw, Mapping):
        return TokenCounts()
    vals: dict[str, int] = {}
    for canonical, aliases in _TOKEN_FIELD_ALIASES.items():
        v = 0
        for key in aliases:
            if key in raw and raw[key] is not None:
                try:
                    v = int(raw[key])
                except (TypeError, ValueError):
                    v = 0
                break
        vals[canonical] = max(0, v)
    return TokenCounts(**vals)


def _pinned_price(row: Sequence[float]) -> ModelPrice:
    """Convert `[input, output, cached]` USD/1M -> `ModelPrice` (`cache_write = input`)."""
    return ModelPrice(
        input=float(row[0]),
        output=float(row[1]),
        cache_read=float(row[2]),
        cache_write=float(row[0]),
    )


def price_for_model(model: str, table: Mapping[str, ModelPrice]) -> ModelPrice:
    """Replicate `legion/controller/prices.py:price_for` lookup order exactly."""
    ids = [model, model.split("/", 1)[1]] if "/" in model else [model]
    for m in ids:
        if m in table:
            return table[m]
    prefixes = [k for k in table if k != DEFAULT_MODEL and any(m.startswith(k) for m in ids)]
    if prefixes:
        return table[max(prefixes, key=len)]
    return table.get(DEFAULT_MODEL, ModelPrice(*DEFAULT_PRICE_ROW))


def compute_tokens_cost_usd(tokens: TokenCounts, price: ModelPrice) -> float:
    """Compute unrounded USD cost for one model's token counts (`reasoning` not billed extra)."""
    return (
        tokens.input * price.input
        + tokens.output * price.output
        + tokens.cache_read * price.cache_read
        + tokens.cache_write * price.cache_write
    ) / 1_000_000.0


def extract_price_tables(
    legion_run: Mapping[str, Any],
) -> tuple[dict[str, dict[str, ModelPrice]], dict[str, str]]:
    """Extract per-agent-type price tables and `agent_name -> agent_type` map from `legion_run.json`."""
    default_table: dict[str, ModelPrice] = {DEFAULT_MODEL: ModelPrice(*DEFAULT_PRICE_ROW)}
    spec = legion_run.get("spec") if isinstance(legion_run.get("spec"), Mapping) else {}
    top_pricing = spec.get("pricing")
    top_model = spec.get("model")
    has_top = isinstance(top_pricing, list) and len(top_pricing) == 3 and isinstance(top_model, str) and bool(top_model)
    if has_top:
        default_table[top_model] = _pinned_price(top_pricing)

    extracted_types: dict[str, tuple[str, ModelPrice]] = {}
    types_doc = spec.get("types") if isinstance(spec.get("types"), Mapping) else {}
    for type_name, tspec in types_doc.items():
        if not isinstance(tspec, Mapping):
            continue
        mid: str | None = None
        prow: Any = None
        resolved = tspec.get("resolved_model")
        if isinstance(resolved, Mapping):
            r_prow = resolved.get("pricing")
            if isinstance(r_prow, list) and len(r_prow) == 3:
                r_mid = resolved.get("model_id") or tspec.get("model") or top_model
                if isinstance(r_mid, str) and r_mid:
                    mid = r_mid
                    prow = r_prow
        if mid is None and isinstance(tspec.get("pricing"), list) and len(tspec["pricing"]) == 3:
            t_mid = tspec.get("model") or top_model
            if isinstance(t_mid, str) and t_mid:
                mid = t_mid
                prow = tspec["pricing"]
        if mid is not None and prow is not None:
            extracted_types[str(type_name)] = (mid, _pinned_price(prow))

    if not has_top and extracted_types:
        by_model: dict[str, set[ModelPrice]] = {}
        for mid, price in extracted_types.values():
            by_model.setdefault(mid, set()).add(price)
        for mid, price_set in by_model.items():
            if len(price_set) == 1:
                default_table[mid] = next(iter(price_set))

    type_tables: dict[str, dict[str, ModelPrice]] = {"__default__": default_table}
    for type_name, tspec in types_doc.items():
        if not isinstance(tspec, Mapping):
            continue
        table = dict(default_table)
        entry = extracted_types.get(str(type_name))
        if entry is not None:
            table[entry[0]] = entry[1]
        type_tables[str(type_name)] = table

    agent_types: dict[str, str] = {}
    for bucket in ("agents", "removed_agents"):
        rows = legion_run.get(bucket)
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, Mapping) and row.get("name") and row.get("type"):
                    agent_types[str(row["name"])] = str(row["type"])

    return type_tables, agent_types


def _sum_reported_tokens(legion_run: Mapping[str, Any]) -> TokenCounts:
    total = TokenCounts()
    totals_doc = legion_run.get("totals") if isinstance(legion_run.get("totals"), Mapping) else {}
    tok_map = totals_doc.get("tokens") if isinstance(totals_doc.get("tokens"), Mapping) else {}
    for raw_u in tok_map.values():
        total = total + _extract_tokens(raw_u)
    removed = legion_run.get("removed_agents")
    if isinstance(removed, list):
        for r in removed:
            if isinstance(r, Mapping) and isinstance(r.get("tokens"), Mapping):
                for raw_u in r["tokens"].values():
                    total = total + _extract_tokens(raw_u)
    return total


def parse_legion_turn_segments(
    legion_events_path: Path,
    legion_run: Mapping[str, Any],
    *,
    usd_tol_abs: float = 0.02,
    usd_tol_rel: float = 0.01,
) -> tuple[list[TurnSpendSegment], TimelineIntegrity]:
    """Parse `legion_events.jsonl` with exact `health.py` + `prices.py` semantics and checksum."""
    path = Path(legion_events_path)
    if not path.is_file():
        raise MissingRunArtifactError(f"Required legion_events.jsonl not found: {path}")

    type_tables, agent_types = extract_price_tables(legion_run)
    default_table = type_tables["__default__"]

    def _table_for(agent: str) -> Mapping[str, ModelPrice]:
        atype = agent_types.get(agent)
        if atype and atype in type_tables:
            return type_tables[atype]
        return default_table

    # Read and sort stably by timestamp so event replay matches chronological time.
    raw_events: list[tuple[float, int, dict[str, Any]]] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        ev = json.loads(stripped)
        ts_str = ev.get("ts")
        ts_val = parse_iso_epoch(ts_str) if ts_str else 0.0
        raw_events.append((ts_val, idx, ev))
    raw_events.sort(key=lambda item: (item[0], item[1]))

    turn_start: dict[str, float] = {}
    held_usage: dict[str, dict[str, TokenCounts]] = {}
    held_last_ts: dict[str, float] = {}
    segments: list[TurnSpendSegment] = []

    def _emit_models(
        agent: str,
        models_map: Mapping[str, TokenCounts],
        start_ts: float,
        end_ts: float,
        source: Literal["turn_total", "message_fallback", "eof_flush"],
    ) -> None:
        table = _table_for(agent)
        s_ts = min(start_ts, end_ts)
        for model, counts in models_map.items():
            if not counts.is_nonzero():
                continue
            price = price_for_model(model, table)
            usd = compute_tokens_cost_usd(counts, price)
            segments.append(
                TurnSpendSegment(
                    agent=agent,
                    model=model,
                    start_ts=s_ts,
                    end_ts=end_ts,
                    tokens=counts,
                    usd=usd,
                    source=source,
                )
            )

    for ts_val, _, ev in raw_events:
        agent = str(ev.get("agent") or "")
        if not agent:
            continue
        ev_type = str(ev.get("type") or "")
        data = ev.get("data") if isinstance(ev.get("data"), Mapping) else {}

        if ev_type == "message":
            msg = data.get("message") if isinstance(data.get("message"), Mapping) else {}
            if msg.get("role") == "assistant" and isinstance(msg.get("usage"), Mapping):
                model = str(msg.get("model") or "unknown")
                u = _extract_tokens(msg["usage"])
                if u.is_nonzero():
                    bucket = held_usage.setdefault(agent, {})
                    bucket[model] = bucket.get(model, TokenCounts()) + u
                    held_last_ts[agent] = ts_val
        elif ev_type in ("turn_ended", "turn_interrupted"):
            held = held_usage.pop(agent, {})
            held_last_ts.pop(agent, None)
            s_ts = turn_start.pop(agent, ts_val)
            payload = data.get("data") if isinstance(data.get("data"), Mapping) else {}
            raw_tokens = payload.get("tokens") if isinstance(payload.get("tokens"), Mapping) else {}
            turn_models = {str(m): _extract_tokens(u) for m, u in raw_tokens.items()}
            if any(c.is_nonzero() for c in turn_models.values()):
                _emit_models(agent, turn_models, s_ts, ts_val, "turn_total")
            elif held:
                _emit_models(agent, held, s_ts, ts_val, "message_fallback")
        elif ev_type == "turn_started" or ev_type.startswith("session_"):
            held = held_usage.pop(agent, {})
            prev_end = held_last_ts.pop(agent, ts_val)
            prev_start = min(turn_start.pop(agent, prev_end), prev_end)
            if held:
                _emit_models(agent, held, prev_start, prev_end, "message_fallback")
            if ev_type == "turn_started":
                turn_start[agent] = ts_val

    # Flush any orphaned assistant message usage from turns killed during shutdown grace.
    for agent, held in list(held_usage.items()):
        if not held:
            continue
        end_ts = held_last_ts.get(agent, turn_start.get(agent, 0.0))
        s_ts = turn_start.get(agent, end_ts)
        _emit_models(agent, held, s_ts, end_ts, "eof_flush")

    segments.sort(key=lambda s: (s.end_ts, s.start_ts, s.agent, s.model))

    parsed_tokens = TokenCounts()
    parsed_usd_raw = 0.0
    non_eof_tokens = TokenCounts()
    non_eof_usd_raw = 0.0
    for seg in segments:
        parsed_tokens = parsed_tokens + seg.tokens
        parsed_usd_raw += seg.usd
        if seg.source != "eof_flush":
            non_eof_tokens = non_eof_tokens + seg.tokens
            non_eof_usd_raw += seg.usd
    parsed_usd = round(parsed_usd_raw, 6)
    non_eof_usd = round(non_eof_usd_raw, 6)

    reported_tokens = _sum_reported_tokens(legion_run)
    totals_doc = legion_run.get("totals") if isinstance(legion_run.get("totals"), Mapping) else {}
    reported_usd = round(float(totals_doc.get("cost_usd", 0.0)), 6)

    token_delta = parsed_tokens - reported_tokens
    usd_delta = round(parsed_usd - reported_usd, 6)
    non_eof_token_delta = non_eof_tokens - reported_tokens
    non_eof_usd_delta = round(non_eof_usd - reported_usd, 6)

    usd_tol = max(usd_tol_abs, usd_tol_rel * abs(reported_usd))
    non_eof_usd_ok = abs(non_eof_usd_delta) <= usd_tol
    non_eof_tok_ok = (
        non_eof_token_delta.input == 0
        and non_eof_token_delta.output == 0
        and non_eof_token_delta.cache_read == 0
        and non_eof_token_delta.cache_write == 0
    )
    total_usd_ok = abs(usd_delta) <= usd_tol
    total_tok_ok = (
        token_delta.input == 0
        and token_delta.output == 0
        and token_delta.cache_read == 0
        and token_delta.cache_write == 0
    )
    has_eof_flushes = any(s.source == "eof_flush" for s in segments)
    eof_total_matched = has_eof_flushes and total_tok_ok and total_usd_ok
    checksum_ok = (non_eof_usd_ok and non_eof_tok_ok) or eof_total_matched

    warnings: list[str] = []
    if has_eof_flushes:
        warnings.append("Flushed assistant message usage from turn(s) cut off at EOF.")
    if not checksum_ok:
        if not non_eof_tok_ok and not (has_eof_flushes and total_tok_ok):
            warnings.append(
                "Token delta (non-EOF) vs legion_run.json totals: "
                f"input={non_eof_token_delta.input}, output={non_eof_token_delta.output}, "
                f"cache_read={non_eof_token_delta.cache_read}, cache_write={non_eof_token_delta.cache_write}"
            )
        if not non_eof_usd_ok and not (has_eof_flushes and total_usd_ok):
            warnings.append(
                f"Agent USD delta (non-EOF) vs legion_run.json totals: non_eof=${non_eof_usd:.6f}, "
                f"reported=${reported_usd:.6f} (delta=${non_eof_usd_delta:+.6f}, tol=${usd_tol:.6f})"
            )

    cache_read_share = round(parsed_tokens.cache_read / max(1, parsed_tokens.total_tokens), 6)
    integrity = TimelineIntegrity(
        checksum_ok=checksum_ok,
        parsed_tokens=parsed_tokens,
        reported_tokens=reported_tokens,
        token_delta=token_delta,
        parsed_agent_usd=parsed_usd,
        reported_agent_usd=reported_usd,
        usd_delta=usd_delta,
        budget_overshoot_ratio=0.0,
        cache_read_share=cache_read_share,
        world_budget_utilization=0.0,
        attribution_mode="subturn_linear",
        clock_skew_warning=None,
        warnings=tuple(warnings),
    )
    return segments, integrity


def cumulative_agent_spend_at(
    segments: Sequence[TurnSpendSegment],
    ts_epoch: float,
    *,
    prorate_subturn: bool = True,
) -> tuple[TokenCounts, float]:
    """Evaluate cumulative `(TokenCounts, agent_usd)` at `ts_epoch` (monotonically non-decreasing)."""
    in_tok = 0.0
    out_tok = 0.0
    cr_tok = 0.0
    cw_tok = 0.0
    reas_tok = 0.0
    usd = 0.0

    for seg in segments:
        if seg.end_ts <= ts_epoch:
            w = 1.0
        elif not prorate_subturn or seg.start_ts >= ts_epoch or seg.end_ts <= seg.start_ts:
            continue
        else:
            w = (ts_epoch - seg.start_ts) / (seg.end_ts - seg.start_ts)

        in_tok += seg.tokens.input * w
        out_tok += seg.tokens.output * w
        cr_tok += seg.tokens.cache_read * w
        cw_tok += seg.tokens.cache_write * w
        reas_tok += seg.tokens.reasoning * w
        usd += seg.usd * w

    counts = TokenCounts(
        input=int(round(in_tok)),
        output=int(round(out_tok)),
        cache_read=int(round(cr_tok)),
        cache_write=int(round(cw_tok)),
        reasoning=int(round(reas_tok)),
    )
    return counts, round(usd, 6)


def iter_opt_world_spend_rows(export_doc: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Return `spend_ledger` rows belonging to optimization (`dev`/`smoke`/training), excluding `test` evals."""
    test_eval_ids = {
        str(c["candidate_id"])
        for c in (export_doc.get("candidates") or [])
        if isinstance(c, Mapping) and c.get("split") == "test" and c.get("candidate_id")
    }
    kept: list[Mapping[str, Any]] = []
    for row in export_doc.get("spend_ledger") or []:
        if not isinstance(row, Mapping):
            continue
        eval_id = str(row.get("eval_id") or "")
        if eval_id in test_eval_ids or eval_id.startswith("test-"):
            continue
        kept.append(row)
    return kept


def sum_opt_world_spend_usd(export_doc: Mapping[str, Any]) -> float | None:
    """Sum optimization-only World `spend_ledger` rows; return None if `spend_ledger` is absent."""
    if not isinstance(export_doc.get("spend_ledger"), list):
        return None
    total = sum(float(row.get("cost_usd", 0.0)) for row in iter_opt_world_spend_rows(export_doc))
    return round(total, 6)


def _load_filtered_world_spend_ledger(export_doc: Mapping[str, Any]) -> list[tuple[float, float]]:
    """Return sorted `(ts_epoch, cost_usd)` from `spend_ledger` excluding post-run `test` evals."""
    rows: list[tuple[float, float]] = []
    for row in iter_opt_world_spend_rows(export_doc):
        ts_str = row.get("ts")
        if not ts_str:
            continue
        rows.append((parse_iso_epoch(str(ts_str)), float(row.get("cost_usd", 0.0))))
    rows.sort(key=lambda item: item[0])
    return rows


def build_run_timeline(
    run_dir: Path,
    *,
    strict_checksum: bool = True,
    usd_tol_abs: float = 0.02,
    usd_tol_rel: float = 0.01,
    prorate_subturn: bool = True,
) -> RunTimeline:
    """Load a complete v1 run directory and align Legion tokens/USD with World & hidden-test events."""
    run_dir = Path(run_dir)
    assert_required_run_files(run_dir, TIMELINE_REQUIRED_FILES)

    run_meta = load_run_meta(run_dir)
    legion_run = load_json_object(run_dir / "legion_run.json", "legion_run.json")
    export_doc = load_json_object(run_dir / "export.json", "export.json")
    test_traj = load_test_trajectory(run_dir)

    segments, base_integrity = parse_legion_turn_segments(
        run_dir / "legion_events.jsonl",
        legion_run,
        usd_tol_abs=usd_tol_abs,
        usd_tol_rel=usd_tol_rel,
    )
    if strict_checksum and not base_integrity.checksum_ok:
        raise TimelineIntegrityError(
            f"Run {run_meta.run_id}: Legion timeline checksum failed: {'; '.join(base_integrity.warnings)}"
        )

    t0_ts = str(legion_run.get("started_at") or run_meta.started_at)
    ended_ts = str(legion_run.get("ended_at") or run_meta.ended_at)
    t0_epoch = parse_iso_epoch(t0_ts)
    ended_epoch = parse_iso_epoch(ended_ts)

    test_by_dev_id = {pt.dev_candidate_id: pt for pt in test_traj.points}
    baseline_pt = next((pt for pt in test_traj.points if pt.is_baseline), None)

    spend_rows = _load_filtered_world_spend_ledger(export_doc)
    led_total = sum_opt_world_spend_usd(export_doc)
    final_opt_world_usd = led_total if led_total is not None else round(sum(cost for _, cost in spend_rows), 6)

    def _cum_world_usd(ts_epoch: float) -> float:
        total = 0.0
        for row_ts, cost in spend_rows:
            if row_ts <= ts_epoch:
                total += cost
            else:
                break
        return round(total, 6)

    raw_world_events: list[tuple[float, int, dict[str, Any]]] = []
    for idx, line in enumerate((run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        ev = json.loads(stripped)
        kind = ev.get("kind")
        if kind == "evaluate" and ev.get("split") == "test":
            continue
        if kind not in ("evaluate", "train_artifact"):
            continue
        ts_val = parse_iso_epoch(str(ev["ts"]))
        raw_world_events.append((ts_val, idx, ev))
    raw_world_events.sort(key=lambda item: (item[0], item[1]))

    # Check clock skew between local host (Legion) and Modal (World) on non-baseline optimization events.
    skew_notes: list[str] = []
    for ts_val, _, ev in raw_world_events:
        cid = str(ev.get("candidate_id") or "")
        if is_baseline_candidate_id(cid):
            continue
        if ts_val < t0_epoch - 30.0:
            skew_notes.append(f"event {cid or ev.get('artifact_name')} precedes started_at by {t0_epoch - ts_val:.1f}s")
            break
        if ts_val > ended_epoch + 60.0:
            skew_notes.append(f"event {cid or ev.get('artifact_name')} trails ended_at by {ts_val - ended_epoch:.1f}s")
            break
    clock_skew_warning = "; ".join(skew_notes) if skew_notes else None

    # Audit completeness of test_trajectory.json against promoted/baseline dev candidates.
    dev_baselines: set[str] = set()
    promoted_dev_ids: set[str] = set()
    for _, _, ev in raw_world_events:
        if ev.get("kind") == "evaluate" and ev.get("split") == "dev":
            cid = str(ev.get("candidate_id") or "")
            if not cid:
                continue
            if is_baseline_candidate_id(cid):
                dev_baselines.add(cid)
            elif bool(ev.get("promoted", False)):
                promoted_dev_ids.add(cid)
    for c in export_doc.get("candidates") or []:
        if isinstance(c, Mapping) and c.get("split") == "dev" and c.get("candidate_id"):
            cid = str(c["candidate_id"])
            if is_baseline_candidate_id(cid):
                dev_baselines.add(cid)
            elif int(c.get("promoted", 0) or 0) == 1:
                promoted_dev_ids.add(cid)

    missing_test_msgs: list[str] = []
    if dev_baselines and baseline_pt is None:
        missing_test_msgs.append(
            f"Baseline dev candidate ({', '.join(sorted(dev_baselines))}) missing from test_trajectory.json"
        )
    missing_promoted = sorted(promoted_dev_ids - set(test_by_dev_id))
    if missing_promoted:
        missing_test_msgs.append(
            f"Promoted dev candidate(s) missing from test_trajectory.json: {', '.join(missing_promoted)}"
        )
    if missing_test_msgs and strict_checksum:
        raise TimelineIntegrityError(f"Run {run_meta.run_id}: {'; '.join(missing_test_msgs)}")

    base_dev_f1 = baseline_pt.dev_combined_f1 if baseline_pt is not None else 0.0
    base_test_f1 = baseline_pt.test_combined_f1 if baseline_pt is not None else 0.0

    aligned: list[AlignedEvent] = [
        AlignedEvent(
            ts=t0_ts,
            ts_epoch=t0_epoch,
            wall_seconds=0.0,
            kind="baseline",
            split="dev",
            candidate_id=baseline_pt.dev_candidate_id if baseline_pt else None,
            artifact_name=None,
            agent="baseline",
            is_baseline=True,
            is_promoted=False,
            is_dev_best=baseline_pt.is_dev_best if baseline_pt else False,
            dev_combined_f1=base_dev_f1,
            test_combined_f1=base_test_f1,
            running_best_dev_f1=base_dev_f1,
            current_main_test_f1=base_test_f1,
            best_seen_test_f1=base_test_f1,
            agent_input_tokens=0,
            agent_output_tokens=0,
            agent_cached_tokens=0,
            agent_cache_write_tokens=0,
            agent_total_tokens=0,
            agent_usd=0.0,
            world_usd=0.0,
            total_usd=0.0,
        )
    ]

    running_best_dev = base_dev_f1
    current_main_test = base_test_f1
    best_seen_test = base_test_f1

    for ts_val, _, ev in raw_world_events:
        kind = str(ev["kind"])
        cid = str(ev.get("candidate_id") or "") if kind == "evaluate" else None
        if is_baseline_candidate_id(cid):
            continue

        split = str(ev.get("split") or "") if kind == "evaluate" else ""
        art_name = str(ev.get("artifact_name") or "") if kind == "train_artifact" else None
        agent = str(ev.get("agent") or "unknown")
        dev_f1 = float(ev["combined_f1"]) if kind == "evaluate" and "combined_f1" in ev else None
        is_promoted = bool(ev.get("promoted", False)) if kind == "evaluate" else False

        tpt = test_by_dev_id.get(cid) if cid else None
        test_f1 = tpt.test_combined_f1 if tpt is not None else None
        is_dev_best = tpt.is_dev_best if tpt is not None else False
        if tpt is not None and tpt.is_promoted:
            is_promoted = True

        if split == "dev" and dev_f1 is not None and dev_f1 > running_best_dev:
            running_best_dev = dev_f1

        # Unbiased incumbent curve: advances ONLY when main changes (promoted == True), NEVER cummax!
        if is_promoted and test_f1 is not None:
            current_main_test = test_f1
        if test_f1 is not None and test_f1 > best_seen_test:
            best_seen_test = test_f1

        counts, agent_usd = cumulative_agent_spend_at(segments, ts_val, prorate_subturn=prorate_subturn)
        world_usd = _cum_world_usd(ts_val)
        wall_s = round(max(0.0, ts_val - t0_epoch), 3)

        aligned.append(
            AlignedEvent(
                ts=str(ev["ts"]),
                ts_epoch=ts_val,
                wall_seconds=wall_s,
                kind=kind,  # type: ignore[arg-type]
                split=split,
                candidate_id=cid,
                artifact_name=art_name,
                agent=agent,
                is_baseline=False,
                is_promoted=is_promoted,
                is_dev_best=is_dev_best,
                dev_combined_f1=dev_f1,
                test_combined_f1=test_f1,
                running_best_dev_f1=round(running_best_dev, 6),
                current_main_test_f1=round(current_main_test, 6),
                best_seen_test_f1=round(best_seen_test, 6),
                agent_input_tokens=counts.input,
                agent_output_tokens=counts.output,
                agent_cached_tokens=counts.cache_read,
                agent_cache_write_tokens=counts.cache_write,
                agent_total_tokens=counts.total_tokens,
                agent_usd=agent_usd,
                world_usd=world_usd,
                total_usd=round(agent_usd + world_usd, 6),
            )
        )

    final_wall_s = round(max(0.0, ended_epoch - t0_epoch), 3)
    if aligned:
        final_wall_s = max(final_wall_s, aligned[-1].wall_seconds)

    overshoot = round(base_integrity.parsed_agent_usd / max(1e-9, run_meta.budget_usd), 4)
    world_util = round(final_opt_world_usd / max(1e-9, run_meta.world_budget_usd), 4)
    all_warnings = list(base_integrity.warnings)
    all_warnings.extend(missing_test_msgs)
    for pt in test_traj.points:
        if pt.error_count > 0:
            all_warnings.append(
                f"Hidden-test eval for {pt.dev_candidate_id} recorded error_count={pt.error_count} (partial/poisoned score)"
            )
    if clock_skew_warning:
        all_warnings.append(f"Clock skew detected: {clock_skew_warning}")

    integrity = TimelineIntegrity(
        checksum_ok=base_integrity.checksum_ok,
        parsed_tokens=base_integrity.parsed_tokens,
        reported_tokens=base_integrity.reported_tokens,
        token_delta=base_integrity.token_delta,
        parsed_agent_usd=base_integrity.parsed_agent_usd,
        reported_agent_usd=base_integrity.reported_agent_usd,
        usd_delta=base_integrity.usd_delta,
        budget_overshoot_ratio=overshoot,
        cache_read_share=base_integrity.cache_read_share,
        world_budget_utilization=world_util,
        attribution_mode="subturn_linear" if prorate_subturn else "discrete_turn_end",
        clock_skew_warning=clock_skew_warning,
        warnings=tuple(all_warnings),
    )

    return RunTimeline(
        run_meta=run_meta,
        t0_ts=t0_ts,
        integrity=integrity,
        turn_segments=tuple(segments),
        events=tuple(aligned),
        final_agent_tokens=base_integrity.parsed_tokens.total_tokens,
        final_agent_usd=base_integrity.parsed_agent_usd,
        final_world_usd=final_opt_world_usd,
        final_total_usd=round(base_integrity.parsed_agent_usd + final_opt_world_usd, 6),
        final_wall_seconds=final_wall_s,
    )
