"""Deterministic pricing, cost estimation, and OpenRouter usage parsing for CuadOptWorld."""

from __future__ import annotations

import json
from typing import Any

L4_USD_PER_SECOND = 0.80 / 3600.0  # Modal L4 GPU list rate (~$0.80/hr)
GPU_TRAIN_RESERVE_USD = 0.02  # ~90s L4 reservation per concurrent training job

OPENROUTER_BASE = "https://openrouter.ai/api/v1"
TYPESAFE_SYSTEMONE_URL = "https://api.typesafe.ai/v1/systemone"
JEV_INPUT_USD_PER_TOKEN = 0.042 / 1_000_000.0  # $0.042 per 1M input tokens, $0 output

OPENROUTER_MIN_RESERVE_USD = 0.01
JEV_MIN_RESERVE_USD = 0.005
DOCLING_MIN_RESERVE_USD = 0.005
INFER_MIN_RESERVE_USD = 0.002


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


def estimate_openrouter_reservation(
    pricing_map: dict[str, tuple[float, float, float]],
    model_name: str,
    req_json: Any,
    raw_body: bytes,
) -> float:
    """Conservative pre-call USD reservation for a metered OpenRouter proxy request."""
    rates = pricing_map.get(model_name) or pricing_map.get((model_name or "").lower()) or fallback_openrouter_rates(model_name)
    in_rate, out_rate, _ = rates
    est_prompt_tokens = max(256, len(raw_body) // 2)
    est_completion_tokens = 4096
    if isinstance(req_json, dict):
        raw_max = req_json.get("max_completion_tokens")
        if not (isinstance(raw_max, int) and not isinstance(raw_max, bool) and raw_max > 0):
            raw_max = req_json.get("max_tokens")
        if isinstance(raw_max, int) and not isinstance(raw_max, bool) and raw_max > 0:
            est_completion_tokens = min(raw_max, 131072)
    est = est_prompt_tokens * in_rate + est_completion_tokens * out_rate
    return max(OPENROUTER_MIN_RESERVE_USD, est)


def _extract_openrouter_usage(up: Any) -> tuple[dict[str, Any] | None, bool]:
    """Extract usage dict from JSON or SSE OpenRouter response; returns `(usage_dict, parsed_ok)`."""
    try:
        payload = up.json()
        if isinstance(payload, dict):
            usage = payload.get("usage")
            return (usage if isinstance(usage, dict) else {}), True
    except Exception:
        pass

    content_type = str((getattr(up, "headers", None) or {}).get("content-type", "")).lower()
    raw_text = getattr(up, "text", None)
    if raw_text is None:
        raw_bytes = getattr(up, "content", b"") or b""
        raw_text = raw_bytes.decode("utf-8", errors="replace") if isinstance(raw_bytes, bytes) else str(raw_bytes)
    if "text/event-stream" in content_type or "data:" in raw_text:
        found_usage: dict[str, Any] | None = None
        saw_data_json = False
        for line in raw_text.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            try:
                chunk = json.loads(data_str)
            except Exception:
                continue
            if isinstance(chunk, dict):
                saw_data_json = True
                if isinstance(chunk.get("usage"), dict):
                    found_usage = chunk["usage"]
        if saw_data_json:
            return (found_usage or {}), True
    return None, False


def _load_openrouter_pricing() -> dict[str, tuple[float, float, float]]:
    """Fetch OpenRouter list pricing map: model_id -> (prompt, completion, cache_read) USD/token."""
    import httpx

    pricing: dict[str, tuple[float, float, float]] = {}
    try:
        r = httpx.get(f"{OPENROUTER_BASE}/models", timeout=15.0)
        r.raise_for_status()
        for m in r.json().get("data") or []:
            mid = str(m.get("id") or "").strip()
            p = m.get("pricing") or {}
            if not mid:
                continue
            try:
                in_r = max(0.0, float(p.get("prompt") or 0.0))
                out_r = max(0.0, float(p.get("completion") or 0.0))
                raw_cache = p.get("input_cache_read")
                cache_r = max(0.0, float(raw_cache)) if raw_cache is not None else in_r * 0.25
            except (TypeError, ValueError):
                continue
            pricing[mid] = (in_r, out_r, cache_r)
            pricing[mid.lower()] = (in_r, out_r, cache_r)
    except Exception as exc:
        print(f"[cuad-world] OpenRouter model catalog pricing fetch failed (using fallback rates): {exc}", flush=True)
    return pricing
