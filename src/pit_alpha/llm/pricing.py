"""Timestamp-resolved Gemini pricing (Rules R8 & R9: thinking billed at output rate)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from pit_alpha.config import ModelPricingSpec, PricingConfig, parse_utc

CallMode = Literal["batch", "live"]


@dataclass(frozen=True)
class EffectiveRates:
    model: str
    mode: CallMode
    input_per_million: float
    cached_input_per_million: float
    output_per_million: float


def resolve_model_spec(cfg: PricingConfig, model: str) -> ModelPricingSpec:
    if model not in cfg.models:
        raise KeyError(f"Model {model!r} is not configured in pricing.yaml.")
    return cfg.models[model]


def resolve_effective_rates(
    cfg: PricingConfig,
    model: str,
    mode: CallMode,
    *,
    at_utc: datetime | None = None,
) -> EffectiveRates:
    """Resolve input, cached-input, and output rates per 1M tokens at at_utc."""
    ts = parse_utc(at_utc) if at_utc is not None else datetime.now(UTC)
    spec = resolve_model_spec(cfg, model)

    selected = None
    for win in spec.windows:
        start = parse_utc(win.effective_from)
        end = parse_utc(win.effective_until) if win.effective_until else None
        if ts >= start and (end is None or ts < end):
            selected = win
            break
    if selected is None:
        raise ValueError(f"No pricing window for {model} at {ts.isoformat()}")

    mult = cfg.batch_discount if mode == "batch" else 1.0
    in_rate = selected.input_per_million * mult
    out_rate = selected.output_per_million * mult
    cached_rate = in_rate * cfg.cached_input_multiplier
    return EffectiveRates(
        model=model,
        mode=mode,
        input_per_million=in_rate,
        cached_input_per_million=cached_rate,
        output_per_million=out_rate,
    )


def compute_cost_usd(
    cfg: PricingConfig,
    *,
    model: str,
    mode: CallMode,
    prompt_tokens: int,
    candidates_tokens: int,
    thoughts_tokens: int = 0,
    cached_tokens: int = 0,
    at_utc: datetime | None = None,
    assume_zero_cache: bool = False,
) -> float:
    """Compute USD cost; Rule R9 bills thoughts_tokens at the full output rate."""
    rates = resolve_effective_rates(cfg, model, mode, at_utc=at_utc)
    eff_cached = 0 if assume_zero_cache else min(max(0, cached_tokens), max(0, prompt_tokens))
    uncached_in = max(0, prompt_tokens - eff_cached)
    total_out = max(0, candidates_tokens) + max(0, thoughts_tokens)

    cost = (
        (uncached_in / 1_000_000.0) * rates.input_per_million
        + (eff_cached / 1_000_000.0) * rates.cached_input_per_million
        + (total_out / 1_000_000.0) * rates.output_per_million
    )
    return float(cost)
