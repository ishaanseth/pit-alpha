"""Unified multi-tier masking orchestrator (L0, L1+L2, L3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pit_alpha.masking.dates import mask_dates
from pit_alpha.masking.entities import redact_entities
from pit_alpha.masking.magnitudes import (
    SCALE_MAX,
    SCALE_MIN,
    compute_firm_scale_factor,
    scale_currency_amounts,
    scale_factor_hash,
)

MaskTier = Literal["L0", "L1+L2", "L3"]


@dataclass(frozen=True)
class MaskedResult:
    tier: MaskTier
    text: str
    scale_factor: float
    scale_hash: str
    redaction_counts: dict[str, int]


def mask_filing_text(
    text: str,
    *,
    cik: str,
    company_name: str,
    former_names: list[str] | None = None,
    tickers: list[str] | None = None,
    reference_fiscal_year: int,
    tier: MaskTier = "L3",
    salt: str = "pit-alpha-default-salt",
    scale_min: float = SCALE_MIN,
    scale_max: float = SCALE_MAX,
) -> MaskedResult:
    """Apply deterministic L0, L1+L2, or L3 masking to filing text."""
    if tier == "L0":
        return MaskedResult(
            tier="L0",
            text=text,
            scale_factor=1.0,
            scale_hash=scale_factor_hash(cik, 1.0),
            redaction_counts={
                "company": 0,
                "ticker": 0,
                "cik": 0,
                "executive": 0,
                "product": 0,
                "dates": 0,
                "currency": 0,
            },
        )

    l1_text, ent_counts = redact_entities(
        text,
        company_name=company_name,
        former_names=former_names,
        tickers=tickers,
        cik=cik,
    )
    l2_text, date_count = mask_dates(l1_text, reference_fiscal_year=reference_fiscal_year)

    if tier == "L1+L2":
        counts = {**ent_counts, "dates": date_count, "currency": 0}
        return MaskedResult(
            tier="L1+L2",
            text=l2_text,
            scale_factor=1.0,
            scale_hash=scale_factor_hash(cik, 1.0),
            redaction_counts=counts,
        )

    if tier == "L3":
        scalar = compute_firm_scale_factor(
            cik,
            salt=salt,
            scale_min=scale_min,
            scale_max=scale_max,
        )
        l3_text, currency_count = scale_currency_amounts(l2_text, scalar)
        counts = {**ent_counts, "dates": date_count, "currency": currency_count}
        return MaskedResult(
            tier="L3",
            text=l3_text,
            scale_factor=scalar,
            scale_hash=scale_factor_hash(cik, scalar),
            redaction_counts=counts,
        )

    raise ValueError(f"Unsupported masking tier: {tier}")
