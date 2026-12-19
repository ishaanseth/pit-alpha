"""Survivorship bias isolation and Shumway-style delisting-return sensitivity."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SurvivorshipReport:
    total_filings: int
    available_filings: int
    missing_filings: int
    missing_share: float
    survivors_mean_return: float | None
    all_filings_delist_0pct_mean: float | None
    all_filings_delist_neg30pct_mean: float | None


def analyze_survivorship(returns: list[float | None]) -> SurvivorshipReport:
    """Report missing-return share and 0% / -30% delisting-return sensitivity."""
    total = len(returns)
    valid = [r for r in returns if r is not None]
    missing = total - len(valid)
    missing_share = missing / total if total > 0 else 0.0

    surv_mean = (sum(valid) / len(valid)) if valid else None
    delist_0 = (sum(r if r is not None else 0.0 for r in returns) / total) if total > 0 else None
    delist_30 = (sum(r if r is not None else -0.30 for r in returns) / total) if total > 0 else None
    return SurvivorshipReport(
        total_filings=total,
        available_filings=len(valid),
        missing_filings=missing,
        missing_share=missing_share,
        survivors_mean_return=surv_mean,
        all_filings_delist_0pct_mean=delist_0,
        all_filings_delist_neg30pct_mean=delist_30,
    )
