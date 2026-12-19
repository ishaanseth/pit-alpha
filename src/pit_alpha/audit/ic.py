"""Cross-sectional Spearman IC per monthly acceptance bucket (pure NumPy)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date

import numpy as np


@dataclass(frozen=True)
class SignalObservation:
    firm_id: str
    month_bucket: str  # YYYY-MM
    window: str  # PRE or POST
    condition: str  # L0 / L1+L2 / L3 (or visible / masked)
    forward_tone: float
    forward_excess_return: float
    acceptance_date: date | None = None


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks handling ties deterministically."""
    n = values.size
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_ic(signals: np.ndarray, returns: np.ndarray) -> float:
    """Compute Spearman rank correlation between two 1D arrays."""
    if signals.size != returns.size or signals.size < 2:
        return float("nan")
    rx = _average_ranks(np.asarray(signals, dtype=np.float64))
    ry = _average_ranks(np.asarray(returns, dtype=np.float64))
    dx = rx - rx.mean()
    dy = ry - ry.mean()
    denom = float(np.sqrt(np.dot(dx, dx) * np.dot(dy, dy)))
    if denom <= 0.0:
        return 0.0
    return float(np.dot(dx, dy) / denom)


def monthly_mean_ic(
    observations: list[SignalObservation],
    *,
    min_bucket_size: int = 3,
) -> tuple[float, dict[str, float]]:
    """Compute cross-sectional Spearman IC per monthly acceptance bucket and its mean."""
    by_month: dict[str, list[SignalObservation]] = defaultdict(list)
    for obs in observations:
        by_month[obs.month_bucket].append(obs)

    bucket_ics: dict[str, float] = {}
    for month, items in sorted(by_month.items()):
        if len(items) < min_bucket_size:
            continue
        sig = np.array([o.forward_tone for o in items], dtype=np.float64)
        ret = np.array([o.forward_excess_return for o in items], dtype=np.float64)
        ic_val = spearman_ic(sig, ret)
        if not np.isnan(ic_val):
            bucket_ics[month] = ic_val

    if not bucket_ics:
        return float("nan"), {}
    mean_ic = float(np.mean(list(bucket_ics.values())))
    return mean_ic, bucket_ics
