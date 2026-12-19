"""Firm-clustered bootstrap confidence intervals and two-sided p-values."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from pit_alpha.audit.ic import SignalObservation


@dataclass(frozen=True)
class BootstrapResult:
    estimate: float
    ci_low: float
    ci_high: float
    p_value: float
    n_resamples: int
    n_firms: int


def firm_clustered_bootstrap(
    observations: list[SignalObservation],
    statistic_fn: Callable[[list[SignalObservation]], float],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> BootstrapResult:
    """Resample firms with replacement to account for within-firm serial correlation."""
    point = float(statistic_fn(observations))
    by_firm: dict[str, list[SignalObservation]] = defaultdict(list)
    for obs in observations:
        by_firm[obs.firm_id].append(obs)
    firms = sorted(by_firm.keys())
    n_firms = len(firms)
    if n_firms == 0 or np.isnan(point):
        return BootstrapResult(point, float("nan"), float("nan"), float("nan"), 0, n_firms)

    rng = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(n_resamples):
        chosen = rng.integers(0, n_firms, size=n_firms)
        resampled: list[SignalObservation] = []
        for idx in chosen:
            resampled.extend(by_firm[firms[int(idx)]])
        val = float(statistic_fn(resampled))
        if not np.isnan(val):
            samples.append(val)

    if not samples:
        return BootstrapResult(point, float("nan"), float("nan"), float("nan"), 0, n_firms)

    arr = np.asarray(samples, dtype=np.float64)
    ci_low = float(np.percentile(arr, 2.5))
    ci_high = float(np.percentile(arr, 97.5))
    # Two-sided bootstrap p-value against H0: stat == 0
    p_pos = float(np.mean(arr >= 0.0))
    p_neg = float(np.mean(arr <= 0.0))
    p_val = min(1.0, 2.0 * min(p_pos, p_neg))
    return BootstrapResult(point, ci_low, ci_high, p_val, len(samples), n_firms)
