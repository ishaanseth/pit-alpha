"""Pure NumPy reference backtest implementation (numerical parity oracle)."""

from __future__ import annotations

import math

import numpy as np

from pit_alpha.backtest.engine import BacktestConfig, BacktestResult
from pit_alpha.backtest.metrics import compute_performance_metrics


def build_cohort_weights_numpy(signals: np.ndarray, quantile: float) -> np.ndarray:
    """Compute per-day entry cohort weights (T, N) with deterministic tie-breaking."""
    sig = np.asarray(signals, dtype=np.float64)
    n_days, n_assets = sig.shape
    cohorts = np.zeros((n_days, n_assets), dtype=np.float64)
    for t in range(n_days):
        row = sig[t]
        valid_idx = np.flatnonzero(np.isfinite(row))
        m = valid_idx.size
        if m < 2:
            continue
        k = max(1, int(math.floor(m * quantile)))
        if 2 * k > m:
            k = m // 2
        if k == 0:
            continue
        # Stable sort by (signal_value, asset_index) ascending
        order = np.argsort(row[valid_idx], kind="mergesort")
        ordered_assets = valid_idx[order]
        short_assets = ordered_assets[:k]
        long_assets = ordered_assets[-k:]
        cohorts[t, short_assets] = -1.0 / k
        cohorts[t, long_assets] = 1.0 / k
    return cohorts


def run_numpy_backtest(
    signals: np.ndarray,
    returns: np.ndarray,
    config: BacktestConfig,
) -> BacktestResult:
    """Execute event-cohort overlapping long-short quintile backtest in pure NumPy."""
    sig = np.asarray(signals, dtype=np.float64)
    ret = np.nan_to_num(np.asarray(returns, dtype=np.float64), nan=0.0)
    if sig.shape != ret.shape or sig.ndim != 2:
        raise ValueError(f"signals {sig.shape} and returns {ret.shape} must be matching 2D arrays")

    n_days, n_assets = sig.shape
    h = max(1, int(config.holding_days))
    cohorts = build_cohort_weights_numpy(sig, config.quantile)

    # Overlapping cohort rolling sum / h via cumulative sum
    csum = np.cumsum(cohorts, axis=0)
    weights = csum.copy()
    if h < n_days:
        weights[h:] = csum[h:] - csum[:-h]
    weights = weights / float(h)

    prev_weights = np.zeros_like(weights)
    if n_days > 1:
        prev_weights[1:] = weights[:-1]

    daily_turnover = 0.5 * np.sum(np.abs(weights - prev_weights), axis=1)
    gross_returns = np.sum(weights * ret, axis=1)
    net_returns = gross_returns - daily_turnover * (config.cost_bps / 10_000.0)
    metrics = compute_performance_metrics(
        gross_returns,
        net_returns,
        daily_turnover,
        n_trials=config.n_trials,
    )
    return BacktestResult(
        backend="numpy",
        config=config,
        gross_returns=gross_returns,
        net_returns=net_returns,
        daily_turnover=daily_turnover,
        metrics=metrics,
    )


class NumpyReferenceBackend:
    name: str = "numpy"

    def run(
        self,
        signals: np.ndarray,
        returns: np.ndarray,
        config: BacktestConfig,
    ) -> BacktestResult:
        return run_numpy_backtest(signals, returns, config)
