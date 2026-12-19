"""Polars backtest implementation matching the NumPy reference oracle within <= 1e-9."""

from __future__ import annotations

import numpy as np
import polars as pl

from pit_alpha.backtest.engine import BacktestConfig, BacktestResult
from pit_alpha.backtest.metrics import compute_performance_metrics
from pit_alpha.backtest.reference import build_cohort_weights_numpy


def run_polars_backtest(
    signals: np.ndarray,
    returns: np.ndarray,
    config: BacktestConfig,
) -> BacktestResult:
    sig = np.asarray(signals, dtype=np.float64)
    ret = np.nan_to_num(np.asarray(returns, dtype=np.float64), nan=0.0)
    h = max(1, int(config.holding_days))
    n_assets = sig.shape[1]
    cols = [f"a{i}" for i in range(n_assets)]

    cohorts = build_cohort_weights_numpy(sig, config.quantile)
    cohort_df = pl.DataFrame({c: cohorts[:, i] for i, c in enumerate(cols)})
    weights_df = cohort_df.select(
        [pl.col(c).rolling_sum(window_size=h, min_samples=1) / float(h) for c in cols]
    )
    prev_df = weights_df.select([pl.col(c).shift(1, fill_value=0.0) for c in cols])

    weights_np = weights_df.to_numpy().astype(np.float64, copy=False)
    prev_np = prev_df.to_numpy().astype(np.float64, copy=False)

    to_arr = 0.5 * np.sum(np.abs(weights_np - prev_np), axis=1)
    gross_arr = np.sum(weights_np * ret, axis=1)
    net_arr = gross_arr - to_arr * (config.cost_bps / 10_000.0)
    metrics = compute_performance_metrics(gross_arr, net_arr, to_arr, n_trials=config.n_trials)
    return BacktestResult(
        backend="polars",
        config=config,
        gross_returns=gross_arr,
        net_returns=net_arr,
        daily_turnover=to_arr,
        metrics=metrics,
    )


class PolarsBacktestBackend:
    name: str = "polars"

    def run(
        self,
        signals: np.ndarray,
        returns: np.ndarray,
        config: BacktestConfig,
    ) -> BacktestResult:
        return run_polars_backtest(signals, returns, config)
