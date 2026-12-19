"""pandas backtest implementation matching the NumPy reference oracle within <= 1e-9."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pit_alpha.backtest.engine import BacktestConfig, BacktestResult
from pit_alpha.backtest.metrics import compute_performance_metrics
from pit_alpha.backtest.reference import build_cohort_weights_numpy


def run_pandas_backtest(
    signals: np.ndarray,
    returns: np.ndarray,
    config: BacktestConfig,
) -> BacktestResult:
    sig = np.asarray(signals, dtype=np.float64)
    ret = np.nan_to_num(np.asarray(returns, dtype=np.float64), nan=0.0)
    h = max(1, int(config.holding_days))

    cohorts = build_cohort_weights_numpy(sig, config.quantile)
    cohort_df = pd.DataFrame(cohorts)
    ret_df = pd.DataFrame(ret)

    weights_df = cohort_df.rolling(window=h, min_periods=1).sum() / float(h)
    prev_df = weights_df.shift(1).fillna(0.0)
    turnover_s = 0.5 * (weights_df - prev_df).abs().sum(axis=1)
    gross_s = (weights_df * ret_df).sum(axis=1)
    net_s = gross_s - turnover_s * (config.cost_bps / 10_000.0)

    gross_arr = gross_s.to_numpy(dtype=np.float64)
    net_arr = net_s.to_numpy(dtype=np.float64)
    to_arr = turnover_s.to_numpy(dtype=np.float64)
    metrics = compute_performance_metrics(gross_arr, net_arr, to_arr, n_trials=config.n_trials)
    return BacktestResult(
        backend="pandas",
        config=config,
        gross_returns=gross_arr,
        net_returns=net_arr,
        daily_turnover=to_arr,
        metrics=metrics,
    )


class PandasBacktestBackend:
    name: str = "pandas"

    def run(
        self,
        signals: np.ndarray,
        returns: np.ndarray,
        config: BacktestConfig,
    ) -> BacktestResult:
        return run_pandas_backtest(signals, returns, config)
