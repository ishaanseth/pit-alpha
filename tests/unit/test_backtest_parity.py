"""Parity tests (<= 1e-9) across NumPy, pandas, and Polars backends + benchmark smoke."""

from __future__ import annotations

import numpy as np
import pytest

from pit_alpha.backtest.bench import benchmark_backends
from pit_alpha.backtest.engine import BacktestConfig, available_backends, run_backtest


@pytest.mark.parametrize("holding_days", [5, 21, 63])
@pytest.mark.parametrize("cost_bps", [5.0, 20.0, 50.0])
def test_numpy_pandas_polars_parity_within_1e_9(holding_days: int, cost_bps: float) -> None:
    rng = np.random.default_rng(42 + holding_days)
    signals = rng.uniform(-1.0, 1.0, size=(90, 12))
    signals[rng.random(size=(90, 12)) < 0.65] = np.nan
    returns = rng.normal(0.0004, 0.015, size=(90, 12))
    cfg = BacktestConfig(holding_days=holding_days, cost_bps=cost_bps, quantile=0.20, n_trials=12)

    res_np = run_backtest(signals, returns, cfg, backend="numpy")
    res_pd = run_backtest(signals, returns, cfg, backend="pandas")
    res_pl = run_backtest(signals, returns, cfg, backend="polars")

    for other in (res_pd, res_pl):
        assert np.max(np.abs(res_np.gross_returns - other.gross_returns)) <= 1e-9
        assert np.max(np.abs(res_np.net_returns - other.net_returns)) <= 1e-9
        assert np.max(np.abs(res_np.daily_turnover - other.daily_turnover)) <= 1e-9
        assert abs(res_np.metrics.net_sharpe - other.metrics.net_sharpe) <= 1e-9
        assert (
            abs(res_np.metrics.deflated_sharpe_ratio - other.metrics.deflated_sharpe_ratio) <= 1e-9
        )


def test_backend_registry_and_benchmark_smoke() -> None:
    assert set(available_backends()) >= {"numpy", "pandas", "polars"}
    rng = np.random.default_rng(9)
    signals = rng.uniform(-1.0, 1.0, size=(30, 8))
    returns = rng.normal(0.0, 0.01, size=(30, 8))
    rows = benchmark_backends(signals, returns, holding_days_grid=(5,), cost_bps_grid=(5.0, 10.0))
    assert len(rows) == 3
    assert all(r.configs_per_sec > 0.0 for r in rows)
