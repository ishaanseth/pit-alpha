"""Unit tests for annualized Sharpe, Deflated Sharpe Ratio (DSR), and turnover."""

from __future__ import annotations

import numpy as np

from pit_alpha.backtest.metrics import (
    annualized_sharpe,
    compute_performance_metrics,
    deflated_sharpe_ratio,
)


def test_dsr_decreases_monotonically_with_n_trials() -> None:
    rng = np.random.default_rng(101)
    daily_rets = rng.normal(0.0012, 0.010, size=252)

    sr = annualized_sharpe(daily_rets)
    assert sr > 0.5

    dsr_1 = deflated_sharpe_ratio(daily_rets, n_trials=1)
    dsr_12 = deflated_sharpe_ratio(daily_rets, n_trials=12)
    dsr_100 = deflated_sharpe_ratio(daily_rets, n_trials=100)
    assert 0.0 <= dsr_100 < dsr_12 < dsr_1 <= 1.0

    m = compute_performance_metrics(
        gross_returns=daily_rets + 0.0002,
        net_returns=daily_rets,
        daily_turnover=np.full(252, 0.10),
        n_trials=12,
    )
    assert m.gross_sharpe > m.net_sharpe
    assert m.annualized_turnover > 0.0
    assert m.break_even_bps > 0.0
