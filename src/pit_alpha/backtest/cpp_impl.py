"""Phase 3 C++20 pybind11 backend wrapper (gracefully optional when not compiled locally)."""

from __future__ import annotations

import numpy as np

from pit_alpha.backtest.engine import BacktestConfig, BacktestResult
from pit_alpha.backtest.metrics import compute_performance_metrics


def is_cpp_core_available() -> bool:
    try:
        import pit_alpha_core  # type: ignore[import-not-found]

        return hasattr(pit_alpha_core, "run_backtest_cpp")
    except Exception:
        return False


def run_cpp_backtest(
    signals: np.ndarray,
    returns: np.ndarray,
    config: BacktestConfig,
) -> BacktestResult:
    """Execute overlapping event-cohort backtest in C++20 via pit_alpha_core."""
    import pit_alpha_core  # type: ignore[import-not-found]

    sig = np.ascontiguousarray(signals, dtype=np.float64)
    ret = np.ascontiguousarray(np.nan_to_num(returns, nan=0.0), dtype=np.float64)
    gross, net, turn = pit_alpha_core.run_backtest_cpp(
        sig,
        ret,
        int(config.holding_days),
        float(config.cost_bps),
        float(config.quantile),
    )
    metrics = compute_performance_metrics(
        gross,
        net,
        turn,
        n_trials=config.n_trials,
    )
    return BacktestResult(
        backend="cpp",
        config=config,
        gross_returns=np.asarray(gross, dtype=np.float64),
        net_returns=np.asarray(net, dtype=np.float64),
        daily_turnover=np.asarray(turn, dtype=np.float64),
        metrics=metrics,
    )


class CppBacktestBackend:
    name: str = "cpp"

    def run(
        self,
        signals: np.ndarray,
        returns: np.ndarray,
        config: BacktestConfig,
    ) -> BacktestResult:
        return run_cpp_backtest(signals, returns, config)
