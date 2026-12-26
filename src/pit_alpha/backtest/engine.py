"""Clean BacktestBackend protocol and backend registry (Phase 3 C++ plug-in ready)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from pit_alpha.backtest.metrics import PerformanceMetrics


@dataclass(frozen=True)
class BacktestConfig:
    holding_days: int = 21
    cost_bps: float = 10.0
    quantile: float = 0.20
    n_trials: int = 1


@dataclass(frozen=True)
class BacktestResult:
    backend: str
    config: BacktestConfig
    gross_returns: np.ndarray
    net_returns: np.ndarray
    daily_turnover: np.ndarray
    metrics: PerformanceMetrics


class BacktestBackend(Protocol):
    """Protocol implemented by NumPy, pandas, Polars, and future Phase 3 C++ backends."""

    name: str

    def run(
        self,
        signals: np.ndarray,
        returns: np.ndarray,
        config: BacktestConfig,
    ) -> BacktestResult: ...


_REGISTRY: dict[str, BacktestBackend] = {}


def register_backend(backend: BacktestBackend) -> None:
    _REGISTRY[backend.name] = backend


def _ensure_builtin_backends() -> None:
    if "numpy" not in _REGISTRY:
        from pit_alpha.backtest.reference import NumpyReferenceBackend

        register_backend(NumpyReferenceBackend())
    if "pandas" not in _REGISTRY:
        from pit_alpha.backtest.pandas_impl import PandasBacktestBackend

        register_backend(PandasBacktestBackend())
    if "polars" not in _REGISTRY:
        from pit_alpha.backtest.polars_impl import PolarsBacktestBackend

        register_backend(PolarsBacktestBackend())
    if "cpp" not in _REGISTRY:
        from pit_alpha.backtest.cpp_impl import CppBacktestBackend, is_cpp_core_available

        if is_cpp_core_available():
            register_backend(CppBacktestBackend())


def available_backends() -> list[str]:
    _ensure_builtin_backends()
    return sorted(_REGISTRY.keys())


def get_backend(name: str = "numpy") -> BacktestBackend:
    _ensure_builtin_backends()
    if name not in _REGISTRY:
        raise KeyError(f"Unknown backtest backend {name!r}; available: {sorted(_REGISTRY.keys())}")
    return _REGISTRY[name]


def run_backtest(
    signals: np.ndarray,
    returns: np.ndarray,
    config: BacktestConfig,
    *,
    backend: str = "numpy",
) -> BacktestResult:
    """Execute a backtest using the requested registered backend."""
    return get_backend(backend).run(signals, returns, config)
