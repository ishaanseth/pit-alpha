"""Throughput benchmark (configs/sec) across registered backtest backends."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from pit_alpha.backtest.engine import BacktestConfig, get_backend


@dataclass(frozen=True)
class BenchmarkRow:
    backend: str
    n_configs: int
    elapsed_sec: float
    configs_per_sec: float


def benchmark_backends(
    signals: np.ndarray,
    returns: np.ndarray,
    *,
    backends: tuple[str, ...] = ("numpy", "pandas", "polars"),
    holding_days_grid: tuple[int, ...] = (5, 21, 63),
    cost_bps_grid: tuple[float, ...] = (5.0, 10.0, 20.0, 50.0),
) -> list[BenchmarkRow]:
    """Run an identical parameter grid on each backend and report configs/sec."""
    configs = [
        BacktestConfig(
            holding_days=h,
            cost_bps=c,
            n_trials=len(holding_days_grid) * len(cost_bps_grid),
        )
        for h in holding_days_grid
        for c in cost_bps_grid
    ]
    rows: list[BenchmarkRow] = []
    for name in backends:
        backend = get_backend(name)
        t0 = time.perf_counter()
        for cfg in configs:
            backend.run(signals, returns, cfg)
        elapsed = max(1e-9, time.perf_counter() - t0)
        rows.append(
            BenchmarkRow(
                backend=name,
                n_configs=len(configs),
                elapsed_sec=elapsed,
                configs_per_sec=len(configs) / elapsed,
            )
        )
    return rows
