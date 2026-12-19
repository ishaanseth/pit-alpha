"""Backtest performance metrics: Sharpe, Deflated Sharpe Ratio (DSR), and turnover."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

TRADING_DAYS_PER_YEAR = 252.0
EULER_GAMMA = 0.5772156649015329


@dataclass(frozen=True)
class PerformanceMetrics:
    gross_sharpe: float
    net_sharpe: float
    deflated_sharpe_ratio: float
    annualized_turnover: float
    break_even_bps: float
    n_days: int
    n_trials: int


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _approx_expected_max_sr(n_trials: int, sr_std: float = 1.0) -> float:
    """Expected maximum null Sharpe ratio across n_trials independent strategies."""
    if n_trials <= 1:
        return 0.0
    # Bailey & Lopez de Prado (2014) asymptotic expected max of standard normals
    z1 = math.sqrt(2.0 * math.log(n_trials))
    correction = (
        (math.log(math.log(n_trials)) + math.log(4.0 * math.pi)) / (2.0 * z1)
        if n_trials > 2
        else 0.0
    )
    exp_max_z = max(
        0.0,
        (1.0 - EULER_GAMMA) * (z1 - correction)
        + EULER_GAMMA * math.sqrt(2.0 * math.log(n_trials * math.e)),
    )
    return float(sr_std * exp_max_z)


def annualized_sharpe(daily_returns: np.ndarray) -> float:
    arr = np.asarray(daily_returns, dtype=np.float64)
    if arr.size < 2:
        return 0.0
    std = float(np.std(arr, ddof=1))
    if std <= 1e-15:
        return 0.0
    return float((np.mean(arr) / std) * math.sqrt(TRADING_DAYS_PER_YEAR))


def deflated_sharpe_ratio(
    daily_returns: np.ndarray,
    *,
    n_trials: int = 1,
) -> float:
    """Compute Bailey & Lopez de Prado Deflated Sharpe Ratio (probability in [0, 1])."""
    arr = np.asarray(daily_returns, dtype=np.float64)
    t = arr.size
    if t < 3:
        return 0.0
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    if std <= 1e-15:
        return 0.0
    sr_daily = mean / std
    centered = (arr - mean) / std
    skew = float(np.mean(centered**3))
    kurt = float(np.mean(centered**4))

    # Threshold daily SR adjusted for multiple testing
    sr_star = _approx_expected_max_sr(max(1, n_trials), sr_std=1.0 / math.sqrt(t))
    denom_sq = max(1e-12, 1.0 - skew * sr_daily + ((kurt - 1.0) / 4.0) * (sr_daily**2))
    z_score = ((sr_daily - sr_star) * math.sqrt(t - 1)) / math.sqrt(denom_sq)
    return float(_norm_cdf(z_score))


def compute_performance_metrics(
    gross_returns: np.ndarray,
    net_returns: np.ndarray,
    daily_turnover: np.ndarray,
    *,
    n_trials: int = 1,
) -> PerformanceMetrics:
    g_arr = np.asarray(gross_returns, dtype=np.float64)
    n_arr = np.asarray(net_returns, dtype=np.float64)
    t_arr = np.asarray(daily_turnover, dtype=np.float64)

    g_sr = annualized_sharpe(g_arr)
    n_sr = annualized_sharpe(n_arr)
    dsr = deflated_sharpe_ratio(n_arr, n_trials=n_trials)
    ann_to = float(np.mean(t_arr) * TRADING_DAYS_PER_YEAR) if t_arr.size > 0 else 0.0
    mean_to = float(np.mean(t_arr)) if t_arr.size > 0 else 0.0
    mean_gross = float(np.mean(g_arr)) if g_arr.size > 0 else 0.0
    break_even = (mean_gross / mean_to) * 10_000.0 if mean_to > 1e-15 else 0.0

    return PerformanceMetrics(
        gross_sharpe=g_sr,
        net_sharpe=n_sr,
        deflated_sharpe_ratio=dsr,
        annualized_turnover=ann_to,
        break_even_bps=break_even,
        n_days=int(n_arr.size),
        n_trials=max(1, int(n_trials)),
    )
