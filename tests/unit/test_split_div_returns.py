"""Unit tests verifying split- and dividend-adjusted 21-day open-to-open returns (WMT & NVDA)."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from pit_alpha.prices.fetch import DividendEvent, SplitEvent
from pit_alpha.prices.returns import (
    compute_open_to_open_return,
    reconstruct_total_return_from_events,
)
from pit_alpha.prices.stooq import DailyBar


def _build_split_div_series(
    *,
    ticker: str,
    start_date: date,
    n_days: int,
    base_price: float,
    div_day_idx: int,
    div_amount: float,
) -> tuple[list[DailyBar], list[DividendEvent]]:
    """Build a Yahoo-like split-adjusted bar series with an exact ex-dividend adj_close jump."""
    bars: list[DailyBar] = []
    cur = start_date
    trading_days: list[date] = []
    while len(trading_days) < n_days:
        if cur.weekday() < 5:
            trading_days.append(cur)
        cur += timedelta(days=1)

    # Pre-dividend close for exact dividend adjustment factor
    prev_close = base_price * (1.0 + 0.002 * (div_day_idx - 1))
    div_factor = (prev_close - div_amount) / prev_close

    for i, d in enumerate(trading_days):
        op = base_price * (1.0 + 0.002 * i)
        cl = op * 1.001
        # Yahoo adjclose scales pre-ex-div prices down by div_factor; post-ex-div is 1.0
        adj = cl * div_factor if i < div_day_idx else cl
        bars.append(
            DailyBar(
                ticker=ticker,
                trade_date=d,
                open_price=op,
                close_price=cl,
                adj_close=adj,
            )
        )
    div_event = DividendEvent(ex_date=trading_days[div_day_idx], amount=div_amount)
    return bars, [div_event]


def test_wmt_3for1_split_and_dividend_21d_open_to_open() -> None:
    # WMT: 3:1 split on 2024-02-26 + $0.208 quarterly dividend on 2024-03-14
    bars, divs = _build_split_div_series(
        ticker="WMT",
        start_date=date(2024, 2, 20),
        n_days=26,
        base_price=58.0,
        div_day_idx=15,
        div_amount=0.208,
    )
    splits = [SplitEvent(ex_date=date(2024, 2, 26), numerator=3.0, denominator=1.0)]
    entry = bars[0].trade_date

    adj_ret = compute_open_to_open_return(bars, entry, 21)
    ev_ret = reconstruct_total_return_from_events(
        bars,
        entry,
        21,
        splits=splits,
        dividends=divs,
        bars_already_split_adjusted=True,
    )
    raw_unadj_ret = (bars[21].open_price - bars[0].open_price) / bars[0].open_price

    assert adj_ret is not None and ev_ret is not None
    # Dividend-adjusted return must exceed raw price-only return by ~div yield (~0.36%)
    assert adj_ret > raw_unadj_ret + 0.003
    assert adj_ret == pytest.approx(ev_ret, rel=1e-4)


def test_nvda_10for1_raw_unadjusted_split_reconciles() -> None:
    # Verify raw unadjusted 10:1 split (e.g. pre-split $1,100 -> post-split $110) reconciles
    start = date(2024, 6, 3)
    trading_days: list[date] = []
    cur = start
    while len(trading_days) < 25:
        if cur.weekday() < 5:
            trading_days.append(cur)
        cur += timedelta(days=1)

    split_idx = 5  # 2024-06-10
    raw_bars: list[DailyBar] = []
    adj_bars: list[DailyBar] = []
    for i, d in enumerate(trading_days):
        true_p = 110.0 * (1.0 + 0.003 * i)
        if i < split_idx:
            raw_bars.append(DailyBar("NVDA", d, true_p * 10.0, true_p * 10.0, adj_close=None))
            adj_bars.append(DailyBar("NVDA", d, true_p, true_p, adj_close=true_p))
        else:
            raw_bars.append(DailyBar("NVDA", d, true_p, true_p, adj_close=None))
            adj_bars.append(DailyBar("NVDA", d, true_p, true_p, adj_close=true_p))

    splits = [SplitEvent(ex_date=trading_days[split_idx], numerator=10.0, denominator=1.0)]
    ret_from_adj = compute_open_to_open_return(adj_bars, trading_days[0], 21)
    ret_from_raw_ev = reconstruct_total_return_from_events(
        raw_bars,
        trading_days[0],
        21,
        splits=splits,
        dividends=[],
        bars_already_split_adjusted=False,
    )
    assert ret_from_adj is not None and ret_from_raw_ev is not None
    assert ret_from_adj == pytest.approx(ret_from_raw_ev, rel=1e-9)
