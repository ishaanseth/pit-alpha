"""First strictly-post-acceptance market open & split/dividend-adjusted open-to-open returns."""

from __future__ import annotations

from datetime import date, datetime, time
from zoneinfo import ZoneInfo

from pit_alpha.prices.fetch import DividendEvent, SplitEvent
from pit_alpha.prices.stooq import DailyBar

ET_TZ = ZoneInfo("America/New_York")
MARKET_OPEN_ET = time(9, 30, 0)


def first_entry_trade_date(
    acceptance_utc: datetime,
    trading_dates: list[date],
) -> date | None:
    """Return the first regular-session open (09:30 ET) strictly after acceptance_utc."""
    acc_et = acceptance_utc.astimezone(ET_TZ)
    for d in sorted(trading_dates):
        session_open = datetime.combine(d, MARKET_OPEN_ET, tzinfo=ET_TZ)
        if session_open > acc_et:
            return d
    return None


def compute_open_to_open_return(
    bars: list[DailyBar],
    entry_date: date,
    horizon_days: int,
) -> float | None:
    """Compute split- and dividend-adjusted open-to-open return over horizon_days sessions."""
    if horizon_days <= 0:
        raise ValueError("horizon_days must be positive")
    ordered = sorted(bars, key=lambda b: b.trade_date)
    dates = [b.trade_date for b in ordered]
    try:
        idx = dates.index(entry_date)
    except ValueError:
        return None
    exit_idx = idx + horizon_days
    if exit_idx >= len(ordered):
        return None
    entry_open = ordered[idx].adjusted_open
    exit_open = ordered[exit_idx].adjusted_open
    if entry_open <= 0:
        return None
    return (exit_open - entry_open) / entry_open


def reconstruct_total_return_from_events(
    bars: list[DailyBar],
    entry_date: date,
    horizon_days: int,
    *,
    splits: list[SplitEvent],
    dividends: list[DividendEvent],
    bars_already_split_adjusted: bool = True,
) -> float | None:
    """Cross-check open-to-open total return explicitly from events=div,split.

    Applies dividend reinvestment factors (1 - D / prev_close) on each ex-dividend date
    and split ratios (numerator / denominator) when bars are not already split-adjusted.
    """
    ordered = sorted(bars, key=lambda b: b.trade_date)
    dates = [b.trade_date for b in ordered]
    try:
        idx = dates.index(entry_date)
    except ValueError:
        return None
    exit_idx = idx + horizon_days
    if exit_idx >= len(ordered):
        return None

    exit_date = ordered[exit_idx].trade_date
    entry_op = ordered[idx].open_price
    exit_op = ordered[exit_idx].open_price
    if entry_op <= 0:
        return None

    # Accumulate split multiplier (if raw unadjusted) and dividend total-return multiplier
    mult = 1.0
    if not bars_already_split_adjusted:
        for sp in splits:
            if entry_date < sp.ex_date <= exit_date and sp.denominator > 0:
                mult *= sp.numerator / sp.denominator

    close_by_date = {b.trade_date: b.close_price for b in ordered}
    for dv in dividends:
        if entry_date < dv.ex_date <= exit_date:
            # Find prior trading day close
            prior_dates = [d for d in dates if d < dv.ex_date]
            if not prior_dates:
                continue
            prev_close = close_by_date[prior_dates[-1]]
            if prev_close > dv.amount > 0:
                mult *= prev_close / (prev_close - dv.amount)

    return ((exit_op * mult) - entry_op) / entry_op


def compute_excess_returns(
    raw_returns: dict[str, float | None],
) -> dict[str, float | None]:
    """Demean returns against the equal-weighted cross-sectional mean of available firms."""
    valid = [r for r in raw_returns.values() if r is not None]
    if not valid:
        return dict.fromkeys(raw_returns, None)
    ew_mean = sum(valid) / len(valid)
    return {k: (None if v is None else v - ew_mean) for k, v in raw_returns.items()}
