"""Stooq daily OHLC bar parser and DailyBar model with split/dividend-adjusted open."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from io import StringIO


@dataclass(frozen=True)
class DailyBar:
    ticker: str
    trade_date: date
    open_price: float
    close_price: float
    adj_close: float | None = None

    @property
    def adjusted_open(self) -> float:
        """Split- and dividend-adjusted open price: open * (adj_close / close)."""
        if self.adj_close is not None and self.close_price > 0:
            return float(self.open_price * (self.adj_close / self.close_price))
        return float(self.open_price)


def parse_stooq_csv(csv_text: str, *, ticker: str) -> list[DailyBar]:
    """Parse Stooq daily CSV text into chronologically sorted DailyBar records."""
    bars: list[DailyBar] = []
    reader = csv.DictReader(StringIO(csv_text.strip()))
    for row in reader:
        raw_date = row.get("Date") or row.get("date")
        raw_open = row.get("Open") or row.get("open")
        raw_close = row.get("Close") or row.get("close")
        if not raw_date or not raw_open or not raw_close:
            continue
        bars.append(
            DailyBar(
                ticker=ticker.upper(),
                trade_date=date.fromisoformat(raw_date.strip()),
                open_price=float(raw_open),
                close_price=float(raw_close),
                adj_close=None,
            )
        )
    bars.sort(key=lambda b: b.trade_date)
    return bars
