"""Daily equity bar fetcher: Stooq primary -> Yahoo Finance v8 chart fallback (events=div,split)."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from pit_alpha.prices.stooq import DailyBar, parse_stooq_csv

ET_TZ = ZoneInfo("America/New_York")
# 2023-01-01 to 2026-12-20 UTC
DEFAULT_PERIOD1 = 1672531200
DEFAULT_PERIOD2 = 1797724800


@dataclass(frozen=True)
class SplitEvent:
    ex_date: date
    numerator: float
    denominator: float


@dataclass(frozen=True)
class DividendEvent:
    ex_date: date
    amount: float


@dataclass(frozen=True)
class PriceFetchResult:
    ticker: str
    source: str  # "stooq", "yahoo_fallback", or "missing"
    bars: list[DailyBar]
    splits: list[SplitEvent] = field(default_factory=list)
    dividends: list[DividendEvent] = field(default_factory=list)


def parse_yahoo_chart_json(
    payload: dict[str, Any],
    *,
    ticker: str,
) -> tuple[list[DailyBar], list[SplitEvent], list[DividendEvent]]:
    """Parse Yahoo Finance v8 chart JSON (with adjclose + events=div,split)."""
    chart = payload.get("chart", {})
    results = chart.get("result") or []
    if not results:
        return [], [], []
    entry = results[0]
    timestamps = entry.get("timestamp") or []
    indicators = entry.get("indicators", {})
    quote_list = indicators.get("quote") or []
    adj_list = indicators.get("adjclose") or []
    if not timestamps or not quote_list:
        return [], [], []
    quote = quote_list[0]
    opens = quote.get("open") or []
    closes = quote.get("close") or []
    adj_closes = adj_list[0].get("adjclose") if adj_list and isinstance(adj_list[0], dict) else None

    by_date: dict[str, DailyBar] = {}
    for idx, ts in enumerate(timestamps):
        if ts is None or idx >= len(opens) or idx >= len(closes):
            continue
        op = opens[idx]
        cl = closes[idx]
        if op is None or cl is None:
            continue
        ac: float | None = None
        if adj_closes is not None and idx < len(adj_closes) and adj_closes[idx] is not None:
            ac = float(adj_closes[idx])
        dt_et = datetime.fromtimestamp(int(ts), tz=UTC).astimezone(ET_TZ).date()
        by_date[dt_et.isoformat()] = DailyBar(
            ticker=ticker.upper(),
            trade_date=dt_et,
            open_price=float(op),
            close_price=float(cl),
            adj_close=ac,
        )

    events = entry.get("events") or {}
    splits: list[SplitEvent] = []
    for sp in (events.get("splits") or {}).values():
        if isinstance(sp, dict) and sp.get("date") is not None:
            ex_d = datetime.fromtimestamp(int(sp["date"]), tz=UTC).astimezone(ET_TZ).date()
            splits.append(
                SplitEvent(
                    ex_date=ex_d,
                    numerator=float(sp.get("numerator", 1.0)),
                    denominator=float(sp.get("denominator", 1.0)),
                )
            )
    splits.sort(key=lambda s: s.ex_date)

    dividends: list[DividendEvent] = []
    for dv in (events.get("dividends") or {}).values():
        if isinstance(dv, dict) and dv.get("date") is not None and dv.get("amount") is not None:
            ex_d = datetime.fromtimestamp(int(dv["date"]), tz=UTC).astimezone(ET_TZ).date()
            dividends.append(DividendEvent(ex_date=ex_d, amount=float(dv["amount"])))
    dividends.sort(key=lambda d: d.ex_date)

    return sorted(by_date.values(), key=lambda b: b.trade_date), splits, dividends


def _is_valid_stooq_csv(text: str) -> bool:
    stripped = text.lstrip()
    return stripped.startswith("Date,") and len(stripped.splitlines()) > 1


def fetch_daily_bars(
    ticker: str,
    *,
    cache_dir: Path,
    client: httpx.Client | None = None,
    period1: int = DEFAULT_PERIOD1,
    period2: int = DEFAULT_PERIOD2,
    throttle_sec: float = 0.12,
    skip_stooq: bool = False,
    sleeper: Callable[[float], None] | None = None,
) -> PriceFetchResult:
    """Fetch daily OHLC bars (Stooq CSV primary, Yahoo v8 chart + events=div,split fallback)."""
    norm_ticker = ticker.strip().upper()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{norm_ticker.replace('/', '_')}.json"
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        # Invalidate old cache files lacking adjclose/events metadata
        if cached.get("schema_v") == 2:
            bars = [
                DailyBar(
                    ticker=norm_ticker,
                    trade_date=datetime.fromisoformat(b["d"]).date(),
                    open_price=float(b["o"]),
                    close_price=float(b["c"]),
                    adj_close=float(b["a"]) if b.get("a") is not None else None,
                )
                for b in cached.get("bars", [])
            ]
            splits = [
                SplitEvent(
                    ex_date=datetime.fromisoformat(s["d"]).date(),
                    numerator=float(s["n"]),
                    denominator=float(s["den"]),
                )
                for s in cached.get("splits", [])
            ]
            divs = [
                DividendEvent(
                    ex_date=datetime.fromisoformat(dv["d"]).date(),
                    amount=float(dv["amt"]),
                )
                for dv in cached.get("dividends", [])
            ]
            return PriceFetchResult(
                ticker=norm_ticker,
                source=str(cached.get("source", "missing")),
                bars=bars,
                splits=splits,
                dividends=divs,
            )

    own_client = client is None
    http = client or httpx.Client(
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=20.0,
        follow_redirects=True,
    )
    sleep_fn = sleeper or time.sleep

    try:
        # 1. Primary: Stooq CSV (April 2026 apikey gate returns non-CSV HTML -> fallback cleanly)
        if not skip_stooq:
            stooq_sym = norm_ticker.lower().replace(".", "-")
            stooq_url = f"https://stooq.com/q/d/l/?s={stooq_sym}.us&i=d"
            try:
                r_stooq = http.get(stooq_url)
                if r_stooq.status_code == 200 and _is_valid_stooq_csv(r_stooq.text):
                    bars = parse_stooq_csv(r_stooq.text, ticker=norm_ticker)
                    if bars:
                        _save_cache(cache_file, "stooq", bars, [], [])
                        return PriceFetchResult(ticker=norm_ticker, source="stooq", bars=bars)
            except httpx.HTTPError:
                pass

        # 2. Fallback: Yahoo Finance v8 chart JSON with events=div,split
        yahoo_sym = norm_ticker.replace(".", "-")
        yahoo_url = (
            f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo_sym}"
            f"?period1={period1}&period2={period2}&interval=1d&events=div,split"
        )
        for attempt in range(3):
            if throttle_sec > 0:
                sleep_fn(throttle_sec)
            try:
                r_yahoo = http.get(yahoo_url)
                if r_yahoo.status_code == 200:
                    bars, splits, divs = parse_yahoo_chart_json(r_yahoo.json(), ticker=norm_ticker)
                    if bars:
                        _save_cache(cache_file, "yahoo_fallback", bars, splits, divs)
                        return PriceFetchResult(
                            ticker=norm_ticker,
                            source="yahoo_fallback",
                            bars=bars,
                            splits=splits,
                            dividends=divs,
                        )
                    break
                if r_yahoo.status_code == 429 and attempt < 2:
                    sleep_fn(1.0 * (2**attempt))
                    continue
                break
            except (httpx.HTTPError, ValueError):
                break

        _save_cache(cache_file, "missing", [], [], [])
        return PriceFetchResult(ticker=norm_ticker, source="missing", bars=[])
    finally:
        if own_client:
            http.close()


def _save_cache(
    path: Path,
    source: str,
    bars: list[DailyBar],
    splits: list[SplitEvent],
    dividends: list[DividendEvent],
) -> None:
    payload = {
        "schema_v": 2,
        "source": source,
        "bars": [
            {"d": b.trade_date.isoformat(), "o": b.open_price, "c": b.close_price, "a": b.adj_close}
            for b in bars
        ],
        "splits": [
            {"d": s.ex_date.isoformat(), "n": s.numerator, "den": s.denominator} for s in splits
        ],
        "dividends": [{"d": dv.ex_date.isoformat(), "amt": dv.amount} for dv in dividends],
    }
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
