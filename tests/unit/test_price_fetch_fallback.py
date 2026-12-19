"""Unit tests for Stooq primary -> Yahoo v8 chart fallback price fetcher."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from pit_alpha.prices.fetch import fetch_daily_bars


def test_stooq_html_triggers_yahoo_fallback_and_caches(tmp_path: Path) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        if "stooq.com" in url:
            return httpx.Response(
                200, text="<!DOCTYPE html><html><noscript>blocked</noscript></html>"
            )
        if "finance.yahoo.com" in url:
            return httpx.Response(
                200,
                json={
                    "chart": {
                        "result": [
                            {
                                "timestamp": [1704292200, 1704378600],
                                "indicators": {
                                    "quote": [
                                        {
                                            "open": [100.0, 102.5],
                                            "close": [101.0, 103.0],
                                        }
                                    ]
                                },
                            }
                        ]
                    }
                },
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first = fetch_daily_bars(
            "ALPH",
            cache_dir=tmp_path / "prices",
            client=client,
            throttle_sec=0.0,
        )
        second = fetch_daily_bars(
            "ALPH",
            cache_dir=tmp_path / "prices",
            client=client,
            throttle_sec=0.0,
        )

    assert first.source == "yahoo_fallback"
    assert len(first.bars) == 2
    assert first.bars[0].open_price == pytest.approx(100.0)
    assert first.bars[1].open_price == pytest.approx(102.5)
    # Second fetch served entirely from local cache (only 2 total HTTP calls)
    assert second.source == "yahoo_fallback"
    assert len(calls) == 2
