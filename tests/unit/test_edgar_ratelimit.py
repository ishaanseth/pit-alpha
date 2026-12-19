"""Unit tests for SEC EDGAR 8 req/sec rate limiter, User-Agent validation, cache, and backoff."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from pit_alpha.edgar.client import (
    EdgarClient,
    EdgarClientError,
    TokenBucketRateLimiter,
    validate_user_agent,
)


def test_user_agent_validation() -> None:
    assert validate_user_agent("Ishaan Seth ishaanseth2005@gmail.com")
    for bad in ("", "   ", "NoEmailHeader", "Test test@example.com"):
        with pytest.raises(EdgarClientError):
            validate_user_agent(bad)


def test_token_bucket_caps_at_8_rps() -> None:
    with pytest.raises(ValueError):
        TokenBucketRateLimiter(rate_per_sec=10.0)

    now = [0.0]
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    limiter = TokenBucketRateLimiter(
        rate_per_sec=8.0,
        capacity=1.0,
        clock=fake_clock,
        sleeper=fake_sleep,
    )
    assert limiter.acquire() == 0.0
    slept = limiter.acquire()
    assert slept == pytest.approx(0.125)
    assert sum(sleeps) == pytest.approx(0.125)


def test_edgar_client_backoff_and_local_cache(tmp_path: Path) -> None:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        assert "User-Agent" in request.headers
        if calls["count"] == 1:
            return httpx.Response(429, text="rate limited")
        return httpx.Response(200, text='{"ok": true}')

    sleeps: list[float] = []
    limiter = TokenBucketRateLimiter(
        rate_per_sec=8.0,
        capacity=8.0,
        clock=lambda: 0.0,
        sleeper=lambda dt: sleeps.append(dt),
    )
    client = EdgarClient(
        user_agent="Ishaan Seth ishaanseth2005@gmail.com",
        cache_dir=tmp_path / "cache",
        rate_limiter=limiter,
        transport=httpx.MockTransport(handler),
        base_backoff_sec=0.1,
        sleeper=lambda dt: sleeps.append(dt),
    )
    try:
        first = client.get_text("https://data.sec.gov/submissions/CIK0000100001.json")
        second = client.get_text("https://data.sec.gov/submissions/CIK0000100001.json")
        assert first == '{"ok": true}'
        assert second == '{"ok": true}'
        # 2 HTTP calls (429 + 200), then 3rd read served from disk cache
        assert calls["count"] == 2
        assert sleeps == [0.1]
    finally:
        client.close()
