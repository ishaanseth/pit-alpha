"""Single-process fair-access SEC EDGAR client with 8 req/sec token-bucket limiter."""

from __future__ import annotations

import hashlib
import os
import time
from collections.abc import Callable
from pathlib import Path

import httpx

MAX_ALLOWED_RPS = 8.0


class EdgarClientError(RuntimeError):
    """Raised on SEC EDGAR fair-access configuration or HTTP failures."""


class TokenBucketRateLimiter:
    """Deterministic token-bucket rate limiter capped at <= 8 req/sec."""

    def __init__(
        self,
        rate_per_sec: float = MAX_ALLOWED_RPS,
        capacity: float = 1.0,
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        if rate_per_sec <= 0 or rate_per_sec > MAX_ALLOWED_RPS:
            raise ValueError(
                f"EDGAR rate_per_sec must be in (0, {MAX_ALLOWED_RPS}], got {rate_per_sec}."
            )
        if capacity <= 0 or capacity > MAX_ALLOWED_RPS:
            raise ValueError(f"capacity must be in (0, {MAX_ALLOWED_RPS}], got {capacity}.")
        self.rate_per_sec = float(rate_per_sec)
        self.capacity = float(capacity)
        self._clock = clock or time.monotonic
        self._sleeper = sleeper or time.sleep
        self._tokens = float(capacity)
        self._last_refill = self._clock()

    def acquire(self, tokens: float = 1.0) -> float:
        """Acquire token(s), sleeping if needed, and return total seconds slept."""
        slept = 0.0
        while True:
            now = self._clock()
            elapsed = max(0.0, now - self._last_refill)
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_sec)
            self._last_refill = now
            if self._tokens >= tokens:
                self._tokens -= tokens
                return slept
            deficit = tokens - self._tokens
            wait_sec = deficit / self.rate_per_sec
            self._sleeper(wait_sec)
            slept += wait_sec


def validate_user_agent(user_agent: str | None) -> str:
    """Validate SEC fair-access User-Agent header ('Name email@domain')."""
    if not user_agent or not user_agent.strip():
        raise EdgarClientError(
            "SEC_USER_AGENT must be set (format: 'Name email@domain') per SEC fair-access rules."
        )
    cleaned = user_agent.strip()
    if "@" not in cleaned or "example.com" in cleaned.lower():
        raise EdgarClientError(
            f"SEC_USER_AGENT must include a real contact email address, got: {cleaned!r}"
        )
    return cleaned


class EdgarClient:
    """Rate-limited, locally cached SEC EDGAR HTTP client."""

    def __init__(
        self,
        *,
        user_agent: str | None = None,
        cache_dir: Path | None = None,
        rate_limiter: TokenBucketRateLimiter | None = None,
        transport: httpx.BaseTransport | None = None,
        max_retries: int = 3,
        base_backoff_sec: float = 0.5,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        ua = user_agent if user_agent is not None else os.environ.get("SEC_USER_AGENT")
        self.user_agent = validate_user_agent(ua)
        self.cache_dir = cache_dir
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.rate_limiter = rate_limiter or TokenBucketRateLimiter(rate_per_sec=MAX_ALLOWED_RPS)
        self.max_retries = max_retries
        self.base_backoff_sec = base_backoff_sec
        self._sleeper = sleeper or time.sleep
        self._client = httpx.Client(
            headers={"User-Agent": self.user_agent, "Accept-Encoding": "gzip, deflate"},
            transport=transport,
            timeout=30.0,
        )

    def _cache_path(self, url: str) -> Path | None:
        if self.cache_dir is None:
            return None
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.bin"

    def get_bytes(self, url: str, *, use_cache: bool = True) -> bytes:
        """Fetch URL bytes respecting local cache, 8 req/sec limiter, and 429/503 backoff."""
        cache_path = self._cache_path(url) if use_cache else None
        if cache_path is not None and cache_path.exists():
            return cache_path.read_bytes()

        last_status: int | None = None
        for attempt in range(self.max_retries + 1):
            self.rate_limiter.acquire(1.0)
            resp = self._client.get(url)
            if resp.status_code == 200:
                payload = resp.content
                if cache_path is not None:
                    cache_path.write_bytes(payload)
                return payload
            last_status = resp.status_code
            if resp.status_code in (429, 503) and attempt < self.max_retries:
                backoff = self.base_backoff_sec * (2**attempt)
                self._sleeper(backoff)
                continue
            raise EdgarClientError(f"EDGAR request failed for {url}: HTTP {resp.status_code}")
        raise EdgarClientError(
            f"EDGAR request exhausted retries for {url}: last HTTP {last_status}"
        )

    def get_text(self, url: str, *, use_cache: bool = True) -> str:
        return self.get_bytes(url, use_cache=use_cache).decode("utf-8", errors="replace")

    def close(self) -> None:
        self._client.close()
