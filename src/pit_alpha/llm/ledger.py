"""Local SQLite spend ledger for Gemini API calls and in-flight batch reservations."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pit_alpha.llm.pricing import CallMode

CallPurpose = Literal["bulk", "gold", "masking_gap", "reid_batch", "pilot_ladder", "smoke", "dev"]


@dataclass(frozen=True)
class LedgerSummary:
    spent_usd: float
    in_flight_usd: float
    live_spent_usd: float
    total_calls: int
    total_prompt_tokens: int
    total_cached_tokens: int
    total_candidates_tokens: int
    total_thoughts_tokens: int


class SQLiteLedger:
    """Persistent local SQLite spend ledger (mirrored to BigQuery via load jobs)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_utc TEXT NOT NULL,
                    model TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    purpose TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    cached_tokens INTEGER NOT NULL,
                    candidates_tokens INTEGER NOT NULL,
                    thoughts_tokens INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    request_id TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS batch_reservations (
                    batch_id TEXT PRIMARY KEY,
                    created_utc TEXT NOT NULL,
                    model TEXT NOT NULL,
                    reserved_usd REAL NOT NULL,
                    status TEXT NOT NULL
                )
                """
            )

    def record_call(
        self,
        *,
        model: str,
        mode: CallMode,
        purpose: CallPurpose,
        prompt_tokens: int,
        cached_tokens: int,
        candidates_tokens: int,
        thoughts_tokens: int,
        cost_usd: float,
        request_id: str | None = None,
        created_utc: datetime | None = None,
    ) -> None:
        ts = (created_utc or datetime.now(UTC)).astimezone(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO llm_ledger (
                    created_utc, model, mode, purpose, prompt_tokens, cached_tokens,
                    candidates_tokens, thoughts_tokens, cost_usd, request_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    model,
                    mode,
                    purpose,
                    prompt_tokens,
                    cached_tokens,
                    candidates_tokens,
                    thoughts_tokens,
                    cost_usd,
                    request_id,
                ),
            )

    def reserve_batch(self, batch_id: str, model: str, reserved_usd: float) -> None:
        ts = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO batch_reservations (
                    batch_id, created_utc, model, reserved_usd, status
                ) VALUES (?, ?, ?, ?, 'IN_FLIGHT')
                """,
                (batch_id, ts, model, reserved_usd),
            )

    def release_batch(self, batch_id: str, status: str = "COMPLETED") -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE batch_reservations SET status = ? WHERE batch_id = ?",
                (status, batch_id),
            )

    def count_calls(
        self, *, model: str, mode: CallMode | None = None, purpose: CallPurpose | None = None
    ) -> int:
        clauses = ["model = ?"]
        params: list[object] = [model]
        if mode is not None:
            clauses.append("mode = ?")
            params.append(mode)
        if purpose is not None:
            clauses.append("purpose = ?")
            params.append(purpose)
        query = f"SELECT COUNT(*) FROM llm_ledger WHERE {' AND '.join(clauses)}"
        with self._connect() as conn:
            row = conn.execute(query, params).fetchone()
            return int(row[0]) if row else 0

    def summary(self) -> LedgerSummary:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COALESCE(SUM(cost_usd), 0.0),
                    COALESCE(SUM(CASE WHEN mode = 'live' THEN cost_usd ELSE 0.0 END), 0.0),
                    COUNT(*),
                    COALESCE(SUM(prompt_tokens), 0),
                    COALESCE(SUM(cached_tokens), 0),
                    COALESCE(SUM(candidates_tokens), 0),
                    COALESCE(SUM(thoughts_tokens), 0)
                FROM llm_ledger
                """
            ).fetchone()
            inf = conn.execute(
                "SELECT COALESCE(SUM(reserved_usd), 0.0) FROM batch_reservations "
                "WHERE status = 'IN_FLIGHT'"
            ).fetchone()
        return LedgerSummary(
            spent_usd=float(row[0]),
            in_flight_usd=float(inf[0]) if inf else 0.0,
            live_spent_usd=float(row[1]),
            total_calls=int(row[2]),
            total_prompt_tokens=int(row[3]),
            total_cached_tokens=int(row[4]),
            total_candidates_tokens=int(row[5]),
            total_thoughts_tokens=int(row[6]),
        )
