"""Local SQLite cumulative gross GCP spend estimator ($150 cumulative / $10 per launch)."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path


class GcpBudgetError(RuntimeError):
    """Raised when a GCP workload launch would exceed cumulative or single-launch caps."""


class GcpSpendLedger:
    def __init__(
        self,
        db_path: Path,
        *,
        cumulative_cap_usd: float = 150.00,
        single_launch_cap_usd: float = 10.00,
    ) -> None:
        self.db_path = db_path
        self.cumulative_cap_usd = cumulative_cap_usd
        self.single_launch_cap_usd = single_launch_cap_usd
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gcp_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_utc TEXT NOT NULL,
                    workload TEXT NOT NULL,
                    estimated_gross_usd REAL NOT NULL,
                    notes TEXT
                )
                """
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def cumulative_spent_usd(self) -> float:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(estimated_gross_usd), 0.0) FROM gcp_ledger"
            ).fetchone()
            return float(row[0]) if row else 0.0

    def check_and_record_launch(
        self,
        *,
        workload: str,
        estimated_gross_usd: float,
        notes: str = "",
    ) -> float:
        if estimated_gross_usd < 0:
            raise ValueError("estimated_gross_usd must be non-negative")
        if estimated_gross_usd > self.single_launch_cap_usd:
            raise GcpBudgetError(
                f"Single launch estimate ${estimated_gross_usd:.2f} exceeds "
                f"single-launch cap ${self.single_launch_cap_usd:.2f}."
            )
        current = self.cumulative_spent_usd()
        if current + estimated_gross_usd > self.cumulative_cap_usd:
            raise GcpBudgetError(
                f"Cumulative GCP estimate ${current + estimated_gross_usd:.2f} exceeds "
                f"hard cap ${self.cumulative_cap_usd:.2f}."
            )
        ts = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO gcp_ledger (created_utc, workload, estimated_gross_usd, notes) "
                "VALUES (?, ?, ?, ?)",
                (ts, workload, estimated_gross_usd, notes),
            )
        return current + estimated_gross_usd
