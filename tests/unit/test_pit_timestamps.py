"""Unit tests for EDGAR America/New_York acceptanceDatetime parsing and entry-open timing."""

from __future__ import annotations

from datetime import UTC, date, datetime

from pit_alpha.edgar.submissions import (
    parse_acceptance_datetime,
    verify_against_index_accepted,
)
from pit_alpha.prices.returns import first_entry_trade_date


def test_est_and_edt_misleading_z_parsing_and_index_match() -> None:
    # Winter (EST = UTC-5): 2024-02-01 16:15 ET -> 21:15 UTC
    est = parse_acceptance_datetime("2024-02-01T16:15:00.000Z")
    assert est.acceptance_date == date(2024, 2, 1)
    assert est.acceptance_utc == datetime(2024, 2, 1, 21, 15, 0, tzinfo=UTC)
    assert verify_against_index_accepted("2024-02-01T16:15:00.000Z", "2024-02-01 16:15:00")

    # Summer (EDT = UTC-4): 2026-08-03 07:45 ET -> 11:45 UTC
    edt = parse_acceptance_datetime("2026-08-03T07:45:00.000Z")
    assert edt.acceptance_date == date(2026, 8, 3)
    assert edt.acceptance_utc == datetime(2026, 8, 3, 11, 45, 0, tzinfo=UTC)
    assert verify_against_index_accepted("2026-08-03T07:45:00.000Z", "2026-08-03 07:45:00")


def test_first_entry_trade_date_strictly_after_acceptance() -> None:
    trading_days = [date(2024, 2, 1), date(2024, 2, 2), date(2024, 2, 5)]

    # Accepted before 09:30 ET -> enters same morning's open
    pre_open = parse_acceptance_datetime("2024-02-01T08:15:00.000Z")
    assert first_entry_trade_date(pre_open.acceptance_utc, trading_days) == date(2024, 2, 1)

    # Accepted at exact 09:30 ET -> strictly after, so next session
    exact_open = parse_acceptance_datetime("2024-02-01T09:30:00.000Z")
    assert first_entry_trade_date(exact_open.acceptance_utc, trading_days) == date(2024, 2, 2)

    # Accepted after close -> next trading day's open
    after_close = parse_acceptance_datetime("2024-02-01T16:15:00.000Z")
    assert first_entry_trade_date(after_close.acceptance_utc, trading_days) == date(2024, 2, 2)
