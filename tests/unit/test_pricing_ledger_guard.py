"""Unit tests for dated pricing, thinking billing, SQLite ledger, R1-R9 guard, and chunking."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from pit_alpha.config import load_budget_config, load_models_config, load_pricing_config
from pit_alpha.llm.batch import BatchRequestItem, chunk_batch_requests
from pit_alpha.llm.guard import BudgetGuard, BudgetGuardError
from pit_alpha.llm.ledger import SQLiteLedger
from pit_alpha.llm.pricing import compute_cost_usd, resolve_effective_rates


def test_dated_pricing_and_thinking_rate() -> None:
    pricing = load_pricing_config()
    h_rates = resolve_effective_rates(
        pricing,
        "gemini-4-hydrogen",
        "batch",
        at_utc=datetime(2026, 12, 20, 0, 0, tzinfo=UTC),
    )
    assert h_rates.input_per_million == pytest.approx(0.75)
    assert h_rates.output_per_million == pytest.approx(3.75)

    # Dated pricing window for gemini-3.8-flash (intro through 2026-12-31, standard 2027-01-01)
    f38_intro = resolve_effective_rates(
        pricing,
        "gemini-3.8-flash",
        "batch",
        at_utc=datetime(2026, 12, 26, 0, 0, tzinfo=UTC),
    )
    assert f38_intro.input_per_million == pytest.approx(0.375)
    assert f38_intro.output_per_million == pytest.approx(1.875)
    f38_std = resolve_effective_rates(
        pricing,
        "gemini-3.8-flash",
        "batch",
        at_utc=datetime(2027, 1, 2, 0, 0, tzinfo=UTC),
    )
    assert f38_std.input_per_million == pytest.approx(0.75)
    assert f38_std.output_per_million == pytest.approx(3.75)

    # R9: thinking tokens billed at full output rate
    cost = compute_cost_usd(
        pricing,
        model="gemini-3.1-flash-lite",
        mode="batch",
        prompt_tokens=1_000_000,
        candidates_tokens=500_000,
        thoughts_tokens=500_000,
        cached_tokens=0,
        at_utc=datetime(2026, 12, 20, 0, 0, tzinfo=UTC),
    )
    assert cost == pytest.approx(0.125 + 0.75)


def test_budget_guard_deadlines_caps_and_ladder_pilot(tmp_path: Path) -> None:
    pricing = load_pricing_config()
    models = load_models_config()
    budget = load_budget_config()
    ledger = SQLiteLedger(tmp_path / "ledger.sqlite")
    guard = BudgetGuard(pricing, models, budget, ledger)

    # R2: No live Gemini 4 from 2027-01-12
    with pytest.raises(BudgetGuardError, match=r"\[R2\]"):
        guard.validate_request(
            model="gemini-4-hydrogen",
            mode="live",
            purpose="smoke",
            estimated_cost_usd=0.05,
            at_utc=datetime(2027, 1, 12, 0, 0, tzinfo=UTC),
        )

    # R1: Multi-tier masking ladder pilot ($1.88 <= $4.00 live cap)
    guard.validate_request(
        model="gemini-3.1-flash-lite",
        mode="live",
        purpose="pilot_ladder",
        estimated_cost_usd=1.88,
        n_requests=600,
        at_utc=datetime(2026, 12, 20, 0, 0, tzinfo=UTC),
    )
    with pytest.raises(BudgetGuardError, match=r"\[R7\]"):
        guard.validate_request(
            model="gemini-3.1-flash-lite",
            mode="live",
            purpose="pilot_ladder",
            estimated_cost_usd=4.05,
            n_requests=600,
            at_utc=datetime(2026, 12, 20, 0, 0, tzinfo=UTC),
        )

    # Gemini 4 Masking-Gap capped at 120 paired filings (240 requests)
    with pytest.raises(BudgetGuardError, match="120"):
        guard.validate_request(
            model="gemini-4-hydrogen",
            mode="batch",
            purpose="masking_gap",
            estimated_cost_usd=5.00,
            n_requests=242,
            at_utc=datetime(2026, 12, 20, 0, 0, tzinfo=UTC),
        )

    # R7: Hard $40.00 cap & gemini-4-carbon $2.00 headroom check
    ledger.record_call(
        model="gemini-3.1-flash-lite",
        mode="batch",
        purpose="bulk",
        prompt_tokens=1_000_000,
        cached_tokens=0,
        candidates_tokens=100_000,
        thoughts_tokens=0,
        cost_usd=38.50,
    )
    with pytest.raises(BudgetGuardError, match="headroom"):
        guard.validate_request(
            model="gemini-4-carbon",
            mode="batch",
            purpose="gold",
            estimated_cost_usd=0.98,
            at_utc=datetime(2026, 12, 26, 0, 0, tzinfo=UTC),
        )
    with pytest.raises(BudgetGuardError, match="exceeds PIT-Alpha hard cap"):
        guard.validate_request(
            model="gemini-3.1-flash-lite",
            mode="batch",
            purpose="bulk",
            estimated_cost_usd=1.60,
            at_utc=datetime(2026, 12, 26, 0, 0, tzinfo=UTC),
        )


def test_batch_token_chunking_enforces_1_5m_cap() -> None:
    items = [
        BatchRequestItem(
            custom_id=f"req-{i}",
            model="gemini-3.1-flash-lite",
            condition="L3" if i % 2 else "L0",
            form="10-K",
            accession_number=f"0000000001-2024-{i:06d}",
            prompt="x" * 100,
            estimated_input_tokens=600_000,
        )
        for i in range(5)
    ]
    chunks = chunk_batch_requests(items, max_input_tokens=1_500_000)
    assert len(chunks) == 3
    for chunk in chunks:
        assert sum(x.estimated_input_tokens for x in chunk) <= 1_500_000
