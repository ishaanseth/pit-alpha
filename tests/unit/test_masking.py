"""Unit tests for L0/L1+L2/L3 masking, log-uniform [0.2, 5.0] scaling, and per-share consistency."""

from __future__ import annotations

import pytest

from pit_alpha.masking.magnitudes import (
    compute_firm_scale_factor,
    scale_currency_amounts,
    unscale_currency,
)
from pit_alpha.masking.masker import mask_filing_text


def test_log_uniform_scale_bounds_and_50_50_balance() -> None:
    scales = [compute_firm_scale_factor(f"{i:010d}", salt="test-salt") for i in range(1, 1001)]
    assert min(scales) >= 0.2
    assert max(scales) <= 5.0
    frac_down = sum(1 for s in scales if s < 1.0) / len(scales)
    # Exact log-uniform on [0.2, 5.0] has median 1.0 (50/50 split)
    assert 0.44 <= frac_down <= 0.56

    # Deterministic across calls for the same firm
    assert compute_firm_scale_factor("0000100001", salt="s1") == compute_firm_scale_factor(
        "100001", salt="s1"
    )


def test_currency_scaling_preserves_share_counts_and_ratios_while_scaling_per_share() -> None:
    sample = (
        "Revenue was $1,000.00 million and net income was $200.00 million, "
        "yielding diluted EPS of $2.00 per share across 100 million diluted shares. "
        "Gross margin was 42.5% (up 150 bps) with a P/E of 20.0x and USD 500 million cash."
    )
    scaled_text, count = scale_currency_amounts(sample, 0.5)
    assert count == 4
    assert "$500.00 million" in scaled_text
    assert "$100.00 million" in scaled_text
    assert "$1.00 per share" in scaled_text
    assert "USD 250 million" in scaled_text
    # Share count, percentages, bps, and dimensionless ratios remain verbatim
    assert "100 million diluted shares" in scaled_text
    assert "42.5%" in scaled_text
    assert "150 bps" in scaled_text
    assert "20.0x" in scaled_text

    assert unscale_currency(500.0, 0.5) == pytest.approx(1000.0)


def test_masking_ladder_tiers_l0_l12_l3() -> None:
    raw = (
        "In Q1 2024, Alpha Robotics Corp. (ALPH, CIK 0000100001) led by CEO Jane Doe "
        "sold NovaCore units. NovaCore generated $400.00 million revenue ($4.00 per share "
        "on 100 million shares) with 25.0% margin as of March 31, 2024."
    )
    r0 = mask_filing_text(
        raw,
        cik="0000100001",
        company_name="Alpha Robotics Corp.",
        tickers=["ALPH"],
        reference_fiscal_year=2024,
        tier="L0",
    )
    assert r0.text == raw
    assert r0.scale_factor == 1.0

    r12 = mask_filing_text(
        raw,
        cik="0000100001",
        company_name="Alpha Robotics Corp.",
        tickers=["ALPH"],
        reference_fiscal_year=2024,
        tier="L1+L2",
    )
    assert "Alpha Robotics" not in r12.text
    assert "ALPH" not in r12.text
    assert "0000100001" not in r12.text
    assert "Jane Doe" not in r12.text
    assert "2024" not in r12.text
    assert "$400.00 million" in r12.text  # Unscaled in L1+L2
    assert r12.scale_factor == 1.0

    r3 = mask_filing_text(
        raw,
        cik="0000100001",
        company_name="Alpha Robotics Corp.",
        tickers=["ALPH"],
        reference_fiscal_year=2024,
        tier="L3",
        salt="fixed-salt",
    )
    assert 0.2 <= r3.scale_factor <= 5.0
    assert "$400.00 million" not in r3.text
    assert "100 million shares" in r3.text
    assert "25.0% margin" in r3.text
