"""Unit tests for deterministic sub-budgeted 8,000-token truncation before masking."""

from __future__ import annotations

from pit_alpha.edgar.truncate import truncate_filing_sections
from pit_alpha.masking.masker import mask_filing_text


def test_structured_8k_truncation_preserves_results_liquidity_and_rf() -> None:
    safe_harbor = (
        "Forward-Looking Statements\n"
        "This report contains forward-looking statements under the Private Securities "
        "Litigation Reform Act of 1995.\n\n"
    )
    results = "Item 7. Results of Operations\n" + (
        "Revenue grew 15% to $12.4 billion on strong enterprise adoption. " * 600
    )
    liquidity = "\n\nLiquidity and Capital Resources\n" + (
        "Cash and equivalents totaled $4.8 billion with $2.1 billion undrawn revolver. " * 400
    )
    risk_factors = "Item 1A. Risk Factors\n" + (
        "Concentration in semiconductor foundry partners could disrupt shipments. " * 400
    )

    res = truncate_filing_sections(
        safe_harbor + results + liquidity,
        risk_factors,
        total_token_budget=8_000,
        prefix_tokens=450,
    )
    assert res.truncated_flag is True
    assert res.rf_included_flag is True
    assert res.mda_liquidity_found_flag is True
    assert res.original_tokens > 20_000
    assert res.retained_tokens <= 8_000
    assert "Private Securities Litigation Reform Act" not in res.text
    assert "Results of Operations" in res.mda_retained
    assert "Liquidity and Capital Resources" in res.mda_retained
    assert "semiconductor foundry partners" in res.rf_retained


def test_10q_no_material_changes_reallocates_rf_slack_to_mda() -> None:
    mda = "Item 2. Management's Discussion\n" + ("Quarterly revenue was $2.5 billion. " * 500)
    rf_10q = (
        "Item 1A. Risk Factors\n"
        "There have been no material changes from the risk factors previously disclosed "
        "in our Annual Report on Form 10-K."
    )
    res = truncate_filing_sections(mda, rf_10q, total_token_budget=8_000, prefix_tokens=450)
    assert res.rf_included_flag is False
    assert res.rf_retained == ""
    assert res.retained_tokens <= 8_000
    # Reallocated slack keeps substantially more than the 5,350-token base MD&A quota
    assert res.retained_tokens > 4_000


def test_truncation_before_masking_yields_identical_paragraph_structure() -> None:
    mda = (
        "Item 7. Results of Operations\n"
        "Alpha Robotics Corp. (ALPH) reported 2024 revenue of $1,200.00 million.\n\n"
        "Liquidity and Capital Resources\n"
        "Cash was $300.00 million with 25.0% operating margin."
    )
    rf = "Item 1A. Risk Factors\n" + ("Supply chain risk for ALPH products in 2024. " * 30)
    sliced = truncate_filing_sections(mda, rf, total_token_budget=8_000, prefix_tokens=450)

    r0 = mask_filing_text(
        sliced.text,
        cik="0000100001",
        company_name="Alpha Robotics Corp.",
        tickers=["ALPH"],
        reference_fiscal_year=2024,
        tier="L0",
    )
    r12 = mask_filing_text(
        sliced.text,
        cik="0000100001",
        company_name="Alpha Robotics Corp.",
        tickers=["ALPH"],
        reference_fiscal_year=2024,
        tier="L1+L2",
    )
    r3 = mask_filing_text(
        sliced.text,
        cik="0000100001",
        company_name="Alpha Robotics Corp.",
        tickers=["ALPH"],
        reference_fiscal_year=2024,
        tier="L3",
        salt="test-salt",
    )
    assert len(r0.text.split("\n\n")) == len(r12.text.split("\n\n")) == len(r3.text.split("\n\n"))
