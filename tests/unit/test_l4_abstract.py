"""Unit tests for Stage A L4 abstractive anonymizer, post-sanitizer, and ratio fidelity."""

from __future__ import annotations

import json

import pytest

from pit_alpha.edgar.xbrl import AsFiledXbrlMetrics
from pit_alpha.masking.l4_abstract import (
    build_l4_anonymizer_prompt,
    compute_ratio_f1,
    parse_and_sanitize_l4_dossier,
    render_l4_dossier_text,
    score_l4_ratio_fidelity,
)


def test_l4_sanitizer_strips_leaked_dollars_entities_and_rounds() -> None:
    raw_json = json.dumps(
        {
            "sector_archetype": "retail_consumer",
            "period_type": "quarterly",
            "revenue_yoy_pct": 6.34,
            "operating_income_yoy_pct": 9.81,
            "gross_margin_pct": 24.37,
            "gross_margin_change_bps": 43.0,
            "operating_margin_pct": 14.92,
            "operating_margin_change_bps": 28.0,
            "net_margin_pct": 10.12,
            "cash_to_revenue_pct": 25.0,
            "debt_to_revenue_pct": 50.0,
            "cash_to_debt_ratio": 0.50,
            "guidance_direction": "raise",
            "liquidity_concern": False,
            "going_concern": False,
            "segment_drivers": [
                "Walmart (WMT) grew $12.4 billion in Texas stores during 2024.",
                "Segment B expanded recurring fee volume by 8.5% YoY.",
            ],
            "cost_and_margin_drivers": ["Supply chain productivity improved 40 bps."],
            "liquidity_and_capital_notes": ["Cash totaled 159,434 million with healthy coverage."],
            "abstract_risk_catalysts": ["Macro demand softness and wage inflation."],
        }
    )
    dossier = parse_and_sanitize_l4_dossier(
        raw_json,
        company_name="Walmart Inc.",
        tickers=["WMT"],
        cik="0000104169",
        reference_fiscal_year=2024,
        pass_idx=1,
    )
    rendered = render_l4_dossier_text(dossier)
    assert "Walmart" not in rendered
    assert "WMT" not in rendered
    assert "$12.4" not in rendered
    assert "159,434" not in rendered
    assert "Texas" not in rendered
    assert "2024" not in rendered
    # Pass 1 rounds percentages to nearest 0.5% and bps to nearest 10 bps
    assert dossier.revenue_yoy_pct == pytest.approx(6.5)
    assert dossier.gross_margin_change_bps == pytest.approx(40.0)

    # Verify scale-invariant ratio fidelity against as-filed XBRL
    xbrl = AsFiledXbrlMetrics(
        accession_number="0000104169-24-000056",
        revenue=1000.0,
        operating_income=150.0,
        cash_and_equivalents=250.0,
        total_debt=500.0,
    )
    checks = score_l4_ratio_fidelity(dossier, xbrl)
    assert all(c.matched is True for c in checks)
    assert compute_ratio_f1(checks) == pytest.approx(1.0)


def test_l4_prompt_tightens_across_passes() -> None:
    p0 = build_l4_anonymizer_prompt(filing_text="Sample MD&A", form="10-Q", pass_idx=0)
    p1 = build_l4_anonymizer_prompt(filing_text="Sample MD&A", form="10-Q", pass_idx=1)
    p2 = build_l4_anonymizer_prompt(filing_text="Sample MD&A", form="10-Q", pass_idx=2)
    assert "PASS 1" not in p0
    assert "PASS 1" in p1
    assert "PASS 2" in p2
