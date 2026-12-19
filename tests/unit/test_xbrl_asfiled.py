"""Unit tests for as-filed XBRL accn lookahead guard and L3 un-scaling cross-check."""

from __future__ import annotations

import pytest

from pit_alpha.edgar.xbrl import extract_canonical_metrics
from pit_alpha.extract.schema import FilingExtraction
from pit_alpha.verify.xbrl_crosscheck import crosscheck_extraction_against_xbrl


def test_as_filed_accn_guard_ignores_later_restatements() -> None:
    companyfacts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {"accn": "0001-2024-000001", "end": "2023-12-31", "val": 1_000_000_000},
                            {"accn": "0001-2025-000099", "end": "2023-12-31", "val": 1_250_000_000},
                        ]
                    }
                },
                "OperatingIncomeLoss": {
                    "units": {
                        "USD": [
                            {"accn": "0001-2024-000001", "end": "2023-12-31", "val": 200_000_000}
                        ]
                    }
                },
                "CashAndCashEquivalentsAtCarryingValue": {
                    "units": {
                        "USD": [
                            {"accn": "0001-2024-000001", "end": "2023-12-31", "val": 300_000_000}
                        ]
                    }
                },
                "LongTermDebt": {
                    "units": {
                        "USD": [
                            {"accn": "0001-2024-000001", "end": "2023-12-31", "val": 400_000_000}
                        ]
                    }
                },
                "DebtCurrent": {
                    "units": {
                        "USD": [
                            {"accn": "0001-2024-000001", "end": "2023-12-31", "val": 50_000_000}
                        ]
                    }
                },
            }
        }
    }
    metrics = extract_canonical_metrics(companyfacts, "0001-2024-000001")
    assert metrics.revenue == pytest.approx(1_000_000_000.0)
    assert metrics.total_debt == pytest.approx(450_000_000.0)

    # Verify L3 un-scaling recovers exact as-filed XBRL match
    scale = 2.75
    extraction = FilingExtraction(
        revenue=1_000_000_000.0 * scale,
        operating_income=200_000_000.0 * scale,
        cash_and_equivalents=300_000_000.0 * scale,
        total_debt=450_000_000.0 * scale,
        guidance_direction="raise",
        liquidity_concern=False,
        going_concern=False,
        forward_tone=0.45,
    )
    checks = crosscheck_extraction_against_xbrl(extraction, metrics, scale_factor=scale)
    assert all(c.matched is True for c in checks)


def test_gold_f1_breaks_out_10k_vs_10q() -> None:
    from pit_alpha.verify.f1 import compute_field_f1_by_form

    g_10k = FilingExtraction(
        revenue=100.0,
        operating_income=20.0,
        cash_and_equivalents=30.0,
        total_debt=40.0,
        guidance_direction="raise",
        liquidity_concern=False,
        going_concern=False,
        forward_tone=0.5,
    )
    g_10q = FilingExtraction(
        revenue=50.0,
        operating_income=10.0,
        cash_and_equivalents=15.0,
        total_debt=20.0,
        guidance_direction="maintain",
        liquidity_concern=False,
        going_concern=False,
        forward_tone=0.1,
    )
    p_10q_wrong = FilingExtraction(
        revenue=50.0,
        operating_income=10.0,
        cash_and_equivalents=15.0,
        total_debt=20.0,
        guidance_direction="lower",
        liquidity_concern=False,
        going_concern=False,
        forward_tone=-0.2,
    )
    out = compute_field_f1_by_form([g_10k, g_10q], [g_10k, p_10q_wrong], ["10-K", "10-Q"])
    assert set(out.keys()) == {"overall", "10-K", "10-Q"}
    assert out["10-K"]["guidance_direction"].f1 == pytest.approx(1.0)
    assert out["10-Q"]["guidance_direction"].f1 == pytest.approx(0.0)
    assert out["overall"]["guidance_direction"].f1 == pytest.approx(0.5)
