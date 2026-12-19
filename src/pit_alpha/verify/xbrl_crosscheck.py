"""Deterministic as-filed XBRL cross-check with automatic L3 currency un-scaling."""

from __future__ import annotations

from dataclasses import dataclass

from pit_alpha.edgar.xbrl import AsFiledXbrlMetrics
from pit_alpha.extract.schema import FilingExtraction
from pit_alpha.masking.magnitudes import unscale_currency

NUMERIC_FIELDS: tuple[str, ...] = (
    "revenue",
    "operating_income",
    "cash_and_equivalents",
    "total_debt",
)


@dataclass(frozen=True)
class FieldCheckResult:
    field: str
    expected: float | None
    extracted_unscaled: float | None
    matched: bool | None  # None when expected is None and extracted is None
    rel_error: float | None


def relative_match(expected: float, observed: float, rel_tol: float = 0.01) -> tuple[bool, float]:
    denom = max(abs(expected), 1.0)
    rel_err = abs(observed - expected) / denom
    return rel_err <= rel_tol, rel_err


def crosscheck_extraction_against_xbrl(
    extraction: FilingExtraction,
    xbrl: AsFiledXbrlMetrics,
    *,
    scale_factor: float = 1.0,
    rel_tol: float = 0.01,
) -> list[FieldCheckResult]:
    """Compare extracted numeric fields (unscaled by scale_factor) against as-filed XBRL."""
    results: list[FieldCheckResult] = []
    for field in NUMERIC_FIELDS:
        exp_val: float | None = getattr(xbrl, field)
        raw_obs: float | None = getattr(extraction, field)
        obs_val = unscale_currency(raw_obs, scale_factor)
        if exp_val is None and obs_val is None:
            results.append(FieldCheckResult(field, None, None, None, None))
        elif exp_val is None or obs_val is None:
            results.append(FieldCheckResult(field, exp_val, obs_val, False, None))
        else:
            ok, err = relative_match(exp_val, obs_val, rel_tol=rel_tol)
            results.append(FieldCheckResult(field, exp_val, obs_val, ok, err))
    return results
