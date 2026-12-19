"""As-filed XBRL fact extraction enforcing accn == filing.accession_number."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

REVENUE_TAGS: tuple[str, ...] = (
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
)
OPERATING_INCOME_TAGS: tuple[str, ...] = ("OperatingIncomeLoss",)
CASH_TAGS: tuple[str, ...] = (
    "CashAndCashEquivalentsAtCarryingValue",
    "CashCashEquivalentsAndShortTermInvestments",
)
LONG_TERM_DEBT_TAGS: tuple[str, ...] = (
    "LongTermDebt",
    "LongTermDebtNoncurrent",
)
CURRENT_DEBT_TAGS: tuple[str, ...] = (
    "DebtCurrent",
    "ShortTermBorrowings",
    "LongTermDebtCurrent",
)


@dataclass(frozen=True)
class AsFiledXbrlMetrics:
    accession_number: str
    revenue: float | None
    operating_income: float | None
    cash_and_equivalents: float | None
    total_debt: float | None


def extract_as_filed_facts(
    companyfacts: dict[str, Any],
    accession_number: str,
    *,
    unit: str = "USD",
) -> dict[str, list[dict[str, Any]]]:
    """Return us-gaap facts filtered strictly to accn == accession_number (no restatement bias)."""
    us_gaap = companyfacts.get("facts", {}).get("us-gaap", {})
    result: dict[str, list[dict[str, Any]]] = {}
    for tag, tag_body in us_gaap.items():
        if not isinstance(tag_body, dict):
            continue
        entries = tag_body.get("units", {}).get(unit, [])
        matching = [
            entry
            for entry in entries
            if isinstance(entry, dict) and str(entry.get("accn", "")) == accession_number
        ]
        if matching:
            # Prefer latest period end within the exact accession
            matching.sort(
                key=lambda e: (str(e.get("end", "")), str(e.get("start", ""))), reverse=True
            )
            result[str(tag)] = matching
    return result


def _first_tag_value(facts: dict[str, list[dict[str, Any]]], tags: tuple[str, ...]) -> float | None:
    for tag in tags:
        entries = facts.get(tag)
        if entries:
            val = entries[0].get("val")
            if isinstance(val, (int, float)):
                return float(val)
    return None


def extract_canonical_metrics(
    companyfacts: dict[str, Any],
    accession_number: str,
) -> AsFiledXbrlMetrics:
    """Extract canonical numeric metrics strictly from as-filed facts for accession_number."""
    facts = extract_as_filed_facts(companyfacts, accession_number)
    revenue = _first_tag_value(facts, REVENUE_TAGS)
    op_inc = _first_tag_value(facts, OPERATING_INCOME_TAGS)
    cash = _first_tag_value(facts, CASH_TAGS)
    lt_debt = _first_tag_value(facts, LONG_TERM_DEBT_TAGS)
    cur_debt = _first_tag_value(facts, CURRENT_DEBT_TAGS)

    total_debt: float | None
    if lt_debt is not None or cur_debt is not None:
        total_debt = (lt_debt or 0.0) + (cur_debt or 0.0)
    else:
        total_debt = None

    return AsFiledXbrlMetrics(
        accession_number=accession_number,
        revenue=revenue,
        operating_income=op_inc,
        cash_and_equivalents=cash,
        total_debt=total_debt,
    )
