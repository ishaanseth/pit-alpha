"""Point-in-time SEC EDGAR submissions and acceptanceDatetime parsing."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any
from zoneinfo import ZoneInfo

ET_TZ = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class ParsedAcceptance:
    acceptance_raw: str
    acceptance_et: datetime
    acceptance_utc: datetime
    acceptance_date: date


def parse_acceptance_datetime(raw: str) -> ParsedAcceptance:
    """Parse EDGAR acceptanceDatetime strictly as US-Eastern wall time.

    SEC EDGAR submissions JSON frequently appends a trailing 'Z' to values that are
    actually America/New_York wall-clock timestamps (EST/EDT). We strip any trailing
    'Z', attach America/New_York, and convert cleanly to UTC while preserving the
    raw string and Eastern acceptance date.
    """
    cleaned = raw.strip()
    wall_str = cleaned[:-1] if cleaned.endswith("Z") else cleaned
    # Support both ISO '2024-02-01T16:30:15.000' and index format '2024-02-01 16:30:15'
    naive = datetime.fromisoformat(wall_str.replace(" ", "T"))
    if naive.tzinfo is not None:
        et_dt = naive.astimezone(ET_TZ)
    else:
        et_dt = naive.replace(tzinfo=ET_TZ)
    utc_dt = et_dt.astimezone(UTC)
    return ParsedAcceptance(
        acceptance_raw=cleaned,
        acceptance_et=et_dt,
        acceptance_utc=utc_dt,
        acceptance_date=et_dt.date(),
    )


def verify_against_index_accepted(submissions_raw: str, index_accepted_str: str) -> bool:
    """Verify submissions acceptanceDatetime agrees with filing-index 'Accepted' timestamp."""
    sub_parsed = parse_acceptance_datetime(submissions_raw)
    idx_parsed = parse_acceptance_datetime(index_accepted_str)
    return sub_parsed.acceptance_utc == idx_parsed.acceptance_utc


def parse_submissions_filings(
    submissions_json: dict[str, Any],
    *,
    allowed_forms: tuple[str, ...] = ("10-K", "10-Q"),
) -> list[dict[str, Any]]:
    """Extract normalized filing records from an EDGAR submissions JSON payload."""
    cik = str(submissions_json.get("cik", "")).zfill(10)
    company_name = str(submissions_json.get("name", "")).strip()
    tickers = [str(t).upper() for t in submissions_json.get("tickers", []) if t]
    former_names = [
        str(item.get("name", "")).strip()
        for item in submissions_json.get("formerNames", [])
        if isinstance(item, dict) and item.get("name")
    ]
    recent = submissions_json.get("filings", {}).get("recent", {})
    accessions = recent.get("accessionNumber", [])
    forms = recent.get("form", [])
    acceptance_dts = recent.get("acceptanceDateTime") or recent.get("acceptanceDatetime") or []
    report_dates = recent.get("reportDate", [])
    primary_docs = recent.get("primaryDocument", [])

    records: list[dict[str, Any]] = []
    for idx, form in enumerate(forms):
        if form not in allowed_forms:
            continue
        if idx >= len(acceptance_dts) or not acceptance_dts[idx]:
            continue
        raw_acc = str(acceptance_dts[idx])
        parsed = parse_acceptance_datetime(raw_acc)
        records.append(
            {
                "accession_number": str(accessions[idx]),
                "cik": cik,
                "company_name": company_name,
                "former_names": former_names,
                "ticker": tickers[0] if tickers else "",
                "tickers": tickers,
                "form": str(form),
                "report_date": str(report_dates[idx]) if idx < len(report_dates) else "",
                "primary_document": str(primary_docs[idx]) if idx < len(primary_docs) else "",
                "acceptance_raw": parsed.acceptance_raw,
                "acceptance_utc": parsed.acceptance_utc.isoformat(),
                "acceptance_date": parsed.acceptance_date.isoformat(),
            }
        )
    return records
