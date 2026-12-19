"""Core filing metadata model."""

from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, Field


class FilingRecord(BaseModel):
    accession_number: str
    cik: str
    company_name: str
    former_names: list[str] = Field(default_factory=list)
    ticker: str
    form: str
    report_date: str
    acceptance_raw: str
    acceptance_utc: datetime
    acceptance_date: date
    window: str = "OUT_OF_RANGE"
    sector: str = "Unknown"
    size_tercile: str = "Mid"
