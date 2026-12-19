"""L2 deterministic temporal relativization (dates & fiscal years -> [FY], [FY-1], [Q])."""

from __future__ import annotations

import re

_FULL_DATE_RE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan\.?|Feb\.?|Mar\.?|Apr\.?|Jun\.?|Jul\.?|Aug\.?|Sep\.?|Sept\.?|Oct\.?|Nov\.?|Dec\.?)"
    r"\s+\d{1,2},?\s+(?P<year>(?:19|20)\d{2})\b"
)
_ISO_DATE_RE = re.compile(r"\b(?P<year>(?:19|20)\d{2})-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])\b")
_QUARTER_YEAR_RE = re.compile(r"\b(?P<q>Q[1-4])\s*(?:FY\s*)?(?P<year>(?:19|20)\d{2})\b")
_FY_YEAR_RE = re.compile(r"\b(?:FY|fiscal\s+year)\s*(?P<year>(?:19|20)\d{2})\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(?P<year>(?:19|20)\d{2})\b")


def _relative_fy(year: int, reference_fy: int) -> str:
    diff = year - reference_fy
    if diff == 0:
        return "[FY]"
    if diff < 0:
        return f"[FY{diff}]"
    return f"[FY+{diff}]"


def mask_dates(text: str, *, reference_fiscal_year: int) -> tuple[str, int]:
    """Replace absolute calendar dates and years with relative fiscal tokens."""
    count = 0

    def _sub_full_date(m: re.Match[str]) -> str:
        nonlocal count
        count += 1
        yr = int(m.group("year"))
        return f"[DATE_{_relative_fy(yr, reference_fiscal_year)[1:-1]}]"

    def _sub_iso_date(m: re.Match[str]) -> str:
        nonlocal count
        count += 1
        yr = int(m.group("year"))
        return f"[DATE_{_relative_fy(yr, reference_fiscal_year)[1:-1]}]"

    def _sub_q_year(m: re.Match[str]) -> str:
        nonlocal count
        count += 1
        yr = int(m.group("year"))
        return f"[{m.group('q')}] {_relative_fy(yr, reference_fiscal_year)}"

    def _sub_fy_year(m: re.Match[str]) -> str:
        nonlocal count
        count += 1
        yr = int(m.group("year"))
        return _relative_fy(yr, reference_fiscal_year)

    def _sub_year(m: re.Match[str]) -> str:
        nonlocal count
        count += 1
        yr = int(m.group("year"))
        return _relative_fy(yr, reference_fiscal_year)

    out = _FULL_DATE_RE.sub(_sub_full_date, text)
    out = _ISO_DATE_RE.sub(_sub_iso_date, out)
    out = _QUARTER_YEAR_RE.sub(_sub_q_year, out)
    out = _FY_YEAR_RE.sub(_sub_fy_year, out)
    out = _YEAR_RE.sub(_sub_year, out)
    return out, count
