"""Deterministic TOC-safe MD&A and Risk Factors extraction from 10-K/10-Q HTML."""

from __future__ import annotations

import hashlib
import html
import re
from dataclasses import dataclass

_SCRIPT_STYLE_RE = re.compile(r"(?is)<(script|style|ix:header)[^>]*>.*?</\1>")
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")

_10K_RISK_START = re.compile(r"(?im)^\s*item\s+1a\.?\s*[-—:]?\s*risk\s+factors\b")
_10K_RISK_END = re.compile(r"(?im)^\s*item\s+1b\.?\b|^\s*item\s+2\.?\b")
_10K_MDA_START = re.compile(
    r"(?im)^\s*item\s+7\.?\s*[-—:]?\s*management['’]?s\s+discussion\s+and\s+analysis\b"
)
_10K_MDA_END = re.compile(r"(?im)^\s*item\s+7a\.?\b|^\s*item\s+8\.?\b")

_10Q_MDA_START = re.compile(
    r"(?im)^\s*(?:part\s+i[,\s]+)?item\s+2\.?\s*[-—:]?\s*management['’]?s\s+discussion\b"
)
_10Q_MDA_END = re.compile(r"(?im)^\s*item\s+3\.?\b|^\s*part\s+ii\b")
_10Q_RISK_START = re.compile(
    r"(?im)^\s*(?:part\s+ii[,\s]+)?item\s+1a\.?\s*[-—:]?\s*risk\s+factors\b"
)
_10Q_RISK_END = re.compile(
    r"(?im)^\s*item\s+2\.?\b|^\s*item\s+5\.?\b|^\s*item\s+6\.?\b|^\s*signatures\b"
)


@dataclass(frozen=True)
class ExtractedSections:
    mda_text: str
    risk_factors_text: str
    mda_sha256: str
    risk_sha256: str


def html_to_clean_text(raw_html: str) -> str:
    """Convert filing HTML to deterministic normalized plain text."""
    no_scripts = _SCRIPT_STYLE_RE.sub("\n", raw_html)
    block_breaks = re.sub(r"(?i)</?(p|div|tr|li|h[1-6]|br|section)[^>]*>", "\n", no_scripts)
    stripped = _TAG_RE.sub(" ", block_breaks)
    unescaped = html.unescape(stripped).replace("\xa0", " ")
    lines = [_WS_RE.sub(" ", line).strip() for line in unescaped.splitlines()]
    joined = "\n".join(lines)
    return _MULTI_NL_RE.sub("\n\n", joined).strip()


def _slice_best_section(
    text: str,
    start_re: re.Pattern[str],
    end_re: re.Pattern[str],
    *,
    max_chars: int = 250_000,
) -> str:
    """Skip short Table-of-Contents mentions by selecting the longest substantive body match."""
    candidates: list[str] = []
    for match in start_re.finditer(text):
        remainder = text[match.start() : match.start() + max_chars]
        end_match = end_re.search(remainder, pos=max(1, len(match.group(0))))
        segment = remainder[: end_match.start()] if end_match is not None else remainder
        cleaned = segment.strip()
        if cleaned:
            candidates.append(cleaned)
    if not candidates:
        return ""
    # Prefer the longest match (real body section dwarfs 1-line TOC entries)
    return max(candidates, key=len)


def extract_sections(raw_html: str, form: str) -> ExtractedSections:
    """Extract MD&A and Risk Factors for 10-K or 10-Q filings, skipping TOC entries."""
    text = html_to_clean_text(raw_html)
    form_upper = form.upper().strip()
    if form_upper.startswith("10-K"):
        mda = _slice_best_section(text, _10K_MDA_START, _10K_MDA_END)
        risk = _slice_best_section(text, _10K_RISK_START, _10K_RISK_END)
    elif form_upper.startswith("10-Q"):
        mda = _slice_best_section(text, _10Q_MDA_START, _10Q_MDA_END)
        risk = _slice_best_section(text, _10Q_RISK_START, _10Q_RISK_END)
    else:
        raise ValueError(f"Unsupported form for section extraction: {form}")

    return ExtractedSections(
        mda_text=mda,
        risk_factors_text=risk,
        mda_sha256=hashlib.sha256(mda.encode("utf-8")).hexdigest(),
        risk_sha256=hashlib.sha256(risk.encode("utf-8")).hexdigest(),
    )
