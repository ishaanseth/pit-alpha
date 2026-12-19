"""Deterministic sub-budgeted 8,000-token truncation applied strictly BEFORE masking.

Allocation policy (unified across Audit, Pilot, Re-ID, Gold, and Hydrogen Masking-Gap):
1. Strip boilerplate Safe Harbor / Forward-Looking Statements disclaimers & TOC/page headers.
2. Reserve prompt prefix tokens (~450) so total prompt stays strictly <= total_token_budget (8,000).
3. Allocate ~2,000-2,500 tokens to Risk Factors (2,200 target); on 10-Qs with "no material changes"
   or trivial RF (< 120 tokens), set rf_included_flag=False and reallocate 100% of RF slack to MD&A.
4. Split MD&A budget 65% Results of Operations / Overview + 35% Liquidity & Capital Resources /
   Outlook so late MD&A is never silently dropped, reallocating slack between halves.
5. Slice BEFORE masking so L0, L1+L2, and L3 contain identical source paragraphs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from pit_alpha.llm.batch import estimate_tokens

DEFAULT_TOTAL_TOKEN_BUDGET = 8_000
DEFAULT_PREFIX_TOKENS = 450
DEFAULT_RF_TARGET_TOKENS = 2_200
MIN_SUBSTANTIVE_RF_TOKENS = 120

_SAFE_HARBOR_RE = re.compile(
    r"(?is)(?:forward[- ]looking\s+statements?|cautionary\s+note\s+regarding\s+forward[- ]looking|"
    r"private\s+securities\s+litigation\s+reform\s+act\s+of\s+1995)"
    r"[^\n]*(?:\n[^\n]{1,600}){0,4}"
)
_PAGE_NOISE_RE = re.compile(
    r"(?im)^\s*(?:table\s+of\s+contents|page\s+\d+\s*(?:of\s+\d+)?|\d{1,3})\s*$"
)
_NO_MATERIAL_CHANGES_RE = re.compile(
    r"(?i)no\s+material\s+changes?\s+(?:to|from|in)\s+the\s+risk\s+factors|"
    r"there\s+have\s+been\s+no\s+material\s+changes?\s+(?:to|from|in)\s+(?:our\s+)?risk\s+factors"
)
_LIQUIDITY_HEADING_RE = re.compile(
    r"(?im)^[^\n]{0,80}(?:liquidity\s+and\s+capital\s+resources|"
    r"capital\s+resources\s+and\s+liquidity|"
    r"cash\s+flows\s+and\s+liquidity|"
    r"financial\s+outlook|business\s+outlook)\b"
)


@dataclass(frozen=True)
class TruncatedFiling:
    text: str
    mda_retained: str
    rf_retained: str
    original_tokens: int
    retained_tokens: int
    truncated_flag: bool
    rf_included_flag: bool
    mda_liquidity_found_flag: bool


def strip_boilerplate(text: str) -> str:
    """Deterministically strip safe-harbor disclaimers and TOC/page-number header noise."""
    if not text:
        return ""
    cleaned = _PAGE_NOISE_RE.sub("", text)
    cleaned = _SAFE_HARBOR_RE.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _slice_head_to_tokens(text: str, max_tokens: int) -> str:
    """Slice text from start up to max_tokens, snapping cleanly to paragraph/sentence boundaries."""
    if max_tokens <= 0 or not text:
        return ""
    max_chars = max_tokens * 4
    if len(text) <= max_chars:
        return text.strip()
    cut = text[:max_chars]
    # Snap back to paragraph break if within last 25%, else newline/period/space
    para = cut.rfind("\n\n")
    if para >= int(max_chars * 0.70):
        return cut[:para].strip()
    nl = cut.rfind("\n")
    if nl >= int(max_chars * 0.80):
        return cut[:nl].strip()
    sp = cut.rfind(" ")
    if sp >= int(max_chars * 0.85):
        return cut[:sp].strip()
    return cut.strip()


def _slice_tail_to_tokens(text: str, max_tokens: int) -> str:
    """Slice text from end up to max_tokens on clean paragraph/word boundaries."""
    if max_tokens <= 0 or not text:
        return ""
    max_chars = max_tokens * 4
    if len(text) <= max_chars:
        return text.strip()
    cut = text[-max_chars:]
    para = cut.find("\n\n")
    if 0 <= para <= int(max_chars * 0.30):
        return cut[para + 2 :].strip()
    nl = cut.find("\n")
    if 0 <= nl <= int(max_chars * 0.20):
        return cut[nl + 1 :].strip()
    sp = cut.find(" ")
    if 0 <= sp <= int(max_chars * 0.15):
        return cut[sp + 1 :].strip()
    return cut.strip()


def _is_boilerplate_rf(cleaned_rf: str) -> bool:
    if not cleaned_rf:
        return True
    toks = estimate_tokens(cleaned_rf)
    if toks < MIN_SUBSTANTIVE_RF_TOKENS:
        return True
    return bool(toks < 350 and _NO_MATERIAL_CHANGES_RE.search(cleaned_rf))


def truncate_filing_sections(
    mda_text: str,
    risk_factors_text: str,
    *,
    total_token_budget: int = DEFAULT_TOTAL_TOKEN_BUDGET,
    prefix_tokens: int = DEFAULT_PREFIX_TOKENS,
    rf_target_tokens: int = DEFAULT_RF_TARGET_TOKENS,
) -> TruncatedFiling:
    """Sub-budget MD&A (Results + Liquidity/Outlook) and Risk Factors within total_token_budget."""
    raw_combined = mda_text + ("\n\n" + risk_factors_text if risk_factors_text else "")
    original_tokens = prefix_tokens + estimate_tokens(raw_combined)

    clean_mda = strip_boilerplate(mda_text)
    clean_rf = strip_boilerplate(risk_factors_text)

    content_budget = max(400, total_token_budget - prefix_tokens - 40)

    # 1. Risk Factors budget with automatic slack reallocation to MD&A
    if _is_boilerplate_rf(clean_rf):
        rf_included = False
        rf_retained = ""
        rf_used_tokens = 0
    else:
        rf_included = True
        rf_cap = min(rf_target_tokens, int(content_budget * 0.35))
        rf_retained = _slice_head_to_tokens(clean_rf, rf_cap)
        rf_used_tokens = estimate_tokens(rf_retained)

    mda_budget = max(200, content_budget - rf_used_tokens)

    # 2. Structural MD&A split: 65% Results of Operations + 35% Liquidity/Capital Resources/Outlook
    mda_tokens = estimate_tokens(clean_mda)
    liq_match = _LIQUIDITY_HEADING_RE.search(clean_mda)
    liq_found = liq_match is not None

    if mda_tokens <= mda_budget:
        mda_retained = clean_mda
    elif liq_match is not None and liq_match.start() > 200:
        results_part = clean_mda[: liq_match.start()].strip()
        liquidity_part = clean_mda[liq_match.start() :].strip()

        results_quota = int(mda_budget * 0.65)
        liquidity_quota = mda_budget - results_quota - 10  # room for separator

        res_toks = estimate_tokens(results_part)
        liq_toks = estimate_tokens(liquidity_part)

        # Reallocate slack between halves if one half is shorter than its quota
        if res_toks < results_quota:
            liquidity_quota += results_quota - res_toks
            results_quota = res_toks
        elif liq_toks < liquidity_quota:
            results_quota += liquidity_quota - liq_toks
            liquidity_quota = liq_toks

        res_slice = _slice_head_to_tokens(results_part, results_quota)
        liq_slice = _slice_head_to_tokens(liquidity_part, liquidity_quota)
        mda_retained = f"{res_slice}\n\n[...]\n\n{liq_slice}".strip()
    else:
        # No explicit Liquidity heading detected: preserve 65% head + 35% tail
        head_quota = int(mda_budget * 0.65)
        tail_quota = max(50, mda_budget - head_quota - 10)
        head_slice = _slice_head_to_tokens(clean_mda, head_quota)
        tail_slice = _slice_tail_to_tokens(clean_mda, tail_quota)
        mda_retained = f"{head_slice}\n\n[...]\n\n{tail_slice}".strip()

    if rf_included and rf_retained:
        combined_retained = f"{mda_retained}\n\n[RISK FACTORS]\n{rf_retained}"
    else:
        combined_retained = mda_retained

    # Final hard guard so total retained prompt tokens NEVER exceeds total_token_budget
    max_final_content_tokens = max(100, total_token_budget - prefix_tokens)
    if estimate_tokens(combined_retained) > max_final_content_tokens:
        combined_retained = _slice_head_to_tokens(combined_retained, max_final_content_tokens)

    retained_tokens = prefix_tokens + estimate_tokens(combined_retained)
    truncated_flag = retained_tokens < original_tokens

    return TruncatedFiling(
        text=combined_retained,
        mda_retained=mda_retained,
        rf_retained=rf_retained,
        original_tokens=original_tokens,
        retained_tokens=retained_tokens,
        truncated_flag=truncated_flag,
        rf_included_flag=rf_included,
        mda_liquidity_found_flag=liq_found,
    )
