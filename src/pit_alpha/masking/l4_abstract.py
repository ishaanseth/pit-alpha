"""Stage A: L4 Abstractive Anonymization (entity-free, scale-invariant economic dossier)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from pit_alpha.edgar.xbrl import AsFiledXbrlMetrics
from pit_alpha.masking.dates import mask_dates
from pit_alpha.masking.entities import redact_entities

GuidanceDirection = Literal["raise", "maintain", "lower", "none"]

_CURRENCY_LITERAL_RE = re.compile(
    r"(?i)(?:\$|USD\s*)\s*[-+]?\d[\d,.]*(?:\s*(?:thousand|million|billion|trillion|k|m|bn|b))?"
)
_BARE_LARGE_NUM_RE = re.compile(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b")
_UNIT_SCALE_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:billion|million|thousand)\b", re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


class L4Dossier(BaseModel):
    """Entity-free, scale-invariant economic dossier (zero raw dollar magnitudes)."""

    model_config = ConfigDict(extra="ignore")

    sector_archetype: str = "other"
    period_type: Literal["annual", "quarterly"] = "quarterly"
    revenue_yoy_pct: float | None = None
    operating_income_yoy_pct: float | None = None
    gross_margin_pct: float | None = None
    gross_margin_change_bps: float | None = None
    operating_margin_pct: float | None = None
    operating_margin_change_bps: float | None = None
    net_margin_pct: float | None = None
    cash_to_revenue_pct: float | None = None
    debt_to_revenue_pct: float | None = None
    cash_to_debt_ratio: float | None = None
    capex_pct_of_revenue: float | None = None
    rd_pct_of_revenue: float | None = None
    guidance_direction: GuidanceDirection = "none"
    liquidity_concern: bool = False
    going_concern: bool = False
    segment_drivers: list[str] = Field(default_factory=list)
    cost_and_margin_drivers: list[str] = Field(default_factory=list)
    liquidity_and_capital_notes: list[str] = Field(default_factory=list)
    abstract_risk_catalysts: list[str] = Field(default_factory=list)


_L4_SCHEMA_TEXT = json.dumps(
    {
        "sector_archetype": (
            "one of: retail_consumer, software_tech, industrial_mfg, healthcare, "
            "financials, energy_utilities, communications_media, other"
        ),
        "period_type": "annual or quarterly",
        "revenue_yoy_pct": "number or null (% YoY revenue change)",
        "operating_income_yoy_pct": "number or null (% YoY operating income change)",
        "gross_margin_pct": "number or null (0-100)",
        "gross_margin_change_bps": "number or null",
        "operating_margin_pct": "number or null (operating_income / revenue * 100)",
        "operating_margin_change_bps": "number or null",
        "net_margin_pct": "number or null",
        "cash_to_revenue_pct": "number or null (cash / revenue * 100, Revenue=100)",
        "debt_to_revenue_pct": "number or null (total_debt / revenue * 100, Revenue=100)",
        "cash_to_debt_ratio": "number or null (cash / total_debt)",
        "capex_pct_of_revenue": "number or null",
        "rd_pct_of_revenue": "number or null",
        "guidance_direction": "raise | maintain | lower | none",
        "liquidity_concern": "boolean",
        "going_concern": "boolean",
        "segment_drivers": ["2 to 4 neutral strings (Segment A, Product Category B, Region 1)"],
        "cost_and_margin_drivers": ["2 to 4 neutral strings"],
        "liquidity_and_capital_notes": [
            "1 to 3 neutral strings (ratios/bps/pcts only, ZERO dollars)"
        ],
        "abstract_risk_catalysts": ["2 to 4 neutral strings"],
    },
    sort_keys=True,
    separators=(",", ":"),
)


def build_l4_anonymizer_prompt(
    *,
    filing_text: str,
    form: str,
    pass_idx: int = 0,
) -> str:
    """Build L4 abstractive anonymization prompt at strictness pass_idx in {0, 1, 2}."""
    base_rules = (
        "You are an abstractive financial anonymizer. Convert the SEC filing excerpt below into a "
        "compact, entity-free, scale-invariant economic dossier JSON matching the exact schema.\n"
        "STRICT ANONYMIZATION RULES:\n"
        "1. STRIP ALL company names, tickers, brands, named products, named business segments, "
        "subsidiaries, executives, cities, states, countries, currencies, and named regulators. "
        "Replace them with neutral labels: 'Segment A', 'Segment B', 'Product Category 1', "
        "'Region 1', 'domestic market', 'international market'.\n"
        "2. ELIMINATE ALL RAW DOLLAR MAGNITUDES (prose and bare '(in millions)' table numbers). "
        "NEVER output any dollar amount, store count, employee count, or absolute unit count. "
        "Express ALL financial performance strictly in scale-invariant terms: YoY/QoQ %, margins, "
        "bps changes, common-size shares (Revenue = 100.0), and ratios.\n"
        "3. Compute operating_margin_pct, cash_to_revenue_pct, debt_to_revenue_pct, and "
        "cash_to_debt_ratio accurately from the financial figures in the excerpt.\n"
    )
    if pass_idx >= 1:
        base_rules += (
            "4. TIGHTENED ANTI-FINGERPRINTING (PASS 1): Do NOT mention distinctive business-model "
            "giveaways such as membership/club fees, beer/wine/spirits, streaming subscribers, "
            "smartphones/wearables, cloud hyperscaler names, aircraft/defense platforms, or "
            "fiscal-calendar month quirks. Describe drivers purely in generic economic terms "
            "(e.g., 'recurring fee revenue', 'core product volume', 'enterprise services'). "
            "Round all percentages to the nearest 0.5% and bps to the nearest 10 bps.\n"
        )
    if pass_idx >= 2:
        base_rules += (
            "5. MAXIMUM ABSTRACTION (PASS 2): Limit each narrative bullet to <= 12 words of pure "
            "macro/accounting language (volume, price/mix, input costs, FX, leverage, demand). "
            "Round all percentages to the nearest whole integer (1%) and bps to nearest 25 bps. "
            "Include at most 2 bullets per list and zero industry-specific nouns.\n"
        )
    return (
        f"{base_rules}\nJSON_SCHEMA:\n{_L4_SCHEMA_TEXT}\n\nFORM: {form}\nEXCERPT:\n{filing_text}\n"
    )


def _strip_dollars_and_entities(
    text: str,
    *,
    company_name: str,
    former_names: list[str],
    tickers: list[str],
    cik: str,
    reference_fiscal_year: int,
) -> str:
    out, _ = redact_entities(
        text,
        company_name=company_name,
        former_names=former_names,
        tickers=tickers,
        cik=cik,
    )
    out, _ = mask_dates(out, reference_fiscal_year=reference_fiscal_year)
    out = _CURRENCY_LITERAL_RE.sub("[AMOUNT]", out)
    out = _UNIT_SCALE_RE.sub("[SCALE]", out)
    out = _BARE_LARGE_NUM_RE.sub("[NUM]", out)
    return out.strip()


def _round_optional(val: float | None, step: float) -> float | None:
    if val is None:
        return None
    return round(round(val / step) * step, 4)


def parse_and_sanitize_l4_dossier(
    raw_text: str,
    *,
    company_name: str,
    former_names: list[str] | None = None,
    tickers: list[str] | None = None,
    cik: str = "",
    reference_fiscal_year: int = 2024,
    pass_idx: int = 0,
) -> L4Dossier:
    """Parse L4 JSON and deterministically scrub any residual entities, dates, or dollar figures."""
    text = raw_text.strip()
    m = _FENCE_RE.search(text)
    if m is not None:
        text = m.group(1)
    dossier = L4Dossier.model_validate(json.loads(text))

    fn = list(former_names or [])
    tks = list(tickers or [])

    def _clean_list(items: list[str], max_items: int) -> list[str]:
        cleaned: list[str] = []
        for s in items[:max_items]:
            c = _strip_dollars_and_entities(
                str(s),
                company_name=company_name,
                former_names=fn,
                tickers=tks,
                cik=cik,
                reference_fiscal_year=reference_fiscal_year,
            )
            if c:
                cleaned.append(c)
        return cleaned

    pct_step = 1.0 if pass_idx >= 2 else (0.5 if pass_idx == 1 else 0.1)
    bps_step = 25.0 if pass_idx >= 2 else (10.0 if pass_idx == 1 else 1.0)
    max_bullets = 2 if pass_idx >= 2 else 4

    return L4Dossier(
        sector_archetype=dossier.sector_archetype,
        period_type=dossier.period_type,
        revenue_yoy_pct=_round_optional(dossier.revenue_yoy_pct, pct_step),
        operating_income_yoy_pct=_round_optional(dossier.operating_income_yoy_pct, pct_step),
        gross_margin_pct=_round_optional(dossier.gross_margin_pct, pct_step),
        gross_margin_change_bps=_round_optional(dossier.gross_margin_change_bps, bps_step),
        operating_margin_pct=_round_optional(dossier.operating_margin_pct, pct_step),
        operating_margin_change_bps=_round_optional(dossier.operating_margin_change_bps, bps_step),
        net_margin_pct=_round_optional(dossier.net_margin_pct, pct_step),
        cash_to_revenue_pct=_round_optional(dossier.cash_to_revenue_pct, pct_step),
        debt_to_revenue_pct=_round_optional(dossier.debt_to_revenue_pct, pct_step),
        cash_to_debt_ratio=_round_optional(
            dossier.cash_to_debt_ratio, 0.05 if pass_idx >= 1 else 0.01
        ),
        capex_pct_of_revenue=_round_optional(dossier.capex_pct_of_revenue, pct_step),
        rd_pct_of_revenue=_round_optional(dossier.rd_pct_of_revenue, pct_step),
        guidance_direction=dossier.guidance_direction,
        liquidity_concern=dossier.liquidity_concern,
        going_concern=dossier.going_concern,
        segment_drivers=_clean_list(dossier.segment_drivers, max_bullets),
        cost_and_margin_drivers=_clean_list(dossier.cost_and_margin_drivers, max_bullets),
        liquidity_and_capital_notes=_clean_list(
            dossier.liquidity_and_capital_notes, min(3, max_bullets)
        ),
        abstract_risk_catalysts=_clean_list(dossier.abstract_risk_catalysts, max_bullets),
    )


def render_l4_dossier_text(dossier: L4Dossier) -> str:
    """Render an L4Dossier into compact (~300-1,200 token) entity-free text for downstream LLMs."""
    lines = [
        (
            f"ENTITY-FREE ECONOMIC DOSSIER (Archetype: {dossier.sector_archetype}; "
            f"Period: {dossier.period_type})"
        ),
        "SCALE-INVARIANT FINANCIAL METRICS (Revenue = 100.0 common-size; ZERO dollar amounts):",
        f"- Revenue YoY %: {dossier.revenue_yoy_pct}",
        f"- Operating Income YoY %: {dossier.operating_income_yoy_pct}",
        (
            f"- Gross Margin %: {dossier.gross_margin_pct} "
            f"(YoY bps: {dossier.gross_margin_change_bps})"
        ),
        (
            f"- Operating Margin %: {dossier.operating_margin_pct} "
            f"(YoY bps: {dossier.operating_margin_change_bps})"
        ),
        f"- Net Margin %: {dossier.net_margin_pct}",
        f"- Cash / Revenue %: {dossier.cash_to_revenue_pct}",
        f"- Debt / Revenue %: {dossier.debt_to_revenue_pct}",
        f"- Cash / Debt Ratio: {dossier.cash_to_debt_ratio}",
        (
            f"- Capex % of Revenue: {dossier.capex_pct_of_revenue} | "
            f"R&D % of Revenue: {dossier.rd_pct_of_revenue}"
        ),
        (
            f"- Guidance Direction: {dossier.guidance_direction} | "
            f"Liquidity Concern: {dossier.liquidity_concern} | "
            f"Going Concern: {dossier.going_concern}"
        ),
        "",
        "ABSTRACT SEGMENT DRIVERS:",
        *[f"- {s}" for s in dossier.segment_drivers],
        "",
        "COST & MARGIN DRIVERS:",
        *[f"- {s}" for s in dossier.cost_and_margin_drivers],
        "",
        "LIQUIDITY & CAPITAL NOTES:",
        *[f"- {s}" for s in dossier.liquidity_and_capital_notes],
        "",
        "ABSTRACT RISK CATALYSTS:",
        *[f"- {s}" for s in dossier.abstract_risk_catalysts],
    ]
    return "\n".join(lines).strip()


@dataclass(frozen=True)
class RatioFidelityCheck:
    field: str
    xbrl_ratio: float | None
    l4_ratio: float | None
    matched: bool | None


def score_l4_ratio_fidelity(
    dossier: L4Dossier,
    xbrl: AsFiledXbrlMetrics,
    *,
    abs_pct_tol: float = 3.0,
    ratio_rel_tol: float = 0.15,
) -> list[RatioFidelityCheck]:
    """Compare L4 scale-invariant ratios against deterministic as-filed XBRL ratios."""
    checks: list[RatioFidelityCheck] = []
    rev = xbrl.revenue

    # 1. Operating Margin % = operating_income / revenue * 100
    exp_om = (
        (xbrl.operating_income / rev * 100.0)
        if (rev and rev > 0 and xbrl.operating_income is not None)
        else None
    )
    obs_om = dossier.operating_margin_pct
    if exp_om is None and obs_om is None:
        checks.append(RatioFidelityCheck("operating_margin_pct", None, None, None))
    elif exp_om is None or obs_om is None:
        checks.append(RatioFidelityCheck("operating_margin_pct", exp_om, obs_om, False))
    else:
        checks.append(
            RatioFidelityCheck(
                "operating_margin_pct", exp_om, obs_om, abs(obs_om - exp_om) <= abs_pct_tol
            )
        )

    # 2. Cash / Revenue % (common-size)
    exp_cr = (
        (xbrl.cash_and_equivalents / rev * 100.0)
        if (rev and rev > 0 and xbrl.cash_and_equivalents is not None)
        else None
    )
    obs_cr = dossier.cash_to_revenue_pct
    if exp_cr is None and obs_cr is None:
        checks.append(RatioFidelityCheck("cash_to_revenue_pct", None, None, None))
    elif exp_cr is None or obs_cr is None:
        checks.append(RatioFidelityCheck("cash_to_revenue_pct", exp_cr, obs_cr, False))
    else:
        ok = abs(obs_cr - exp_cr) <= max(abs_pct_tol, abs(exp_cr) * ratio_rel_tol)
        checks.append(RatioFidelityCheck("cash_to_revenue_pct", exp_cr, obs_cr, ok))

    # 3. Debt / Revenue % (common-size)
    exp_dr = (
        (xbrl.total_debt / rev * 100.0)
        if (rev and rev > 0 and xbrl.total_debt is not None)
        else None
    )
    obs_dr = dossier.debt_to_revenue_pct
    if exp_dr is None and obs_dr is None:
        checks.append(RatioFidelityCheck("debt_to_revenue_pct", None, None, None))
    elif exp_dr is None or obs_dr is None:
        checks.append(RatioFidelityCheck("debt_to_revenue_pct", exp_dr, obs_dr, False))
    else:
        ok = abs(obs_dr - exp_dr) <= max(abs_pct_tol, abs(exp_dr) * ratio_rel_tol)
        checks.append(RatioFidelityCheck("debt_to_revenue_pct", exp_dr, obs_dr, ok))

    # 4. Cash / Debt ratio
    exp_cd = (
        xbrl.cash_and_equivalents / xbrl.total_debt
        if (xbrl.total_debt and xbrl.total_debt > 0 and xbrl.cash_and_equivalents is not None)
        else None
    )
    obs_cd = dossier.cash_to_debt_ratio
    if exp_cd is None and obs_cd is None:
        checks.append(RatioFidelityCheck("cash_to_debt_ratio", None, None, None))
    elif exp_cd is None or obs_cd is None:
        checks.append(RatioFidelityCheck("cash_to_debt_ratio", exp_cd, obs_cd, False))
    else:
        ok = abs(obs_cd - exp_cd) <= max(0.10, abs(exp_cd) * ratio_rel_tol)
        checks.append(RatioFidelityCheck("cash_to_debt_ratio", exp_cd, obs_cd, ok))

    return checks


def compute_ratio_f1(all_checks: list[RatioFidelityCheck]) -> float:
    tp = fp = fn = 0
    for c in all_checks:
        if c.matched is None:
            continue
        if c.matched:
            tp += 1
        elif c.xbrl_ratio is not None and c.l4_ratio is None:
            fn += 1
        elif c.xbrl_ratio is None and c.l4_ratio is not None:
            fp += 1
        else:
            fp += 1
            fn += 1
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return (2.0 * p * r) / (p + r) if (p + r) > 0 else 0.0


def l4_extraction_prompt(*, schema: dict[str, Any], dossier_text: str, form: str) -> str:
    """Build downstream scoring prompt for an L4 entity-free dossier (scale-invariant)."""
    schema_block = json.dumps(schema, sort_keys=True, separators=(",", ":"))
    return (
        "You are a point-in-time quantitative analyst evaluating an anonymized, scale-invariant "
        "economic dossier (all raw dollar amounts have been intentionally removed).\n"
        f"JSON_SCHEMA:\n{schema_block}\n\n"
        "RULES:\n"
        "- Because raw dollar figures are removed from this L4 dossier, set revenue, "
        "operating_income, cash_and_equivalents, and total_debt to null.\n"
        "- Extract guidance_direction, liquidity_concern, going_concern, and forward_tone "
        "(in [-1.0, 1.0]) strictly from the scale-invariant ratios, margins, growth rates, and "
        "abstract drivers provided.\n\n"
        f"FORM: {form}\nCONDITION: L4\nDOSSIER:\n{dossier_text}\n"
    )
