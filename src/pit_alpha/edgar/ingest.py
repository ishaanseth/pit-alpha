"""Real-data $0 SEC EDGAR PIT ingestion, 8k truncation, 600-issuer survivorship & dry-run cost."""

from __future__ import annotations

import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from pit_alpha.config import (
    BudgetConfig,
    ModelsConfig,
    PricingConfig,
    UniverseConfig,
    load_extraction_schema,
)
from pit_alpha.edgar.client import EdgarClient
from pit_alpha.edgar.sections import extract_sections
from pit_alpha.edgar.submissions import parse_submissions_filings
from pit_alpha.edgar.truncate import DEFAULT_TOTAL_TOKEN_BUDGET, truncate_filing_sections
from pit_alpha.edgar.xbrl import extract_canonical_metrics
from pit_alpha.llm.batch import estimate_tokens
from pit_alpha.llm.guard import BudgetGuard
from pit_alpha.llm.ledger import SQLiteLedger
from pit_alpha.llm.pricing import compute_cost_usd
from pit_alpha.llm.prompts import build_extraction_prompt
from pit_alpha.prices.fetch import fetch_daily_bars
from pit_alpha.prices.returns import (
    compute_excess_returns,
    compute_open_to_open_return,
    first_entry_trade_date,
)
from pit_alpha.prices.survivorship import analyze_survivorship
from pit_alpha.store.local import write_parquet_records
from pit_alpha.universe.frozen import classify_window

FRAMES_URLS: tuple[str, ...] = (
    "https://data.sec.gov/api/xbrl/frames/us-gaap/"
    "RevenueFromContractWithCustomerExcludingAssessedTax/USD/CY2022.json",
    "https://data.sec.gov/api/xbrl/frames/us-gaap/Revenues/USD/CY2022.json",
)
TICKERS_EXCHANGE_URL = "https://www.sec.gov/files/company_tickers_exchange.json"


@dataclass(frozen=True)
class FrozenCandidate:
    cik: str
    ticker: str
    exchange: str
    entity_name: str
    cy2022_revenue: float
    size_tercile: str
    in_current_exchange_list: bool


def map_sic_to_sector(sic: str) -> str:
    """Map 4-digit SIC code to a coarse operating sector bucket."""
    if not sic or not sic.isdigit():
        return "Other"
    code = int(sic)
    if 1000 <= code <= 1499:
        return "Energy_Materials"
    if 1500 <= code <= 1799:
        return "Construction"
    if 2000 <= code <= 3999:
        if 2830 <= code <= 2836 or 3840 <= code <= 3851:
            return "Healthcare"
        if 3570 <= code <= 3579 or 3660 <= code <= 3679:
            return "Technology"
        return "Industrials_Mfg"
    if 4000 <= code <= 4999:
        return "Utilities_Transport"
    if 5000 <= code <= 5999:
        return "Consumer_Retail"
    if 6000 <= code <= 6999:
        return "Financials"
    if 7000 <= code <= 8999:
        if 7370 <= code <= 7379:
            return "Technology"
        if 8000 <= code <= 8099:
            return "Healthcare"
        return "Services"
    return "Other"


def fetch_frozen_universe_cy2022(
    client: EdgarClient,
    universe_cfg: UniverseConfig,
    *,
    out_parquet: Path,
) -> list[FrozenCandidate]:
    """Freeze top 600 US CY2022 revenue issuers WITHOUT dropping delisted/acquired firms."""
    ticker_payload = json.loads(client.get_text(TICKERS_EXCHANGE_URL))
    fields = ticker_payload.get("fields", [])
    cik_idx = fields.index("cik")
    tick_idx = fields.index("ticker")
    exch_idx = fields.index("exchange")

    cik_to_listing: dict[str, tuple[str, str]] = {}
    for row in ticker_payload.get("data", []):
        cik_str = str(row[cik_idx]).zfill(10)
        tick = str(row[tick_idx] or "").upper().strip()
        exch = str(row[exch_idx] or "").strip()
        if tick and cik_str not in cik_to_listing:
            cik_to_listing[cik_str] = (tick, exch)

    by_cik: dict[str, dict[str, Any]] = {}
    for url in FRAMES_URLS:
        frame = json.loads(client.get_text(url))
        for item in frame.get("data", []):
            val = item.get("val")
            if not isinstance(val, (int, float)) or float(val) <= 0:
                continue
            loc = str(item.get("loc", ""))
            # Keep all US-domiciled CY2022 filers regardless of whether still listed today
            if not loc.startswith("US-"):
                continue
            cik_str = str(item.get("cik", "")).zfill(10)
            listing = cik_to_listing.get(cik_str)
            tick, exch = listing if listing is not None else ("", "")
            prev = by_cik.get(cik_str)
            if prev is None or float(val) > float(prev["cy2022_revenue"]):
                by_cik[cik_str] = {
                    "cik": cik_str,
                    "ticker": tick,
                    "exchange": exch,
                    "in_current_exchange_list": listing is not None,
                    "entity_name": str(item.get("entityName", "")).strip(),
                    "cy2022_revenue": float(val),
                }

    ranked = sorted(
        by_cik.values(),
        key=lambda r: (-float(r["cy2022_revenue"]), str(r["cik"])),
    )[: universe_cfg.target_firms]

    n = len(ranked)
    candidates: list[FrozenCandidate] = []
    records: list[dict[str, Any]] = []
    for idx, item in enumerate(ranked):
        if idx < n / 3:
            tercile = "Large"
        elif idx < (2 * n) / 3:
            tercile = "Mid"
        else:
            tercile = "Small"
        cand = FrozenCandidate(
            cik=str(item["cik"]),
            ticker=str(item["ticker"]),
            exchange=str(item["exchange"]),
            entity_name=str(item["entity_name"]),
            cy2022_revenue=float(item["cy2022_revenue"]),
            size_tercile=tercile,
            in_current_exchange_list=bool(item["in_current_exchange_list"]),
        )
        candidates.append(cand)
        records.append(
            {
                "cik": cand.cik,
                "ticker": cand.ticker,
                "exchange": cand.exchange,
                "in_current_exchange_list": cand.in_current_exchange_list,
                "entity_name": cand.entity_name,
                "cy2022_revenue": cand.cy2022_revenue,
                "size_tercile": cand.size_tercile,
            }
        )

    write_parquet_records(records, out_parquet)
    return candidates


def _interleave_by_tercile(candidates: list[FrozenCandidate]) -> list[FrozenCandidate]:
    buckets: dict[str, list[FrozenCandidate]] = {"Large": [], "Mid": [], "Small": []}
    for c in candidates:
        buckets[c.size_tercile].append(c)
    ordered: list[FrozenCandidate] = []
    max_len = max((len(v) for v in buckets.values()), default=0)
    for i in range(max_len):
        for tercile in ("Large", "Mid", "Small"):
            if i < len(buckets[tercile]):
                ordered.append(buckets[tercile][i])
    return ordered


def run_survivorship_coverage_600(
    *,
    client: EdgarClient,
    universe_cfg: UniverseConfig,
    data_dir: Path,
) -> dict[str, Any]:
    """Run $0 price-coverage dry-run across 600 frozen 2022-12-31 issuers (PRE/POST x tercile)."""
    universe_path = data_dir / "universe_frozen_2022.parquet"
    candidates = fetch_frozen_universe_cy2022(client, universe_cfg, out_parquet=universe_path)

    # Resolve historical tickers via SEC submissions JSON for issuers missing from current list
    resolved_tickers: dict[str, list[str]] = {}
    delisted_from_current_list = 0
    recovered_hist_tickers = 0

    for cand in candidates:
        if cand.ticker:
            resolved_tickers[cand.cik] = [cand.ticker]
            continue
        delisted_from_current_list += 1
        hist: list[str] = []
        try:
            sub_json = json.loads(
                client.get_text(f"https://data.sec.gov/submissions/CIK{cand.cik}.json")
            )
            hist = [str(t).upper().strip() for t in sub_json.get("tickers", []) if t]
        except Exception:
            hist = []
        if hist:
            recovered_hist_tickers += 1
        resolved_tickers[cand.cik] = hist

    # Fetch Yahoo v8 chart JSON (events=div,split) politely with local cache
    prices_dir = data_dir / "prices"
    unique_syms = sorted({t for syms in resolved_tickers.values() for t in syms if t})
    bars_by_sym: dict[str, list[date]] = {}

    def _fetch_one(sym: str) -> tuple[str, list[date]]:
        with httpx.Client(
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=15.0,
            follow_redirects=True,
        ) as http:
            res = fetch_daily_bars(
                sym,
                cache_dir=prices_dir,
                client=http,
                throttle_sec=0.05,
                skip_stooq=True,
            )
            return sym, [b.trade_date for b in res.bars]

    with ThreadPoolExecutor(max_workers=4) as pool:
        for sym, dates_list in pool.map(_fetch_one, unique_syms):
            bars_by_sym[sym] = dates_list

    # Evaluate PRE (2023-01-01..2024-12-31) and POST (2026-04-01..2026-09-30) coverage by tercile
    pre_start, pre_end = universe_cfg.windows.pre_start, universe_cfg.windows.pre_end
    post_start, post_end = universe_cfg.windows.post_start, universe_cfg.windows.post_end

    by_tercile: dict[str, dict[str, int]] = {
        t: {
            "total": 0,
            "not_in_current_exchange_list": 0,
            "no_ticker_in_sec": 0,
            "pre_available": 0,
            "pre_missing": 0,
            "post_available": 0,
            "post_missing": 0,
        }
        for t in ("Large", "Mid", "Small")
    }

    for cand in candidates:
        bucket = by_tercile[cand.size_tercile]
        bucket["total"] += 1
        if not cand.in_current_exchange_list:
            bucket["not_in_current_exchange_list"] += 1
        syms = resolved_tickers[cand.cik]
        if not syms:
            bucket["no_ticker_in_sec"] += 1
            bucket["pre_missing"] += 1
            bucket["post_missing"] += 1
            continue

        all_dates: list[date] = []
        for s in syms:
            all_dates.extend(bars_by_sym.get(s, []))

        has_pre = any(pre_start <= d <= pre_end for d in all_dates)
        has_post = any(post_start <= d <= post_end for d in all_dates)
        if has_pre:
            bucket["pre_available"] += 1
        else:
            bucket["pre_missing"] += 1
        if has_post:
            bucket["post_available"] += 1
        else:
            bucket["post_missing"] += 1

    totals = {
        k: sum(by_tercile[t][k] for t in ("Large", "Mid", "Small"))
        for k in (
            "total",
            "not_in_current_exchange_list",
            "no_ticker_in_sec",
            "pre_available",
            "pre_missing",
            "post_available",
            "post_missing",
        )
    }
    report = {
        "freeze_date": universe_cfg.freeze_date.isoformat(),
        "universe_size": len(candidates),
        "delisted_or_absent_from_current_exchange_list": delisted_from_current_list,
        "historical_tickers_recovered_from_submissions": recovered_hist_tickers,
        "overall": {
            **totals,
            "pre_missing_share": round(totals["pre_missing"] / max(1, totals["total"]), 4),
            "post_missing_share": round(totals["post_missing"] / max(1, totals["total"]), 4),
        },
        "by_tercile": {
            t: {
                **vals,
                "pre_missing_share": round(vals["pre_missing"] / max(1, vals["total"]), 4),
                "post_missing_share": round(vals["post_missing"] / max(1, vals["total"]), 4),
            }
            for t, vals in by_tercile.items()
        },
    }
    (data_dir / "survivorship_600_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return report


def ingest_real_prep_and_gold_manifest(
    *,
    client: EdgarClient,
    universe_cfg: UniverseConfig,
    pricing_cfg: PricingConfig,
    models_cfg: ModelsConfig,
    budget_cfg: BudgetConfig,
    data_dir: Path,
    gold_manifest_path: Path,
    target_gold_filings: int = 60,
    max_issuers_to_scan: int = 120,
) -> dict[str, Any]:
    """Run $0 real EDGAR ingestion with unified structured 8,000-token truncation & dry-run cost."""
    data_dir.mkdir(parents=True, exist_ok=True)
    universe_path = data_dir / "universe_frozen_2022.parquet"
    candidates = fetch_frozen_universe_cy2022(client, universe_cfg, out_parquet=universe_path)
    interleaved = _interleave_by_tercile(candidates)
    schema = load_extraction_schema()
    prefix_tokens = estimate_tokens(
        build_extraction_prompt(schema=schema, filing_text="", form="10-K", condition="L0")
    )
    token_budget = universe_cfg.samples.unified_prompt_token_cap

    target_per_window = target_gold_filings // 2
    target_per_bucket = target_gold_filings // 6
    selected_counts: Counter[tuple[str, str]] = Counter()
    gold_rows: list[dict[str, Any]] = []
    gold_xbrl_prefill: dict[str, dict[str, Any]] = {}
    filing_records: list[dict[str, Any]] = []
    section_records: list[dict[str, Any]] = []
    xbrl_records: list[dict[str, Any]] = []

    scanned_issuers = 0
    for cand in interleaved:
        if len(gold_rows) >= target_gold_filings or scanned_issuers >= max_issuers_to_scan:
            break
        if not cand.ticker:
            continue
        if (
            selected_counts[("PRE", cand.size_tercile)] >= target_per_bucket
            and selected_counts[("POST", cand.size_tercile)] >= target_per_bucket
        ):
            continue
        scanned_issuers += 1

        try:
            sub_json = json.loads(
                client.get_text(f"https://data.sec.gov/submissions/CIK{cand.cik}.json")
            )
        except Exception:
            continue

        sic = str(sub_json.get("sic", "")).strip()
        if any(sic.startswith(pref) for pref in universe_cfg.excluded_sic_prefixes):
            continue
        sector = map_sic_to_sector(sic)

        parsed_filings = parse_submissions_filings(sub_json, allowed_forms=("10-K", "10-Q"))
        pre_filings: list[dict[str, Any]] = []
        post_filings: list[dict[str, Any]] = []
        for pf in parsed_filings:
            acc_d = date.fromisoformat(pf["acceptance_date"])
            win = classify_window(acc_d, universe_cfg)
            if win == "PRE":
                pre_filings.append(pf)
            elif win == "POST":
                post_filings.append(pf)

        if not pre_filings and not post_filings:
            continue

        try:
            cf_json = json.loads(
                client.get_text(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cand.cik}.json")
            )
        except Exception:
            continue

        chosen_for_issuer: list[tuple[str, dict[str, Any]]] = []
        if pre_filings and selected_counts[("PRE", cand.size_tercile)] < target_per_bucket:
            pre_10k = [f for f in pre_filings if f["form"] == "10-K"]
            chosen_for_issuer.append(("PRE", pre_10k[0] if pre_10k else pre_filings[0]))
        if post_filings and selected_counts[("POST", cand.size_tercile)] < target_per_bucket:
            post_10k = [f for f in post_filings if f["form"] == "10-K"]
            chosen_for_issuer.append(("POST", post_10k[0] if post_10k else post_filings[0]))

        for win, pf in chosen_for_issuer:
            if len(gold_rows) >= target_gold_filings:
                break
            accn = str(pf["accession_number"])
            primary_doc = str(pf["primary_document"])
            if not primary_doc or not primary_doc.lower().endswith((".htm", ".html")):
                continue

            xbrl = extract_canonical_metrics(cf_json, accn)
            if xbrl.revenue is None and xbrl.operating_income is None:
                continue

            accn_nodash = accn.replace("-", "")
            doc_url = f"https://www.sec.gov/Archives/edgar/data/{int(cand.cik)}/{accn_nodash}/{primary_doc}"
            try:
                raw_html = client.get_text(doc_url)
            except Exception:
                continue

            sections = extract_sections(raw_html, str(pf["form"]))
            if len(sections.mda_text) < 400:
                continue

            # Deterministic structured 8,000-token truncation BEFORE masking
            sliced = truncate_filing_sections(
                sections.mda_text,
                sections.risk_factors_text,
                total_token_budget=token_budget,
                prefix_tokens=prefix_tokens,
            )

            selected_counts[(win, cand.size_tercile)] += 1
            label_rel = f"gold/labels/{accn}.json"

            gold_rows.append(
                {
                    "accession_number": accn,
                    "cik": cand.cik,
                    "ticker": cand.ticker,
                    "form": str(pf["form"]),
                    "acceptance_date": str(pf["acceptance_date"]),
                    "window": win,
                    "sector": sector,
                    "size_tercile": cand.size_tercile,
                    "label_path": label_rel,
                }
            )
            gold_xbrl_prefill[accn] = {
                "accession_number": accn,
                "cik": cand.cik,
                "ticker": cand.ticker,
                "form": str(pf["form"]),
                "acceptance_utc": str(pf["acceptance_utc"]),
                "revenue": xbrl.revenue,
                "operating_income": xbrl.operating_income,
                "cash_and_equivalents": xbrl.cash_and_equivalents,
                "total_debt": xbrl.total_debt,
            }
            filing_records.append(
                {
                    "accession_number": accn,
                    "cik": cand.cik,
                    "ticker": cand.ticker,
                    "company_name": cand.entity_name,
                    "form": str(pf["form"]),
                    "report_date": str(pf["report_date"]),
                    "acceptance_raw": str(pf["acceptance_raw"]),
                    "acceptance_utc": str(pf["acceptance_utc"]),
                    "acceptance_date": str(pf["acceptance_date"]),
                    "window": win,
                    "sector": sector,
                    "size_tercile": cand.size_tercile,
                }
            )
            section_records.append(
                {
                    "accession_number": accn,
                    "cik": cand.cik,
                    "form": str(pf["form"]),
                    "window": win,
                    "mda_chars": len(sections.mda_text),
                    "risk_chars": len(sections.risk_factors_text),
                    "mda_sha256": sections.mda_sha256,
                    "risk_sha256": sections.risk_sha256,
                    "original_tokens": sliced.original_tokens,
                    "retained_tokens": sliced.retained_tokens,
                    "truncated_flag": sliced.truncated_flag,
                    "rf_included_flag": sliced.rf_included_flag,
                    "mda_liquidity_found_flag": sliced.mda_liquidity_found_flag,
                }
            )
            xbrl_records.append(
                {
                    "accession_number": accn,
                    "cik": cand.cik,
                    "revenue": xbrl.revenue,
                    "operating_income": xbrl.operating_income,
                    "cash_and_equivalents": xbrl.cash_and_equivalents,
                    "total_debt": xbrl.total_debt,
                }
            )

    gold_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "accession_number",
        "cik",
        "ticker",
        "form",
        "acceptance_date",
        "window",
        "sector",
        "size_tercile",
        "label_path",
    ]
    with gold_manifest_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(gold_rows)

    pq_dir = data_dir / "parquet"
    if filing_records:
        write_parquet_records(filing_records, pq_dir / "filings.parquet")
        write_parquet_records(section_records, pq_dir / "sections.parquet")
        write_parquet_records(xbrl_records, pq_dir / "xbrl_facts.parquet")
    (data_dir / "gold_xbrl_prefill.json").write_text(
        json.dumps(gold_xbrl_prefill, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    prices_dir = data_dir / "prices"
    unique_tickers = sorted({str(r["ticker"]) for r in filing_records})
    source_counts: Counter[str] = Counter()
    bars_by_ticker: dict[str, Any] = {}
    for tick in unique_tickers:
        res = fetch_daily_bars(tick, cache_dir=prices_dir, skip_stooq=True)
        source_counts[res.source] += 1
        bars_by_ticker[tick] = res.bars

    raw_ret_21d: dict[str, float | None] = {}
    for rec in filing_records:
        accn = str(rec["accession_number"])
        tick = str(rec["ticker"])
        bars = bars_by_ticker.get(tick, [])
        acc_utc = datetime.fromisoformat(str(rec["acceptance_utc"]))
        entry = first_entry_trade_date(acc_utc, [b.trade_date for b in bars])
        raw_ret_21d[accn] = compute_open_to_open_return(bars, entry, 21) if entry else None

    _ = compute_excess_returns(raw_ret_21d)
    surv_21d = analyze_survivorship(list(raw_ret_21d.values()))

    orig_arr = np.array([int(r["original_tokens"]) for r in section_records], dtype=np.float64)
    ret_arr = np.array([int(r["retained_tokens"]) for r in section_records], dtype=np.float64)
    dry_run = compute_real_token_dry_run_costs(
        original_tokens=orig_arr,
        retained_tokens=ret_arr,
        pricing_cfg=pricing_cfg,
        models_cfg=models_cfg,
        budget_cfg=budget_cfg,
        ledger_path=data_dir / "dry_run_ledger.sqlite",
    )

    report = {
        "universe_firms": len(candidates),
        "issuers_scanned": scanned_issuers,
        "gold_filings_selected": len(gold_rows),
        "target_per_window": target_per_window,
        "window_counts": dict(Counter(r["window"] for r in gold_rows)),
        "form_counts": dict(Counter(r["form"] for r in gold_rows)),
        "tercile_counts": dict(Counter(r["size_tercile"] for r in gold_rows)),
        "sector_counts": dict(Counter(r["sector"] for r in gold_rows)),
        "truncation_stats": {
            "truncated_count": sum(1 for r in section_records if r["truncated_flag"]),
            "rf_included_count": sum(1 for r in section_records if r["rf_included_flag"]),
            "liquidity_found_count": sum(
                1 for r in section_records if r["mda_liquidity_found_flag"]
            ),
            "max_retained_tokens": int(np.max(ret_arr)) if ret_arr.size else 0,
            "mean_retained_tokens": int(round(float(np.mean(ret_arr)))) if ret_arr.size else 0,
        },
        "price_sources": dict(source_counts),
        "survivorship_21d_gold": {
            "total": surv_21d.total_filings,
            "available": surv_21d.available_filings,
            "missing": surv_21d.missing_filings,
            "missing_share": surv_21d.missing_share,
            "survivors_mean_21d": surv_21d.survivors_mean_return,
        },
        "dry_run_cost": dry_run,
    }
    (data_dir / "dry_run_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return report


def compute_real_token_dry_run_costs(
    *,
    original_tokens: np.ndarray,
    retained_tokens: np.ndarray,
    pricing_cfg: PricingConfig,
    models_cfg: ModelsConfig,
    budget_cfg: BudgetConfig,
    ledger_path: Path,
    unified_token_cap: int = DEFAULT_TOTAL_TOKEN_BUDGET,
) -> dict[str, Any]:
    """Estimate live pilot and unified 8k/8k batch costs from real ingested token counts."""
    at_utc = datetime(2026, 12, 20, 0, 0, tzinfo=UTC)
    if original_tokens.size == 0 or retained_tokens.size == 0:
        return {"error": "no_ingested_sections"}

    raw_mean = int(round(float(np.mean(original_tokens))))
    raw_p50 = int(round(float(np.median(original_tokens))))
    raw_p95 = int(round(float(np.percentile(original_tokens, 95))))
    raw_max = int(np.max(original_tokens))

    ret_mean = int(round(float(np.mean(retained_tokens))))
    ret_p50 = int(round(float(np.median(retained_tokens))))
    ret_max = int(np.max(retained_tokens))

    def _scenario(mean_in_tok: int) -> dict[str, Any]:
        pilot_ext = 300 * compute_cost_usd(
            pricing_cfg,
            model="gemini-3.1-flash-lite",
            mode="live",
            prompt_tokens=mean_in_tok,
            candidates_tokens=600,
            thoughts_tokens=400,
            at_utc=at_utc,
            assume_zero_cache=True,
        )
        pilot_reid = 300 * compute_cost_usd(
            pricing_cfg,
            model="gemini-3.1-flash-lite",
            mode="live",
            prompt_tokens=mean_in_tok,
            candidates_tokens=200,
            thoughts_tokens=300,
            at_utc=at_utc,
            assume_zero_cache=True,
        )
        pilot_total = pilot_ext + pilot_reid

        audit_31 = 3600 * compute_cost_usd(
            pricing_cfg,
            model="gemini-3.1-flash-lite",
            mode="batch",
            prompt_tokens=mean_in_tok,
            candidates_tokens=600,
            thoughts_tokens=400,
            at_utc=at_utc,
            assume_zero_cache=True,
        )
        audit_35 = 3600 * compute_cost_usd(
            pricing_cfg,
            model="gemini-3.5-flash-lite",
            mode="batch",
            prompt_tokens=mean_in_tok,
            candidates_tokens=500,
            thoughts_tokens=200,
            at_utc=at_utc,
            assume_zero_cache=True,
        )
        gold_31 = 120 * compute_cost_usd(
            pricing_cfg,
            model="gemini-3.1-flash-lite",
            mode="batch",
            prompt_tokens=mean_in_tok,
            candidates_tokens=900,
            thoughts_tokens=600,
            at_utc=at_utc,
            assume_zero_cache=True,
        )
        gold_35 = 120 * compute_cost_usd(
            pricing_cfg,
            model="gemini-3.5-flash-lite",
            mode="batch",
            prompt_tokens=mean_in_tok,
            candidates_tokens=800,
            thoughts_tokens=400,
            at_utc=at_utc,
            assume_zero_cache=True,
        )
        gold_h = 120 * compute_cost_usd(
            pricing_cfg,
            model="gemini-4-hydrogen",
            mode="batch",
            prompt_tokens=mean_in_tok,
            candidates_tokens=1000,
            thoughts_tokens=1000,
            at_utc=at_utc,
            assume_zero_cache=True,
        )
        gold_n = 60 * compute_cost_usd(
            pricing_cfg,
            model="gemini-4-neon",
            mode="batch",
            prompt_tokens=mean_in_tok,
            candidates_tokens=1200,
            thoughts_tokens=1300,
            at_utc=at_utc,
            assume_zero_cache=True,
        )
        mg_h = 120 * compute_cost_usd(
            pricing_cfg,
            model="gemini-4-hydrogen",
            mode="batch",
            prompt_tokens=mean_in_tok,
            candidates_tokens=600,
            thoughts_tokens=400,
            at_utc=at_utc,
            assume_zero_cache=True,
        )
        reid_31 = 1000 * compute_cost_usd(
            pricing_cfg,
            model="gemini-3.1-flash-lite",
            mode="batch",
            prompt_tokens=mean_in_tok,
            candidates_tokens=200,
            thoughts_tokens=300,
            at_utc=at_utc,
            assume_zero_cache=True,
        )
        reid_h = 200 * compute_cost_usd(
            pricing_cfg,
            model="gemini-4-hydrogen",
            mode="batch",
            prompt_tokens=mean_in_tok,
            candidates_tokens=300,
            thoughts_tokens=500,
            at_utc=at_utc,
            assume_zero_cache=True,
        )
        core_batch = (
            audit_31 + audit_35 + gold_31 + gold_35 + gold_h + gold_n + mg_h + reid_31 + reid_h
        )
        retry_10pct = 0.10 * core_batch
        total_planned = core_batch + budget_cfg.gemini.dev_live_cap_usd + retry_10pct
        headroom = budget_cfg.gemini.total_cap_usd - total_planned
        return {
            "unified_mean_input_tokens": mean_in_tok,
            "live_pilot_3tier_usd": round(pilot_total, 2),
            "fits_live_3usd_cap": pilot_total <= budget_cfg.gemini.dev_live_cap_usd,
            "audit_did_usd": round(audit_31 + audit_35, 2),
            "gold_set_4models_usd": round(gold_31 + gold_35 + gold_h + gold_n, 2),
            "hydrogen_masking_gap_incremental_usd": round(mg_h, 2),
            "reid_batch_probe_usd": round(reid_31 + reid_h, 2),
            "core_batch_usd": round(core_batch, 2),
            "retry_10pct_usd": round(retry_10pct, 2),
            "total_planned_with_3usd_pilot_cap": round(total_planned, 2),
            "headroom_under_30usd": round(headroom, 2),
            "fits_30usd_hard_cap": total_planned <= budget_cfg.gemini.total_cap_usd,
        }

    ledger = SQLiteLedger(ledger_path)
    guard = BudgetGuard(pricing_cfg, models_cfg, budget_cfg, ledger)
    guard_check = guard.estimate_and_check_batch(
        model="gemini-3.1-flash-lite",
        purpose="bulk",
        n_requests=3600,
        mean_input_tokens=ret_mean,
        pilot_p95_output_tokens=1000,
        at_utc=at_utc,
    )

    return {
        "unified_token_cap": unified_token_cap,
        "real_untruncated_tokens": {
            "p50": raw_p50,
            "mean": raw_mean,
            "p95": raw_p95,
            "max": raw_max,
        },
        "real_retained_8k_tokens": {"p50": ret_p50, "mean": ret_mean, "max": ret_max},
        "untruncated_projection": _scenario(raw_mean),
        "unified_8k_projection": _scenario(ret_mean),
        "guard_audit_31_projected_usd": round(guard_check.projected_usd, 2),
    }
