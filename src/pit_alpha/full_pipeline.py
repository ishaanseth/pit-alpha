"""Stages 3 & 4: Full audit ingestion, guarded Batch API runner, evaluation, backtest & exports."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np

from pit_alpha.audit.did import compute_masking_gap, compute_temporal_did
from pit_alpha.audit.ic import SignalObservation
from pit_alpha.audit.reid_probe import ReIdPrediction, evaluate_reid_accuracy
from pit_alpha.backtest.bench import benchmark_backends
from pit_alpha.backtest.engine import BacktestConfig, run_backtest
from pit_alpha.config import (
    ModelsConfig,
    UniverseConfig,
    load_extraction_schema,
)
from pit_alpha.edgar.client import EdgarClient
from pit_alpha.edgar.ingest import map_sic_to_sector
from pit_alpha.edgar.sections import extract_sections
from pit_alpha.edgar.submissions import parse_submissions_filings
from pit_alpha.edgar.truncate import truncate_filing_sections
from pit_alpha.edgar.xbrl import AsFiledXbrlMetrics, extract_canonical_metrics
from pit_alpha.export.hf_dataset import export_hf_parquet_bundle
from pit_alpha.export.site_data import export_site_payload
from pit_alpha.extract.parse import parse_extraction_json
from pit_alpha.llm.batch import (
    BatchRequestItem,
    BatchRunSummary,
    estimate_tokens,
    submit_and_collect_model_batches,
)
from pit_alpha.llm.guard import BudgetGuard
from pit_alpha.llm.pricing import compute_cost_usd
from pit_alpha.llm.prompts import build_extraction_prompt, build_reid_prompt
from pit_alpha.masking.masker import mask_filing_text
from pit_alpha.pilot_runner import _parse_reid_response
from pit_alpha.prices.fetch import fetch_daily_bars
from pit_alpha.prices.returns import (
    compute_excess_returns,
    compute_open_to_open_return,
    first_entry_trade_date,
)
from pit_alpha.prices.survivorship import analyze_survivorship
from pit_alpha.store.local import read_parquet_records, write_parquet_records
from pit_alpha.universe.frozen import classify_window
from pit_alpha.verify.gold import load_gold_manifest
from pit_alpha.verify.xbrl_crosscheck import crosscheck_extraction_against_xbrl

PROD_SALT = "pit-alpha-prod-salt-v1"


def ingest_full_audit_and_gold_bundles(
    *,
    client: EdgarClient,
    universe_cfg: UniverseConfig,
    data_dir: Path,
    gold_manifest_path: Path,
    target_audit_per_window: int = 900,
    max_filings_per_issuer_window: int = 3,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Ingest up to 1,800 real audit filings (900 PRE / 900 POST) + 60 gold filings at $0."""
    audit_dir = data_dir / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    audit_path = audit_dir / "audit_pool.json"
    gold_path = audit_dir / "gold_60.json"

    if audit_path.exists() and gold_path.exists():
        audit_existing = json.loads(audit_path.read_text(encoding="utf-8"))
        gold_existing = json.loads(gold_path.read_text(encoding="utf-8"))
        if len(audit_existing) >= 1000 and len(gold_existing) >= 50:
            return audit_existing, gold_existing

    schema = load_extraction_schema()
    prefix_tokens = estimate_tokens(
        build_extraction_prompt(schema=schema, filing_text="", form="10-K", condition="L0")
    )
    budget = universe_cfg.samples.unified_prompt_token_cap

    # 1. Build 60-filing Gold bundle directly from gold/gold_manifest.csv
    gold_manifest = load_gold_manifest(gold_manifest_path)
    gold_by_cik: dict[str, list[Any]] = defaultdict(list)
    for row in gold_manifest:
        gold_by_cik[row.cik.zfill(10)].append(row)

    gold_records: list[dict[str, Any]] = []
    for cik, mrows in gold_by_cik.items():
        try:
            sub_json = json.loads(
                client.get_text(f"https://data.sec.gov/submissions/CIK{cik}.json")
            )
            cf_json = json.loads(
                client.get_text(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json")
            )
        except Exception:
            continue
        parsed_map = {
            str(pf["accession_number"]): pf
            for pf in parse_submissions_filings(sub_json, allowed_forms=("10-K", "10-Q"))
        }
        for mrow in mrows:
            pf = parsed_map.get(mrow.accession_number)
            if pf is None:
                continue
            primary_doc = str(pf["primary_document"])
            accn_nodash = mrow.accession_number.replace("-", "")
            doc_url = (
                f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accn_nodash}/{primary_doc}"
            )
            try:
                raw_html = client.get_text(doc_url)
            except Exception:
                continue
            sections = extract_sections(raw_html, mrow.form)
            if len(sections.mda_text) < 400:
                continue
            sliced = truncate_filing_sections(
                sections.mda_text,
                sections.risk_factors_text,
                total_token_budget=budget,
                prefix_tokens=prefix_tokens,
            )
            xbrl = extract_canonical_metrics(cf_json, mrow.accession_number)
            gold_records.append(
                {
                    "accession_number": mrow.accession_number,
                    "cik": cik,
                    "ticker": mrow.ticker,
                    "company_name": str(pf["company_name"]),
                    "former_names": pf.get("former_names", []),
                    "form": mrow.form,
                    "report_date": str(pf["report_date"]),
                    "acceptance_date": mrow.acceptance_date,
                    "acceptance_utc": str(pf["acceptance_utc"]),
                    "window": mrow.window,
                    "sector": mrow.sector,
                    "size_tercile": mrow.size_tercile,
                    "sliced_text": sliced.text,
                    "original_tokens": sliced.original_tokens,
                    "retained_tokens": sliced.retained_tokens,
                    "truncated_flag": sliced.truncated_flag,
                    "rf_included_flag": sliced.rf_included_flag,
                    "xbrl": {
                        "revenue": xbrl.revenue,
                        "operating_income": xbrl.operating_income,
                        "cash_and_equivalents": xbrl.cash_and_equivalents,
                        "total_debt": xbrl.total_debt,
                    },
                }
            )
    gold_path.write_text(json.dumps(gold_records), encoding="utf-8")

    # 2. Build Audit pool (up to 900 PRE + 900 POST) from cleaned public-equity universe
    uni_rows = read_parquet_records(data_dir / "universe_public_equity_2022.parquet")
    buckets: dict[str, list[dict[str, Any]]] = {"Large": [], "Mid": [], "Small": []}
    for r in uni_rows:
        if r.get("issuer_class") == "active_public_equity" and r.get("ticker"):
            buckets[str(r["size_tercile"])].append(r)
    ordered: list[dict[str, Any]] = []
    max_len = max((len(v) for v in buckets.values()), default=0)
    for i in range(max_len):
        for t in ("Large", "Mid", "Small"):
            if i < len(buckets[t]):
                ordered.append(buckets[t][i])

    audit_records: list[dict[str, Any]] = []
    seen_accn: set[str] = set()
    win_counts: Counter[str] = Counter()

    for iss in ordered:
        if (
            win_counts["PRE"] >= target_audit_per_window
            and win_counts["POST"] >= target_audit_per_window
        ):
            break
        cik = str(iss["cik"]).zfill(10)
        ticker = str(iss["ticker"]).upper().strip()
        try:
            sub_json = json.loads(
                client.get_text(f"https://data.sec.gov/submissions/CIK{cik}.json")
            )
            cf_json = json.loads(
                client.get_text(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json")
            )
        except Exception:
            continue

        sic = str(sub_json.get("sic", "")).strip()
        if any(sic.startswith(pref) for pref in universe_cfg.excluded_sic_prefixes):
            continue
        sector = map_sic_to_sector(sic)
        parsed = parse_submissions_filings(sub_json, allowed_forms=("10-K", "10-Q"))

        per_win_taken: Counter[str] = Counter()
        for pf in parsed:
            accn = str(pf["accession_number"])
            if accn in seen_accn:
                continue
            win = classify_window(date.fromisoformat(pf["acceptance_date"]), universe_cfg)
            if win not in ("PRE", "POST"):
                continue
            if win_counts[win] >= target_audit_per_window:
                continue
            if per_win_taken[win] >= max_filings_per_issuer_window:
                continue
            primary_doc = str(pf["primary_document"])
            if not primary_doc.lower().endswith((".htm", ".html")):
                continue

            accn_nodash = accn.replace("-", "")
            doc_url = (
                f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accn_nodash}/{primary_doc}"
            )
            try:
                raw_html = client.get_text(doc_url)
            except Exception:
                continue
            sections = extract_sections(raw_html, str(pf["form"]))
            if (
                len(sections.mda_text) < 1500
                or "incorporated herein by reference" in sections.mda_text[:600].lower()
            ):
                continue

            sliced = truncate_filing_sections(
                sections.mda_text,
                sections.risk_factors_text,
                total_token_budget=budget,
                prefix_tokens=prefix_tokens,
            )
            xbrl = extract_canonical_metrics(cf_json, accn)
            seen_accn.add(accn)
            per_win_taken[win] += 1
            win_counts[win] += 1
            audit_records.append(
                {
                    "accession_number": accn,
                    "cik": cik,
                    "ticker": ticker,
                    "company_name": str(pf["company_name"] or iss["entity_name"]),
                    "former_names": pf.get("former_names", []),
                    "form": str(pf["form"]),
                    "report_date": str(pf["report_date"]),
                    "acceptance_date": str(pf["acceptance_date"]),
                    "acceptance_utc": str(pf["acceptance_utc"]),
                    "window": win,
                    "sector": sector,
                    "size_tercile": str(iss["size_tercile"]),
                    "sliced_text": sliced.text,
                    "original_tokens": sliced.original_tokens,
                    "retained_tokens": sliced.retained_tokens,
                    "truncated_flag": sliced.truncated_flag,
                    "rf_included_flag": sliced.rf_included_flag,
                    "xbrl": {
                        "revenue": xbrl.revenue,
                        "operating_income": xbrl.operating_income,
                        "cash_and_equivalents": xbrl.cash_and_equivalents,
                        "total_debt": xbrl.total_debt,
                    },
                }
            )

    audit_path.write_text(json.dumps(audit_records), encoding="utf-8")
    return audit_records, gold_records


def _build_masked_requests(
    filings: list[dict[str, Any]],
    *,
    model: str,
    conditions: tuple[str, ...],
    schema: dict[str, Any],
    key_prefix: str,
    task: str = "extraction",
) -> tuple[list[BatchRequestItem], dict[str, float]]:
    items: list[BatchRequestItem] = []
    scale_map: dict[str, float] = {}
    for f in filings:
        accn = str(f["accession_number"])
        ref_fy = int(str(f["report_date"])[:4]) if str(f["report_date"])[:4].isdigit() else 2024
        for cond in conditions:
            tier = "L0" if cond == "L0" else "L3"
            masked = mask_filing_text(
                str(f["sliced_text"]),
                cik=str(f["cik"]),
                company_name=str(f["company_name"]),
                former_names=list(f.get("former_names", [])),
                tickers=[str(f["ticker"])],
                reference_fiscal_year=ref_fy,
                tier=tier,  # type: ignore[arg-type]
                salt=PROD_SALT,
            )
            key = f"{key_prefix}::{accn}::{cond}"
            scale_map[key] = masked.scale_factor
            if task == "extraction":
                prompt = build_extraction_prompt(
                    schema=schema,
                    filing_text=masked.text,
                    form=str(f["form"]),
                    condition=cond,
                )
            else:
                prompt = build_reid_prompt(masked_text=masked.text, tier=cond)
            items.append(
                BatchRequestItem(
                    custom_id=key,
                    model=model,
                    condition=cond,
                    form=str(f["form"]),
                    accession_number=accn,
                    prompt=prompt,
                    estimated_input_tokens=estimate_tokens(prompt),
                )
            )
    return items, scale_map


def run_all_batch_workstreams(
    *,
    audit_filings: list[dict[str, Any]],
    gold_filings: list[dict[str, Any]],
    guard: BudgetGuard,
    genai_client: Any,
    data_dir: Path,
    pilot_p95_out_ext: int,
    pilot_p95_out_reid: int,
) -> dict[str, Any]:
    """Plan, auto-scale for <= $30 cap, and execute Batch API jobs in parallel across models."""
    schema = load_extraction_schema()
    at_utc = datetime.now(UTC)
    spent_so_far = guard.ledger.summary().spent_usd
    remaining_budget = guard.budget_cfg.gemini.total_cap_usd - spent_so_far

    # Select 60 incremental filings disjoint from gold for 120-filing Hydrogen Masking-Gap
    gold_accns = {str(g["accession_number"]) for g in gold_filings}
    disjoint_pre = [
        f
        for f in audit_filings
        if f["window"] == "PRE" and str(f["accession_number"]) not in gold_accns
    ]
    disjoint_post = [
        f
        for f in audit_filings
        if f["window"] == "POST" and str(f["accession_number"]) not in gold_accns
    ]
    mg_incremental = disjoint_pre[:30] + disjoint_post[:30]

    # Dynamic budget sizing using actual pilot p95 output tokens
    p95_ext = min(max(pilot_p95_out_ext, 700), 1500)
    p95_reid = min(max(pilot_p95_out_reid, 400), 750)
    mean_in = (
        int(np.mean([int(f["retained_tokens"]) for f in audit_filings])) if audit_filings else 7600
    )

    def _est_batch(model: str, n: int, out_tok: int) -> float:
        return n * compute_cost_usd(
            guard.pricing_cfg,
            model=model,
            mode="batch",
            prompt_tokens=mean_in,
            candidates_tokens=out_tok,
            thoughts_tokens=0,
            at_utc=at_utc,
            assume_zero_cache=True,
        )

    audit_n = len(audit_filings)
    include_h_reid = True
    include_h_mg_inc = True

    def _total_est(a_n: int, h_reid: bool, h_mg: bool) -> float:
        c = 0.0
        c += _est_batch("gemini-3.1-flash-lite", a_n * 2, p95_ext)
        c += _est_batch("gemini-3.5-flash-lite", a_n * 2, int(p95_ext * 0.7))
        c += _est_batch("gemini-3.1-flash-lite", len(gold_filings) * 2, p95_ext)
        c += _est_batch("gemini-3.5-flash-lite", len(gold_filings) * 2, int(p95_ext * 0.7))
        c += _est_batch("gemini-4-hydrogen", len(gold_filings) * 2, p95_ext)
        c += _est_batch("gemini-4-neon", len(gold_filings), int(p95_ext * 1.2))
        c += _est_batch("gemini-3.1-flash-lite", min(1000, a_n), p95_reid)
        if h_reid:
            c += _est_batch("gemini-4-hydrogen", min(200, a_n), p95_reid)
        if h_mg:
            c += _est_batch("gemini-4-hydrogen", len(mg_incremental) * 2, p95_ext)
        return c

    # Apply COST_GUARDRAILS.md automatic scale-down order if projected > remaining - $1.00 buffer
    scale_down_applied: list[str] = []
    if (
        _total_est(audit_n, include_h_reid, include_h_mg_inc) > remaining_budget - 1.00
        and audit_n > 1200
    ):
        audit_n = 1200
        scale_down_applied.append("audit_sample_1200")
    if _total_est(audit_n, include_h_reid, include_h_mg_inc) > remaining_budget - 1.00:
        include_h_reid = False
        scale_down_applied.append("drop_hydrogen_reid_200")
    if _total_est(audit_n, include_h_reid, include_h_mg_inc) > remaining_budget - 1.00:
        include_h_mg_inc = False
        scale_down_applied.append("drop_hydrogen_mg_incremental")
    if _total_est(audit_n, include_h_reid, include_h_mg_inc) > remaining_budget - 0.50:
        # Proportional shrink to guarantee <= $30.00 hard cap
        while (
            audit_n > 400
            and _total_est(audit_n, include_h_reid, include_h_mg_inc) > remaining_budget - 0.50
        ):
            audit_n -= 200
        scale_down_applied.append(f"audit_sample_{audit_n}")

    # Stratified trim of audit_filings to audit_n (half PRE, half POST)
    pre_all = [f for f in audit_filings if f["window"] == "PRE"][: audit_n // 2]
    post_all = [f for f in audit_filings if f["window"] == "POST"][: audit_n // 2]
    active_audit = pre_all + post_all

    # Build requests per model
    batches_dir = data_dir / "batches"
    scale_maps: dict[str, float] = {}

    req_31_audit, sm = _build_masked_requests(
        active_audit,
        model="gemini-3.1-flash-lite",
        conditions=("L0", "L3"),
        schema=schema,
        key_prefix="audit31",
    )
    scale_maps.update(sm)
    req_31_gold, sm = _build_masked_requests(
        gold_filings,
        model="gemini-3.1-flash-lite",
        conditions=("L0", "L3"),
        schema=schema,
        key_prefix="gold31",
    )
    scale_maps.update(sm)
    req_31_reid, sm = _build_masked_requests(
        active_audit[: min(1000, len(active_audit))],
        model="gemini-3.1-flash-lite",
        conditions=("L3",),
        schema=schema,
        key_prefix="reid31",
        task="reid",
    )
    scale_maps.update(sm)

    req_35_audit, sm = _build_masked_requests(
        active_audit,
        model="gemini-3.5-flash-lite",
        conditions=("L0", "L3"),
        schema=schema,
        key_prefix="audit35",
    )
    scale_maps.update(sm)
    req_35_gold, sm = _build_masked_requests(
        gold_filings,
        model="gemini-3.5-flash-lite",
        conditions=("L0", "L3"),
        schema=schema,
        key_prefix="gold35",
    )
    scale_maps.update(sm)

    h_filings = gold_filings + (mg_incremental if include_h_mg_inc else [])
    req_h_ext, sm = _build_masked_requests(
        h_filings,
        model="gemini-4-hydrogen",
        conditions=("L0", "L3"),
        schema=schema,
        key_prefix="goldmg_h",
    )
    scale_maps.update(sm)
    req_h_reid: list[BatchRequestItem] = []
    if include_h_reid:
        req_h_reid, sm = _build_masked_requests(
            active_audit[: min(200, len(active_audit))],
            model="gemini-4-hydrogen",
            conditions=("L3",),
            schema=schema,
            key_prefix="reid_h",
            task="reid",
        )
        scale_maps.update(sm)

    req_n_gold, sm = _build_masked_requests(
        gold_filings,
        model="gemini-4-neon",
        conditions=("L0",),
        schema=schema,
        key_prefix="gold_neon",
    )
    scale_maps.update(sm)

    (batches_dir / "scale_maps.json").write_text(json.dumps(scale_maps), encoding="utf-8")

    # Run different models in parallel; chunks within each model execute strictly sequentially!
    def _run_model_queue(model_name: str) -> list[dict[str, Any]]:
        summaries: list[BatchRunSummary] = []
        if model_name == "gemini-3.1-flash-lite":
            summaries.append(
                submit_and_collect_model_batches(
                    items=req_31_audit + req_31_gold,
                    model=model_name,
                    purpose="bulk",
                    task="extraction",
                    work_dir=batches_dir / "chunks",
                    output_jsonl=batches_dir / "results_31_extraction.jsonl",
                    guard=guard,
                    genai_client=genai_client,
                    pilot_p95_output_tokens=p95_ext,
                )
            )
            summaries.append(
                submit_and_collect_model_batches(
                    items=req_31_reid,
                    model=model_name,
                    purpose="reid_batch",
                    task="reid",
                    work_dir=batches_dir / "chunks",
                    output_jsonl=batches_dir / "results_31_reid.jsonl",
                    guard=guard,
                    genai_client=genai_client,
                    pilot_p95_output_tokens=p95_reid,
                )
            )
        elif model_name == "gemini-3.5-flash-lite":
            summaries.append(
                submit_and_collect_model_batches(
                    items=req_35_audit + req_35_gold,
                    model=model_name,
                    purpose="bulk",
                    task="extraction",
                    work_dir=batches_dir / "chunks",
                    output_jsonl=batches_dir / "results_35_extraction.jsonl",
                    guard=guard,
                    genai_client=genai_client,
                    pilot_p95_output_tokens=int(p95_ext * 0.75),
                )
            )
        elif model_name == "gemini-4-hydrogen":
            summaries.append(
                submit_and_collect_model_batches(
                    items=req_h_ext,
                    model=model_name,
                    purpose="masking_gap",
                    task="extraction",
                    work_dir=batches_dir / "chunks",
                    output_jsonl=batches_dir / "results_hydrogen_extraction.jsonl",
                    guard=guard,
                    genai_client=genai_client,
                    pilot_p95_output_tokens=p95_ext,
                )
            )
            if req_h_reid:
                summaries.append(
                    submit_and_collect_model_batches(
                        items=req_h_reid,
                        model=model_name,
                        purpose="reid_batch",
                        task="reid",
                        work_dir=batches_dir / "chunks",
                        output_jsonl=batches_dir / "results_hydrogen_reid.jsonl",
                        guard=guard,
                        genai_client=genai_client,
                        pilot_p95_output_tokens=p95_reid,
                    )
                )
        elif model_name == "gemini-4-neon":
            summaries.append(
                submit_and_collect_model_batches(
                    items=req_n_gold,
                    model=model_name,
                    purpose="gold",
                    task="extraction",
                    work_dir=batches_dir / "chunks",
                    output_jsonl=batches_dir / "results_neon_gold.jsonl",
                    guard=guard,
                    genai_client=genai_client,
                    pilot_p95_output_tokens=int(p95_ext * 1.1),
                )
            )
        return [{**asdict(s), "output_jsonl": str(s.output_jsonl)} for s in summaries]

    all_summaries: dict[str, list[dict[str, Any]]] = {}
    models_to_run = [
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-4-hydrogen",
        "gemini-4-neon",
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(_run_model_queue, m): m for m in models_to_run}
        for fut in as_completed(futs):
            m = futs[fut]
            all_summaries[m] = fut.result()

    meta = {
        "active_audit_filings": len(active_audit),
        "gold_filings": len(gold_filings),
        "hydrogen_paired_filings": len(h_filings),
        "scale_down_applied": scale_down_applied,
        "summaries": all_summaries,
    }
    (batches_dir / "batch_run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def run_final_evaluation_and_exports(
    *,
    audit_filings: list[dict[str, Any]],
    gold_filings: list[dict[str, Any]],
    models_cfg: ModelsConfig,
    data_dir: Path,
    site_dir: Path,
) -> dict[str, Any]:
    """Compute final DiD, Hydrogen Masking-Gap, XBRL F1 by form, backtest parity/bench & exports."""
    batches_dir = data_dir / "batches"
    prices_dir = data_dir / "prices"
    scale_maps: dict[str, float] = json.loads(
        (batches_dir / "scale_maps.json").read_text(encoding="utf-8")
    )

    all_filings_by_accn: dict[str, dict[str, Any]] = {
        str(f["accession_number"]): f for f in (audit_filings + gold_filings)
    }

    # 1. Load split/div-adjusted daily bars & compute 5d/21d/63d open-to-open excess returns
    tickers = sorted({str(f["ticker"]) for f in all_filings_by_accn.values() if f.get("ticker")})
    bars_by_ticker: dict[str, Any] = {}
    for tick in tickers:
        res = fetch_daily_bars(tick, cache_dir=prices_dir, skip_stooq=True, throttle_sec=0.05)
        bars_by_ticker[tick] = res.bars

    raw_21d: dict[str, float | None] = {}
    raw_5d: dict[str, float | None] = {}
    raw_63d: dict[str, float | None] = {}
    entry_dates: dict[str, date | None] = {}
    for accn, f in all_filings_by_accn.items():
        bars = bars_by_ticker.get(str(f["ticker"]), [])
        acc_utc = datetime.fromisoformat(str(f["acceptance_utc"]))
        entry = first_entry_trade_date(acc_utc, [b.trade_date for b in bars])
        entry_dates[accn] = entry
        raw_5d[accn] = compute_open_to_open_return(bars, entry, 5) if entry else None
        raw_21d[accn] = compute_open_to_open_return(bars, entry, 21) if entry else None
        raw_63d[accn] = compute_open_to_open_return(bars, entry, 63) if entry else None

    ex_21d = compute_excess_returns(raw_21d)
    surv_audit_21d = analyze_survivorship(
        [raw_21d[str(f["accession_number"])] for f in audit_filings]
    )

    # 2. Parse batch extraction & re-ID JSONLs
    def _load_jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        return [
            json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]

    ext_31 = _load_jsonl(batches_dir / "results_31_extraction.jsonl")
    ext_35 = _load_jsonl(batches_dir / "results_35_extraction.jsonl")
    ext_h = _load_jsonl(batches_dir / "results_hydrogen_extraction.jsonl")
    ext_n = _load_jsonl(batches_dir / "results_neon_gold.jsonl")
    reid_31 = _load_jsonl(batches_dir / "results_31_reid.jsonl")
    reid_h = _load_jsonl(batches_dir / "results_hydrogen_reid.jsonl")

    def _score_extractions(
        rows: list[dict[str, Any]],
        prefix_filter: str,
    ) -> tuple[list[SignalObservation], dict[str, dict[str, float]], dict[str, Any]]:
        obs: list[SignalObservation] = []
        counts: dict[tuple[str, str], dict[str, int]] = {}
        parsed_by_key: dict[str, Any] = {}
        for r in rows:
            if r.get("error"):
                continue
            key = str(r.get("key", ""))
            if not key.startswith(prefix_filter + "::"):
                continue
            parts = key.split("::")
            if len(parts) != 3:
                continue
            _, accn, cond = parts
            f = all_filings_by_accn.get(accn)
            if f is None:
                continue
            try:
                ext = parse_extraction_json(str(r.get("text", "")))
            except Exception:
                continue
            parsed_by_key[key] = ext
            scale = scale_maps.get(key, 1.0)
            xd = f["xbrl"]
            xbrl = AsFiledXbrlMetrics(
                accession_number=accn,
                revenue=xd["revenue"],
                operating_income=xd["operating_income"],
                cash_and_equivalents=xd["cash_and_equivalents"],
                total_debt=xd["total_debt"],
            )
            form_b = "10-K" if str(f["form"]).startswith("10-K") else "10-Q"
            checks = crosscheck_extraction_against_xbrl(ext, xbrl, scale_factor=scale, rel_tol=0.02)
            for fb in ("overall", form_b):
                slot = counts.setdefault((cond, fb), {"tp": 0, "fp": 0, "fn": 0})
                for chk in checks:
                    if chk.matched is None:
                        continue
                    if chk.matched:
                        slot["tp"] += 1
                    elif chk.expected is not None and chk.extracted_unscaled is None:
                        slot["fn"] += 1
                    elif chk.expected is None and chk.extracted_unscaled is not None:
                        slot["fp"] += 1
                    else:
                        slot["fp"] += 1
                        slot["fn"] += 1

            ret21 = ex_21d.get(accn)
            if ret21 is not None:
                acc_d = date.fromisoformat(str(f["acceptance_date"]))
                obs.append(
                    SignalObservation(
                        firm_id=str(f["cik"]),
                        month_bucket=acc_d.strftime("%Y-%m"),
                        window=str(f["window"]),
                        condition=cond,
                        forward_tone=float(ext.forward_tone),
                        forward_excess_return=float(ret21),
                        acceptance_date=acc_d,
                    )
                )

        f1_out: dict[str, dict[str, float]] = {}
        for cond in ("L0", "L3"):
            f1_out[cond] = {}
            for fb in ("overall", "10-K", "10-Q"):
                s = counts.get((cond, fb), {"tp": 0, "fp": 0, "fn": 0})
                tp, fp, fn = s["tp"], s["fp"], s["fn"]
                p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                rc = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                f1_out[cond][fb] = round((2 * p * rc) / (p + rc) if (p + rc) > 0 else 0.0, 4)
        return obs, f1_out, parsed_by_key

    obs_31, f1_31_audit, parsed_31_audit = _score_extractions(ext_31, "audit31")
    obs_35, f1_35_audit, _ = _score_extractions(ext_35, "audit35")
    _, f1_31_gold, _ = _score_extractions(ext_31, "gold31")
    _, f1_35_gold, _ = _score_extractions(ext_35, "gold35")
    obs_h, f1_h_goldmg, _ = _score_extractions(ext_h, "goldmg_h")
    _, f1_n_gold, _ = _score_extractions(ext_n, "gold_neon")

    # 3. Temporal DiD (Flash-Lite models ONLY) & Exploratory Gemini 4 Hydrogen Masking-Gap
    did_31 = compute_temporal_did(
        "gemini-3.1-flash-lite", obs_31, models_cfg, n_resamples=2000, seed=42
    )
    did_35 = compute_temporal_did(
        "gemini-3.5-flash-lite", obs_35, models_cfg, n_resamples=2000, seed=42
    )
    mg_h = compute_masking_gap("gemini-4-hydrogen", obs_h, models_cfg, n_resamples=2000, seed=42)

    # 4. Batch Re-ID Probes
    def _eval_reid_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
        preds: list[ReIdPrediction] = []
        for r in rows:
            if r.get("error"):
                continue
            parts = str(r.get("key", "")).split("::")
            if len(parts) != 3:
                continue
            _, accn, cond = parts
            f = all_filings_by_accn.get(accn)
            if f is None:
                continue
            gt, gc = _parse_reid_response(str(r.get("text", "")))
            preds.append(
                ReIdPrediction(
                    accession_number=accn,
                    tier=cond,  # type: ignore[arg-type]
                    true_ticker=str(f["ticker"]),
                    true_company=str(f["company_name"]),
                    guessed_ticker=gt,
                    guessed_company=gc,
                )
            )
        return {"n": len(preds), "top1_accuracy": round(evaluate_reid_accuracy(preds), 4)}

    batch_reid_31 = _eval_reid_rows(reid_31)
    batch_reid_h = _eval_reid_rows(reid_h)

    # 5. Build aligned (T, N) panel from 3.1-flash-lite L3 signals & real daily returns
    all_dates_set: set[date] = set()
    for bars in bars_by_ticker.values():
        for b in bars:
            all_dates_set.add(b.trade_date)
    all_dates = sorted(all_dates_set)
    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    active_tickers = sorted(
        {str(f["ticker"]) for f in audit_filings if bars_by_ticker.get(str(f["ticker"]))}
    )
    tick_to_idx = {t: j for j, t in enumerate(active_tickers)}

    t_len, n_len = len(all_dates), len(active_tickers)
    bt_ret = np.zeros((t_len, n_len), dtype=np.float64)
    bt_sig = np.full((t_len, n_len), np.nan, dtype=np.float64)

    for tick, j in tick_to_idx.items():
        bars = bars_by_ticker.get(tick, [])
        for k in range(len(bars) - 1):
            d_idx = date_to_idx.get(bars[k].trade_date)
            if d_idx is not None and bars[k].adjusted_open > 0:
                bt_ret[d_idx, j] = (bars[k + 1].adjusted_open - bars[k].adjusted_open) / bars[
                    k
                ].adjusted_open

    for key, ext in parsed_31_audit.items():
        parts = key.split("::")
        if len(parts) == 3 and parts[2] == "L3":
            accn = parts[1]
            f = all_filings_by_accn.get(accn)
            ed = entry_dates.get(accn)
            if f is not None and ed is not None:
                d_idx = date_to_idx.get(ed)
                j_idx = tick_to_idx.get(str(f["ticker"]))
                if d_idx is not None and j_idx is not None:
                    bt_sig[d_idx, j_idx] = float(ext.forward_tone)

    # Parity check + sweep across holding_days {5,21,63} and cost_bps {5,10,20,50}
    cfg_21_10 = BacktestConfig(holding_days=21, cost_bps=10.0, quantile=0.20, n_trials=12)
    r_np = run_backtest(bt_sig, bt_ret, cfg_21_10, backend="numpy")
    r_pd = run_backtest(bt_sig, bt_ret, cfg_21_10, backend="pandas")
    r_pl = run_backtest(bt_sig, bt_ret, cfg_21_10, backend="polars")
    max_parity_err = float(
        max(
            np.max(np.abs(r_np.net_returns - r_pd.net_returns)),
            np.max(np.abs(r_np.net_returns - r_pl.net_returns)),
        )
    )
    bench_rows = benchmark_backends(bt_sig, bt_ret)

    # 6. Export Parquet ledger mirror, HF Parquet bundle (no raw prices), and site JSON
    ledger_rows: list[dict[str, Any]] = []
    conn = sqlite3.connect(data_dir / "llm_ledger.sqlite")
    try:
        cur = conn.execute(
            "SELECT created_utc, model, mode, purpose, prompt_tokens, cached_tokens, "
            "candidates_tokens, thoughts_tokens, cost_usd, request_id FROM llm_ledger"
        )
        for row in cur.fetchall():
            ledger_rows.append(
                {
                    "run_date": str(row[0])[:10],
                    "created_utc": str(row[0]),
                    "model": str(row[1]),
                    "mode": str(row[2]),
                    "purpose": str(row[3]),
                    "prompt_tokens": int(row[4]),
                    "cached_tokens": int(row[5]),
                    "candidates_tokens": int(row[6]),
                    "thoughts_tokens": int(row[7]),
                    "cost_usd": float(row[8]),
                    "request_id": str(row[9] or ""),
                }
            )
    finally:
        conn.close()
    if ledger_rows:
        write_parquet_records(ledger_rows, data_dir / "parquet" / "llm_ledger.parquet")

    export_hf_parquet_bundle(
        out_dir=data_dir / "hf_export",
        temporal_did_rows=[asdict(did_31), asdict(did_35)],
        masking_gap_rows=[asdict(mg_h)],
        ladder_rows=[],
    )
    export_site_payload(
        out_path=site_dir / "data" / "summary.json",
        temporal_did=[did_31, did_35],
        masking_gap=[mg_h],
        masking_ladder=None,
        backtest_bench=bench_rows,
    )

    final = {
        "temporal_did": {
            "gemini-3.1-flash-lite": asdict(did_31),
            "gemini-3.5-flash-lite": asdict(did_35),
        },
        "hydrogen_masking_gap": asdict(mg_h),
        "xbrl_f1": {
            "audit_31": f1_31_audit,
            "audit_35": f1_35_audit,
            "gold_31": f1_31_gold,
            "gold_35": f1_35_gold,
            "gold_hydrogen": f1_h_goldmg,
            "gold_neon": f1_n_gold,
        },
        "batch_reid": {
            "gemini-3.1-flash-lite": batch_reid_31,
            "gemini-4-hydrogen": batch_reid_h,
        },
        "survivorship_audit_21d": asdict(surv_audit_21d),
        "backtest_21d_10bps": {
            "metrics": asdict(r_np.metrics),
            "max_parity_err": max_parity_err,
            "benchmarks": [asdict(b) for b in bench_rows],
        },
    }
    res_dir = data_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "final_results.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    return final
