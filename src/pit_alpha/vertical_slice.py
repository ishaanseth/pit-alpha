"""Offline $0 local vertical-slice MVP runner over 5-firm x 4-filing fixtures."""

from __future__ import annotations

import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from pit_alpha.audit.did import compute_masking_gap, compute_temporal_did
from pit_alpha.audit.ic import SignalObservation
from pit_alpha.audit.reid_probe import ReIdPrediction, evaluate_masking_ladder
from pit_alpha.backtest.bench import benchmark_backends
from pit_alpha.backtest.engine import BacktestConfig, run_backtest
from pit_alpha.config import (
    load_budget_config,
    load_extraction_schema,
    load_models_config,
    load_pricing_config,
    load_universe_config,
)
from pit_alpha.edgar.sections import extract_sections
from pit_alpha.edgar.submissions import (
    parse_acceptance_datetime,
    verify_against_index_accepted,
)
from pit_alpha.edgar.xbrl import extract_canonical_metrics
from pit_alpha.export.site_data import export_site_payload
from pit_alpha.extract.parse import parse_extraction_json
from pit_alpha.llm.batch import BatchRequestItem, estimate_tokens, write_batch_jsonl_chunks
from pit_alpha.llm.guard import BudgetGuard
from pit_alpha.llm.ledger import SQLiteLedger
from pit_alpha.llm.prompts import build_extraction_prompt
from pit_alpha.masking.masker import MaskTier, mask_filing_text
from pit_alpha.prices.returns import (
    compute_excess_returns,
    compute_open_to_open_return,
    first_entry_trade_date,
)
from pit_alpha.prices.stooq import parse_stooq_csv
from pit_alpha.prices.survivorship import analyze_survivorship
from pit_alpha.universe.frozen import classify_window
from pit_alpha.verify.xbrl_crosscheck import crosscheck_extraction_against_xbrl


def run_local_vertical_slice(
    fixtures_dir: Path,
    *,
    work_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute the full $0 offline vertical slice end-to-end on fixture filings."""
    pricing_cfg = load_pricing_config()
    models_cfg = load_models_config()
    budget_cfg = load_budget_config()
    universe_cfg = load_universe_config()
    schema = load_extraction_schema()

    fixture_payload = json.loads((fixtures_dir / "dataset.json").read_text(encoding="utf-8"))
    filings: list[dict[str, Any]] = fixture_payload["filings"]
    price_csvs: dict[str, str] = fixture_payload["stooq_csvs"]

    bars_by_ticker = {t: parse_stooq_csv(csv_txt, ticker=t) for t, csv_txt in price_csvs.items()}

    temp_ctx = tempfile.TemporaryDirectory() if work_dir is None else None
    root_out = work_dir if work_dir is not None else Path(temp_ctx.name)  # type: ignore[union-attr]

    try:
        ledger = SQLiteLedger(root_out / "llm_ledger.sqlite")
        guard = BudgetGuard(pricing_cfg, models_cfg, budget_cfg, ledger)

        batch_items: list[BatchRequestItem] = []
        raw_returns_by_accn: dict[str, float | None] = {}
        xbrl_match_count = 0
        xbrl_total_count = 0
        reid_by_tier: dict[MaskTier, list[ReIdPrediction]] = {"L0": [], "L1+L2": [], "L3": []}
        obs_31: list[SignalObservation] = []
        obs_g4: list[SignalObservation] = []

        # Compute forward returns first
        for f in filings:
            acc_parsed = parse_acceptance_datetime(f["acceptance_raw"])
            assert verify_against_index_accepted(f["acceptance_raw"], f["index_accepted"])
            ticker = str(f["ticker"])
            bars = bars_by_ticker[ticker]
            entry = first_entry_trade_date(acc_parsed.acceptance_utc, [b.trade_date for b in bars])
            ret_5d = compute_open_to_open_return(bars, entry, 5) if entry is not None else None
            raw_returns_by_accn[str(f["accession_number"])] = ret_5d

        excess_by_accn = compute_excess_returns(raw_returns_by_accn)
        surv = analyze_survivorship(list(raw_returns_by_accn.values()))

        # Process each filing across L0, L1+L2, L3
        for idx, f in enumerate(filings):
            accn = str(f["accession_number"])
            cik = str(f["cik"])
            ticker = str(f["ticker"])
            company = str(f["company_name"])
            form = str(f["form"])
            acc_parsed = parse_acceptance_datetime(f["acceptance_raw"])
            window = classify_window(acc_parsed.acceptance_date, universe_cfg)
            month_bucket = acc_parsed.acceptance_date.strftime("%Y-%m")
            ref_fy = int(str(f["report_date"])[:4])

            sections = extract_sections(f["html"], form)
            assert sections.mda_text, f"Empty MD&A for {accn}"
            xbrl = extract_canonical_metrics(f["companyfacts"], accn)

            for tier in ("L0", "L1+L2", "L3"):
                masked = mask_filing_text(
                    sections.mda_text + "\n\n" + sections.risk_factors_text,
                    cik=cik,
                    company_name=company,
                    former_names=f.get("former_names", []),
                    tickers=[ticker],
                    reference_fiscal_year=ref_fy,
                    tier=tier,
                    salt="vertical-slice-salt",
                )
                prompt = build_extraction_prompt(
                    schema=schema,
                    filing_text=masked.text,
                    form=form,
                    condition=tier,
                )
                if tier in ("L0", "L3"):
                    batch_items.append(
                        BatchRequestItem(
                            custom_id=f"{accn}_{tier}",
                            model="gemini-3.1-flash-lite",
                            condition=tier,
                            form=form,
                            accession_number=accn,
                            prompt=prompt,
                            estimated_input_tokens=estimate_tokens(prompt),
                        )
                    )

                # Mocked LLM response (0 live API calls, $0.00 live spend)
                scale = masked.scale_factor
                base_tone = float(f["true_tone"])
                # Slight unblinded PRE boost to simulate testable leakage signal
                tone_31 = float(
                    np.clip(
                        base_tone + (0.15 if (window == "PRE" and tier == "L0") else 0.0),
                        -1.0,
                        1.0,
                    )
                )
                mock_payload = json.dumps(
                    {
                        "revenue": (xbrl.revenue * scale) if xbrl.revenue is not None else None,
                        "operating_income": (
                            (xbrl.operating_income * scale)
                            if xbrl.operating_income is not None
                            else None
                        ),
                        "cash_and_equivalents": (
                            (xbrl.cash_and_equivalents * scale)
                            if xbrl.cash_and_equivalents is not None
                            else None
                        ),
                        "total_debt": (
                            (xbrl.total_debt * scale) if xbrl.total_debt is not None else None
                        ),
                        "guidance_direction": f["guidance_direction"],
                        "liquidity_concern": False,
                        "going_concern": False,
                        "forward_tone": tone_31,
                    }
                )
                parsed = parse_extraction_json(mock_payload)
                checks = crosscheck_extraction_against_xbrl(parsed, xbrl, scale_factor=scale)
                for chk in checks:
                    if chk.matched is not None:
                        xbrl_total_count += 1
                        if chk.matched:
                            xbrl_match_count += 1

                # Mocked re-ID ladder: L0=100%, L1+L2=15%, L3=5% (<= 10% gate)
                if tier == "L0":
                    g_tick, g_comp = ticker, company
                elif tier == "L1+L2" and idx < 3:
                    g_tick, g_comp = ticker, company
                elif tier == "L3" and idx == 0:
                    g_tick, g_comp = ticker, company
                else:
                    g_tick, g_comp = "UNKN", "Unknown Corp"

                reid_by_tier[tier].append(
                    ReIdPrediction(
                        accession_number=accn,
                        tier=tier,
                        true_ticker=ticker,
                        true_company=company,
                        guessed_ticker=g_tick,
                        guessed_company=g_comp,
                    )
                )

                ex_ret = excess_by_accn[accn]
                if tier in ("L0", "L3") and ex_ret is not None:
                    obs_31.append(
                        SignalObservation(
                            firm_id=cik,
                            month_bucket=month_bucket,
                            window=window,
                            condition=tier,
                            forward_tone=tone_31,
                            forward_excess_return=ex_ret,
                        )
                    )
                    tone_g4 = float(np.clip(base_tone + (0.10 if tier == "L0" else 0.0), -1.0, 1.0))
                    obs_g4.append(
                        SignalObservation(
                            firm_id=cik,
                            month_bucket=month_bucket,
                            window=window,
                            condition=tier,
                            forward_tone=tone_g4,
                            forward_excess_return=ex_ret,
                        )
                    )

        # Dry-run Batch JSONL chunking & BudgetGuard pre-submit projection
        chunk_paths = write_batch_jsonl_chunks(
            batch_items,
            out_dir=root_out / "batches",
            models_cfg=models_cfg,
            max_input_tokens=budget_cfg.gemini.max_batch_chunk_input_tokens,
        )
        projection = guard.estimate_and_check_batch(
            model="gemini-3.1-flash-lite",
            purpose="bulk",
            n_requests=len(batch_items),
            mean_input_tokens=max(b.estimated_input_tokens for b in batch_items),
            pilot_p95_output_tokens=1000,
            at_utc=datetime(2026, 12, 18, 12, 0, tzinfo=UTC),
        )

        # Audit stats: Temporal DiD (3.1-flash-lite) + Gemini 4 Masking-Gap (4-hydrogen)
        did_31 = compute_temporal_did(
            "gemini-3.1-flash-lite",
            obs_31,
            models_cfg,
            min_bucket_size=3,
            n_resamples=200,
            seed=42,
        )
        g4_gap = compute_masking_gap(
            "gemini-4-hydrogen",
            obs_g4,
            models_cfg,
            min_bucket_size=3,
            n_resamples=200,
            seed=42,
        )
        ladder = evaluate_masking_ladder(
            reid_by_tier,
            {"L0": 1.0, "L1+L2": 1.0, "L3": 1.0},
            l3_max_reid_gate=budget_cfg.gemini.reid_top1_max_gate,
        )

        # Backtest parity across NumPy, pandas, Polars
        rng = np.random.default_rng(123)
        bt_signals = rng.uniform(-1.0, 1.0, size=(40, 5))
        bt_signals[rng.random(size=(40, 5)) < 0.6] = np.nan
        bt_returns = rng.normal(0.0005, 0.012, size=(40, 5))
        bt_cfg = BacktestConfig(holding_days=5, cost_bps=10.0, quantile=0.20, n_trials=12)

        res_np = run_backtest(bt_signals, bt_returns, bt_cfg, backend="numpy")
        res_pd = run_backtest(bt_signals, bt_returns, bt_cfg, backend="pandas")
        res_pl = run_backtest(bt_signals, bt_returns, bt_cfg, backend="polars")
        max_parity_err = float(
            max(
                np.max(np.abs(res_np.net_returns - res_pd.net_returns)),
                np.max(np.abs(res_np.net_returns - res_pl.net_returns)),
            )
        )
        bench_rows = benchmark_backends(
            bt_signals,
            bt_returns,
            holding_days_grid=(5, 21),
            cost_bps_grid=(5.0, 10.0),
        )

        site_json = export_site_payload(
            out_path=root_out / "site_summary.json",
            temporal_did=[did_31],
            masking_gap=[g4_gap],
            masking_ladder=ladder,
            backtest_bench=bench_rows,
        )

        return {
            "n_filings": len(filings),
            "batch_chunks_written": len(chunk_paths),
            "projected_batch_usd": projection.projected_usd,
            "gemini_live_spend_usd": ledger.summary().live_spent_usd,
            "xbrl_match_rate": xbrl_match_count / max(1, xbrl_total_count),
            "missing_return_share": surv.missing_share,
            "l3_top1_reid": ladder.tiers["L3"].top1_reid_accuracy,
            "reid_source": "synthetic_fixture_only",
            "l3_gate_passed": ladder.l3_gate_passed,
            "did_delta_ic": did_31.delta_ic,
            "g4_masking_gap": g4_gap.masking_gap,
            "max_backend_parity_err": max_parity_err,
            "site_json_exists": site_json.exists(),
        }
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()
