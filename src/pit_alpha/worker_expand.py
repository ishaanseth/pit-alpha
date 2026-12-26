"""Remote GCP Spot VM expansion worker: live models.list(), multi-model Batch, and v2.0 stats."""

from __future__ import annotations

import json
import re
import sqlite3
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
    load_budget_config,
    load_extraction_schema,
    load_models_config,
    load_pricing_config,
    repo_root,
)
from pit_alpha.edgar.xbrl import AsFiledXbrlMetrics
from pit_alpha.extract.parse import parse_extraction_json
from pit_alpha.extract.schema import FilingExtraction
from pit_alpha.llm.batch import (
    BatchRequestItem,
    estimate_tokens,
    submit_and_collect_model_batches,
)
from pit_alpha.llm.guard import BudgetGuard
from pit_alpha.llm.ledger import SQLiteLedger
from pit_alpha.llm.pricing import resolve_effective_rates
from pit_alpha.llm.prompts import build_extraction_prompt, build_reid_prompt
from pit_alpha.masking.l4_abstract import (
    L4Dossier,
    l4_extraction_prompt,
    render_l4_dossier_text,
    score_l4_ratio_fidelity,
)
from pit_alpha.pilot_runner import _parse_reid_response
from pit_alpha.prices.fetch import fetch_daily_bars
from pit_alpha.prices.returns import (
    compute_excess_returns,
    compute_open_to_open_return,
    first_entry_trade_date,
)
from pit_alpha.prices.survivorship import analyze_survivorship
from pit_alpha.store.local import write_parquet_records
from pit_alpha.verify.xbrl_crosscheck import crosscheck_extraction_against_xbrl
from pit_alpha.worker_main import GcsCheckpointer, _load_bq_free_jobs, _log

AUTO_ALLOC_CEILING_USD = 38.00


def _slug(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _firm_clustered_rate_ci(
    firm_hits: dict[str, tuple[int, int]],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute firm-clustered 95% bootstrap CI for a ratio/accuracy/F1-like hit rate."""
    firms = sorted(firm_hits.keys())
    if not firms:
        return {"estimate": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_firms": 0}
    nums = np.array([firm_hits[f][0] for f in firms], dtype=np.float64)
    dens = np.array([firm_hits[f][1] for f in firms], dtype=np.float64)
    total_den = float(np.sum(dens))
    est = float(np.sum(nums) / total_den) if total_den > 0 else 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(firms), size=(n_resamples, len(firms)))
    b_num = nums[idx].sum(axis=1)
    b_den = dens[idx].sum(axis=1)
    valid = b_den > 0
    vals = np.where(valid, b_num / np.where(valid, b_den, 1.0), 0.0)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {
        "estimate": round(est, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "n_firms": len(firms),
    }


def _firm_clustered_f1_ci(
    firm_counts: dict[str, tuple[int, int, int]],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute firm-clustered 95% bootstrap CI for micro-F1 from (tp, fp, fn) per firm."""
    firms = sorted(firm_counts.keys())
    if not firms:
        return {"estimate": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_firms": 0}
    tps = np.array([firm_counts[f][0] for f in firms], dtype=np.float64)
    fps = np.array([firm_counts[f][1] for f in firms], dtype=np.float64)
    fns = np.array([firm_counts[f][2] for f in firms], dtype=np.float64)

    def _f1(tp: Any, fp: Any, fn: Any) -> Any:
        denom = 2.0 * tp + fp + fn
        return np.where(denom > 0, (2.0 * tp) / np.where(denom > 0, denom, 1.0), 0.0)

    est = float(_f1(np.sum(tps), np.sum(fps), np.sum(fns)))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(firms), size=(n_resamples, len(firms)))
    vals = _f1(tps[idx].sum(axis=1), fps[idx].sum(axis=1), fns[idx].sum(axis=1))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {
        "estimate": round(est, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "n_firms": len(firms),
    }


def _discover_live_models(genai_raw: Any) -> dict[str, Any]:
    """Query live Gemini API models.list() ($0) and inspect available 3.x / 4 / Helium models."""
    all_gen_models: list[dict[str, Any]] = []
    for m in genai_raw.models.list():
        raw_name = str(getattr(m, "name", "") or "")
        model_id = raw_name.replace("models/", "")
        actions = list(
            getattr(m, "supported_actions", None)
            or getattr(m, "supported_generation_methods", None)
            or []
        )
        supports_gen = (not actions) or ("generateContent" in actions)
        if not supports_gen:
            continue
        if any(
            k in model_id.lower()
            for k in ("gemini-3", "gemini-4", "helium", "hydrogen", "neon", "carbon", "argon")
        ):
            all_gen_models.append(
                {
                    "id": model_id,
                    "display_name": str(getattr(m, "display_name", "") or ""),
                    "input_token_limit": getattr(m, "input_token_limit", None),
                    "output_token_limit": getattr(m, "output_token_limit", None),
                }
            )
    ids = sorted({x["id"] for x in all_gen_models})
    targets = [
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.6-flash",
        "gemini-3.7-flash",
        "gemini-3.8-flash",
        "gemini-helium",
        "gemini-4-helium",
        "gemini-4-hydrogen",
        "gemini-4-neon",
        "gemini-4-carbon",
        "gemini-4-argon",
    ]
    target_status = {t: (t in ids) for t in targets}
    helium_matches = [i for i in ids if "helium" in i.lower()]
    return {
        "queried_utc": datetime.now(UTC).isoformat(),
        "discovered_gemini_3x_4_ids": ids,
        "discovered_details": all_gen_models,
        "target_availability": target_status,
        "helium_matches": helium_matches,
    }


def _compute_pareto_flags(rows: list[dict[str, Any]], cost_key: str, score_key: str) -> set[str]:
    """Return set of model IDs on the 2D Cost-Quality Pareto frontier (min cost, max score)."""
    pts = [
        (str(r["model"]), float(r[cost_key]), float(r[score_key]))
        for r in rows
        if r.get(cost_key) is not None and r.get(score_key) is not None and float(r[cost_key]) > 0
    ]
    pts.sort(key=lambda x: (x[1], -x[2]))
    frontier: set[str] = set()
    best_score = -1.0
    for mid, _cost, score in pts:
        if score > best_score + 1e-9:
            frontier.add(mid)
            best_score = score
    return frontier


def run_remote_expansion() -> None:
    """Execute Part 1 multi-model discovery, Batch expansion, and v2.0 stats on GCP Spot VM."""
    root = repo_root()
    data_dir = root / "data"
    site_dir = root / "site"
    data_dir.mkdir(parents=True, exist_ok=True)

    pricing_cfg = load_pricing_config()
    models_cfg = load_models_config()
    budget_cfg = load_budget_config()
    schema = load_extraction_schema()

    ckpt_gcs = GcsCheckpointer(budget_cfg, data_dir)
    ckpt_gcs.check_locks()
    ckpt_gcs.sync_down_all()

    ledger_path = data_dir / "llm_ledger.sqlite"
    ledger = SQLiteLedger(ledger_path)
    guard = BudgetGuard(pricing_cfg, models_cfg, budget_cfg, ledger)

    from google import genai  # type: ignore[import-untyped]

    from pit_alpha.llm.client import load_secret_in_memory

    api_key = load_secret_in_memory("mutantbench-gemini-api-key")
    genai_raw = genai.Client(api_key=api_key)

    # 1. Live models.list() discovery ($0)
    ckpt_gcs.write_status(
        "expand_model_discovery",
        {"spent_usd": round(ledger.summary().spent_usd, 4)},
    )
    discovery = _discover_live_models(genai_raw)
    _log(f"Live models.list() discovered: {discovery['discovered_gemini_3x_4_ids']}")

    # Register any preview/versioned Helium ID dynamically if bare gemini-helium is absent
    discovered_ids = set(discovery["discovered_gemini_3x_4_ids"])
    helium_id: str | None = None
    for cand in ("gemini-helium", "gemini-4-helium"):
        if cand in discovered_ids:
            helium_id = cand
            break
    if helium_id is None and discovery["helium_matches"]:
        # Prefer non-tts/non-image text model
        text_he = [
            m
            for m in discovery["helium_matches"]
            if not any(x in m.lower() for x in ("image", "tts", "audio", "embedding", "live"))
        ]
        if text_he:
            chosen_he = str(text_he[0])
            helium_id = chosen_he
            models_cfg.allowlist[chosen_he] = models_cfg.allowlist["gemini-helium"]
            pricing_cfg.models[chosen_he] = pricing_cfg.models["gemini-helium"]

    # Determine full ordered list of live target models to include in the study
    existing_models = [
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-4-hydrogen",
        "gemini-4-neon",
    ]
    new_candidates: list[str] = []
    for cand in (
        helium_id,
        "gemini-3.8-flash",
        "gemini-3.7-flash",
        "gemini-3.6-flash",
        "gemini-4-carbon",
    ):
        if cand and cand in discovered_ids and cand not in existing_models:
            if cand not in new_candidates:
                new_candidates.append(cand)
    all_study_models = existing_models + new_candidates
    _log(f"Active study models ({len(all_study_models)}): {all_study_models}")

    # Load cached corpus & L4 dossiers from GCS state (ZERO re-ingestion / ZERO re-anonymization)
    audit_dir = data_dir / "audit"
    batches_dir = data_dir / "batches"
    job_state_path = batches_dir / "active_batch_jobs.json"
    audit_pool: list[dict[str, Any]] = json.loads(
        (audit_dir / "audit_pool.json").read_text(encoding="utf-8")
    )
    gold_pool: list[dict[str, Any]] = json.loads(
        (audit_dir / "gold_60.json").read_text(encoding="utf-8")
    )
    l4_rows = _load_jsonl(batches_dir / "results_l4_anon.jsonl")
    l4_text_by_accn: dict[str, str] = {}
    l4_dossier_objs: dict[str, L4Dossier] = {}
    for row in l4_rows:
        if row.get("error"):
            continue
        accn = str(row["key"]).split("::")[1]
        try:
            raw = str(row["text"]).strip()
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            d_obj = L4Dossier.model_validate(json.loads(raw))
            l4_dossier_objs[accn] = d_obj
            l4_text_by_accn[accn] = render_l4_dossier_text(d_obj)
        except Exception:
            continue

    active_audit = [f for f in audit_pool if str(f["accession_number"]) in l4_text_by_accn]
    valid_gold = [f for f in gold_pool if str(f["accession_number"]) in l4_text_by_accn]
    gold_accns = {str(f["accession_number"]) for f in valid_gold}
    mg_pre = [
        f
        for f in active_audit
        if f["window"] == "PRE" and str(f["accession_number"]) not in gold_accns
    ][:30]
    mg_post = [
        f
        for f in active_audit
        if f["window"] == "POST" and str(f["accession_number"]) not in gold_accns
    ][:30]
    mg_incremental = mg_pre + mg_post
    reid_200_filings = active_audit[: min(200, len(active_audit))]
    reid_200_accns = {str(f["accession_number"]) for f in reid_200_filings}

    all_by_accn: dict[str, dict[str, Any]] = {}
    for f in active_audit + valid_gold:
        all_by_accn[str(f["accession_number"])] = f

    def _ckpt_cb() -> None:
        ckpt_gcs.check_locks()
        ckpt_gcs.sync_up_paths(["llm_ledger.sqlite", "batches/active_batch_jobs.json"])

    def _make_l0_l4_items(
        filings: list[dict[str, Any]],
        model: str,
        prefix: str,
    ) -> list[BatchRequestItem]:
        out: list[BatchRequestItem] = []
        for f in filings:
            accn = str(f["accession_number"])
            for cond in ("L0", "L4"):
                if cond == "L0":
                    prompt = build_extraction_prompt(
                        schema=schema,
                        filing_text=str(f["sliced_text"]),
                        form=str(f["form"]),
                        condition="L0",
                    )
                else:
                    prompt = l4_extraction_prompt(
                        schema=schema,
                        dossier_text=l4_text_by_accn[accn],
                        form=str(f["form"]),
                    )
                out.append(
                    BatchRequestItem(
                        custom_id=f"{prefix}::{accn}::{cond}",
                        model=model,
                        condition=cond,
                        form=str(f["form"]),
                        accession_number=accn,
                        prompt=prompt,
                        estimated_input_tokens=estimate_tokens(prompt),
                    )
                )
        return out

    def _make_l4_reid_items(
        filings: list[dict[str, Any]], model: str, prefix: str
    ) -> list[BatchRequestItem]:
        return [
            BatchRequestItem(
                custom_id=f"{prefix}::{f['accession_number']}::L4",
                model=model,
                condition="L4",
                form=str(f["form"]),
                accession_number=str(f["accession_number"]),
                prompt=build_reid_prompt(
                    masked_text=l4_text_by_accn[str(f["accession_number"])],
                    tier="L4",
                ),
                estimated_input_tokens=estimate_tokens(l4_text_by_accn[str(f["accession_number"])])
                + 100,
            )
            for f in filings
        ]

    def _estimate_items_cost(
        items: list[BatchRequestItem], model: str, p95_out: int, output_jsonl: Path
    ) -> float:
        done_keys = {str(r.get("key", "")) for r in _load_jsonl(output_jsonl) if not r.get("error")}
        rem = [it for it in items if it.custom_id not in done_keys]
        if not rem:
            return 0.0
        rates = resolve_effective_rates(pricing_cfg, model, "batch")
        in_tok = sum(it.estimated_input_tokens for it in rem)
        out_tok = len(rem) * int(p95_out * budget_cfg.gemini.pilot_output_safety_factor)
        return (in_tok / 1_000_000.0) * rates.input_per_million + (
            out_tok / 1_000_000.0
        ) * rates.output_per_million

    # 2. Automated Dry-Run Cost Table & Tier A / B / C Execution
    dry_run_table: list[dict[str, Any]] = []

    def _run_batch_if_budget(
        *,
        tier: str,
        model: str,
        items: list[BatchRequestItem],
        purpose: str,
        task: str,
        output_jsonl: Path,
        p95_out: int,
    ) -> bool:
        est_usd = _estimate_items_cost(items, model, p95_out, output_jsonl)
        cur_spent = ledger.summary().spent_usd
        entry = {
            "tier": tier,
            "model": model,
            "purpose": purpose,
            "n_requests": len(items),
            "projected_usd": round(est_usd, 4),
            "spent_before_usd": round(cur_spent, 4),
            "executed": False,
            "skip_reason": None,
        }
        if est_usd == 0.0:
            entry["executed"] = True
            entry["skip_reason"] = "cached"
            dry_run_table.append(entry)
            return True
        if cur_spent + est_usd > AUTO_ALLOC_CEILING_USD:
            entry["skip_reason"] = (
                f"projected {cur_spent + est_usd:.2f} > auto ceiling {AUTO_ALLOC_CEILING_USD:.2f}"
            )
            dry_run_table.append(entry)
            _log(f"Skipping {tier}/{model}/{purpose}: {entry['skip_reason']}")
            return False
        entry["executed"] = True
        dry_run_table.append(entry)
        _log(f"Submitting {tier}/{model}/{purpose}: n={len(items)} est=${est_usd:.3f}")
        submit_and_collect_model_batches(
            items=items,
            model=model,
            purpose=purpose,  # type: ignore[arg-type]
            task=task,  # type: ignore[arg-type]
            work_dir=batches_dir / "chunks",
            output_jsonl=output_jsonl,
            guard=guard,
            genai_client=genai_raw,
            pilot_p95_output_tokens=p95_out,
            job_state_path=job_state_path,
            on_checkpoint=_ckpt_cb,
        )
        ckpt_gcs.sync_up_paths(["llm_ledger.sqlite", f"batches/{output_jsonl.name}"])
        return True

    # ---- TIER A: Gold (n=42, L0+L4) + L4 Re-ID (n=200) across ALL missing live models ----
    ckpt_gcs.write_status(
        "expand_tier_a_gold_reid",
        {"models": all_study_models, "spent_usd": round(ledger.summary().spent_usd, 4)},
    )
    tier_a_tasks: list[tuple[str, list[BatchRequestItem], str, str, Path, int]] = []
    # Re-ID for 3.5-flash-lite & 4-neon (Gold already cached!)
    tier_a_tasks.append(
        (
            "gemini-3.5-flash-lite",
            _make_l4_reid_items(reid_200_filings, "gemini-3.5-flash-lite", "reid35"),
            "reid_batch",
            "reid",
            batches_dir / "results_35_l4reid.jsonl",
            400,
        )
    )
    tier_a_tasks.append(
        (
            "gemini-4-neon",
            _make_l4_reid_items(reid_200_filings, "gemini-4-neon", "reid_neon"),
            "reid_batch",
            "reid",
            batches_dir / "results_neon_l4reid.jsonl",
            500,
        )
    )
    for m in new_candidates:
        sl = _slug(m)
        tier_a_tasks.append(
            (
                m,
                _make_l0_l4_items(valid_gold, m, f"gold_{sl}"),
                "gold",
                "extraction",
                batches_dir / f"results_{sl}_gold.jsonl",
                1000,
            )
        )
        tier_a_tasks.append(
            (
                m,
                _make_l4_reid_items(reid_200_filings, m, f"reid_{sl}"),
                "reid_batch",
                "reid",
                batches_dir / f"results_{sl}_l4reid.jsonl",
                500,
            )
        )

    # Group Tier A by model so models run in parallel while chunks stay sequential per model
    tier_a_by_model: dict[str, list[tuple[Any, ...]]] = {}
    for t in tier_a_tasks:
        tier_a_by_model.setdefault(t[0], []).append(t)

    def _run_model_queue(queue: list[tuple[Any, ...]], tier_label: str) -> None:
        for m, items, purpose, task, out_p, p95 in queue:
            _run_batch_if_budget(
                tier=tier_label,
                model=m,
                items=items,
                purpose=purpose,
                task=task,
                output_jsonl=out_p,
                p95_out=p95,
            )

    with ThreadPoolExecutor(max_workers=max(1, len(tier_a_by_model))) as pool:
        futs = [pool.submit(_run_model_queue, q, "Tier_A") for q in tier_a_by_model.values()]
        for fut in as_completed(futs):
            fut.result()

    # ---- TIER B: Exploratory Masking-Gap (60 incremental paired = 102 total w/ Gold) ----
    ckpt_gcs.write_status(
        "expand_tier_b_masking_gap",
        {"spent_usd": round(ledger.summary().spent_usd, 4)},
    )
    mg_priority = [
        m
        for m in (
            helium_id,
            "gemini-4-neon",
            "gemini-4-carbon",
            "gemini-3.8-flash",
            "gemini-3.7-flash",
            "gemini-3.6-flash",
        )
        if m and m in all_study_models
    ]
    # Run Tier B sequentially in priority order so budget ceiling is respected strictly
    for m in mg_priority:
        sl = _slug(m)
        items = _make_l0_l4_items(mg_incremental, m, f"mg_{sl}")
        _run_batch_if_budget(
            tier="Tier_B",
            model=m,
            items=items,
            purpose="masking_gap",
            task="extraction",
            output_jsonl=batches_dir / f"results_{sl}_mg.jsonl",
            p95_out=1000,
        )

    # ---- TIER C: Full Temporal DiD (1,502 filings L0+L4) if budget allows <= $38.00 ----
    ckpt_gcs.write_status(
        "expand_tier_c_did",
        {"spent_usd": round(ledger.summary().spent_usd, 4)},
    )
    did_candidates = [
        m
        for m in ("gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.7-flash", helium_id)
        if m and m in all_study_models and models_cfg.allowlist[m].did_eligible
    ]
    tier_c_completed: list[str] = []
    for m in did_candidates:
        sl = _slug(m)
        items = _make_l0_l4_items(active_audit, m, f"audit_{sl}")
        ok = _run_batch_if_budget(
            tier="Tier_C",
            model=m,
            items=items,
            purpose="bulk",
            task="extraction",
            output_jsonl=batches_dir / f"results_{sl}_audit.jsonl",
            p95_out=950,
        )
        if ok:
            tier_c_completed.append(m)

    # 3. Complete Statistical Recomputation & 0.5043 L4 Gold F1 Bug Fix
    ckpt_gcs.write_status(
        "expand_stats_recompute",
        {"spent_usd": round(ledger.summary().spent_usd, 4)},
    )
    prices_dir = data_dir / "prices"
    tickers = sorted({str(f["ticker"]) for f in all_by_accn.values() if f.get("ticker")})
    bars_by_ticker: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs_p = {
            pool.submit(
                fetch_daily_bars, t, cache_dir=prices_dir, skip_stooq=True, throttle_sec=0.05
            ): t
            for t in tickers
        }
        for fut in as_completed(futs_p):
            bars_by_ticker[futs_p[fut]] = fut.result().bars

    raw_21d: dict[str, float | None] = {}
    entry_dates: dict[str, date | None] = {}
    for accn, f in all_by_accn.items():
        bars = bars_by_ticker.get(str(f["ticker"]), [])
        acc_utc = datetime.fromisoformat(str(f["acceptance_utc"]))
        ed = first_entry_trade_date(acc_utc, [b.trade_date for b in bars])
        entry_dates[accn] = ed
        raw_21d[accn] = compute_open_to_open_return(bars, ed, 21) if ed else None

    ex_21d = compute_excess_returns(raw_21d)
    surv_21d = analyze_survivorship([raw_21d[str(f["accession_number"])] for f in active_audit])

    def _parse_rows_by_accn_cond(
        paths: list[Path],
        allowed_prefixes: set[str] | None = None,
    ) -> dict[tuple[str, str], FilingExtraction]:
        out: dict[tuple[str, str], FilingExtraction] = {}
        for p in paths:
            for r in _load_jsonl(p):
                if r.get("error"):
                    continue
                parts = str(r.get("key", "")).split("::")
                if len(parts) != 3:
                    continue
                pref, accn, cond = parts
                if allowed_prefixes is not None and pref not in allowed_prefixes:
                    continue
                try:
                    out[(accn, cond)] = parse_extraction_json(str(r.get("text", "")))
                except Exception:
                    continue
        return out

    # Shared upstream L4 dossier ratio ceiling on the exact 42 gold filings
    upstream_counts: dict[str, dict[str, int]] = {}
    for accn in sorted(gold_accns):
        f = all_by_accn[accn]
        fb = "10-K" if str(f["form"]).startswith("10-K") else "10-Q"
        xd = f["xbrl"]
        xbrl = AsFiledXbrlMetrics(
            accession_number=accn,
            revenue=xd["revenue"],
            operating_income=xd["operating_income"],
            cash_and_equivalents=xd["cash_and_equivalents"],
            total_debt=xd["total_debt"],
        )
        for rchk in score_l4_ratio_fidelity(l4_dossier_objs[accn], xbrl):
            if rchk.matched is None:
                continue
            for fb_k in ("overall", fb):
                slot = upstream_counts.setdefault(fb_k, {"tp": 0, "fp": 0, "fn": 0})
                if rchk.matched:
                    slot["tp"] += 1
                elif rchk.xbrl_ratio is not None and rchk.l4_ratio is None:
                    slot["fn"] += 1
                elif rchk.xbrl_ratio is None and rchk.l4_ratio is not None:
                    slot["fp"] += 1
                else:
                    slot["fp"] += 1
                    slot["fn"] += 1
    l4_upstream_ceiling: dict[str, float] = {}
    for fb_k in ("overall", "10-K", "10-Q"):
        s = upstream_counts.get(fb_k, {"tp": 0, "fp": 0, "fn": 0})
        denom = 2 * s["tp"] + s["fp"] + s["fn"]
        l4_upstream_ceiling[fb_k] = round((2 * s["tp"]) / denom if denom > 0 else 0.0, 4)

    def _score_gold_model(
        parsed: dict[tuple[str, str], FilingExtraction],
    ) -> dict[str, Any]:
        """Compute strictly-gold (n=42) L0 XBRL F1 AND true per-model L4 Signal Fidelity F1."""
        l0_firm: dict[str, dict[str, list[int]]] = {"overall": {}, "10-K": {}, "10-Q": {}}
        l4_firm: dict[str, dict[str, list[int]]] = {"overall": {}, "10-K": {}, "10-Q": {}}
        l0_tones: list[float] = []
        l4_tones: list[float] = []
        null_ok = 0
        null_tot = 0

        for accn in sorted(gold_accns):
            f = all_by_accn[accn]
            firm = str(f["cik"])
            fb = "10-K" if str(f["form"]).startswith("10-K") else "10-Q"
            xd = f["xbrl"]
            xbrl = AsFiledXbrlMetrics(
                accession_number=accn,
                revenue=xd["revenue"],
                operating_income=xd["operating_income"],
                cash_and_equivalents=xd["cash_and_equivalents"],
                total_debt=xd["total_debt"],
            )
            e0 = parsed.get((accn, "L0"))
            e4 = parsed.get((accn, "L4"))
            if e0 is not None:
                for chk in crosscheck_extraction_against_xbrl(e0, xbrl, rel_tol=0.02):
                    if chk.matched is None:
                        continue
                    for fb_k in ("overall", fb):
                        c = l0_firm[fb_k].setdefault(firm, [0, 0, 0])
                        if chk.matched:
                            c[0] += 1
                        elif chk.expected is not None and chk.extracted_unscaled is None:
                            c[2] += 1
                        elif chk.expected is None and chk.extracted_unscaled is not None:
                            c[1] += 1
                        else:
                            c[1] += 1
                            c[2] += 1

            if e4 is not None and accn in l4_dossier_objs:
                dos = l4_dossier_objs[accn]
                # Null-redaction discipline on the 4 redacted dollar fields
                for val in (
                    e4.revenue,
                    e4.operating_income,
                    e4.cash_and_equivalents,
                    e4.total_debt,
                ):
                    null_tot += 1
                    if val is None:
                        null_ok += 1

                # Per-model L4 signal extraction checks (4 signals per filing)
                checks_l4 = [
                    e4.guidance_direction == dos.guidance_direction,
                    bool(e4.liquidity_concern) == bool(dos.liquidity_concern),
                    bool(e4.going_concern) == bool(dos.going_concern),
                ]
                if e0 is not None:
                    l0_tones.append(float(e0.forward_tone))
                    l4_tones.append(float(e4.forward_tone))
                    same_dir = (e4.forward_tone * e0.forward_tone > 0) or (
                        abs(e4.forward_tone - e0.forward_tone) <= 0.30
                    )
                    checks_l4.append(same_dir)
                for ok in checks_l4:
                    for fb_k in ("overall", fb):
                        c = l4_firm[fb_k].setdefault(firm, [0, 0, 0])
                        if ok:
                            c[0] += 1
                        else:
                            c[1] += 1
                            c[2] += 1

        l0_ci = _firm_clustered_f1_ci(
            {k: (v[0], v[1], v[2]) for k, v in l0_firm["overall"].items()}
        )
        l4_ci = _firm_clustered_f1_ci(
            {k: (v[0], v[1], v[2]) for k, v in l4_firm["overall"].items()}
        )

        def _f1_bucket(d: dict[str, list[int]]) -> float:
            tp = sum(v[0] for v in d.values())
            fp = sum(v[1] for v in d.values())
            fn = sum(v[2] for v in d.values())
            return round((2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0, 4)

        tone_corr = (
            round(float(np.corrcoef(l0_tones, l4_tones)[0, 1]), 4)
            if len(l0_tones) >= 3 and np.std(l0_tones) > 0 and np.std(l4_tones) > 0
            else None
        )
        return {
            "n_gold_l0": sum(1 for a in gold_accns if (a, "L0") in parsed),
            "n_gold_l4": sum(1 for a in gold_accns if (a, "L4") in parsed),
            "l0_f1": l0_ci["estimate"],
            "l0_ci_low": l0_ci["ci_low"],
            "l0_ci_high": l0_ci["ci_high"],
            "l0_10k_f1": _f1_bucket(l0_firm["10-K"]),
            "l0_10q_f1": _f1_bucket(l0_firm["10-Q"]),
            "l4_f1": l4_ci["estimate"],
            "l4_ci_low": l4_ci["ci_low"],
            "l4_ci_high": l4_ci["ci_high"],
            "l4_10k_f1": _f1_bucket(l4_firm["10-K"]),
            "l4_10q_f1": _f1_bucket(l4_firm["10-Q"]),
            "l0_l4_tone_corr": tone_corr,
            "l4_null_discipline": round(null_ok / null_tot, 4) if null_tot > 0 else None,
        }

    def _score_reid_model(path: Path, restrict_accns: set[str] | None = None) -> dict[str, Any]:
        preds: list[ReIdPrediction] = []
        firm_hits: dict[str, list[int]] = {}
        for r in _load_jsonl(path):
            if r.get("error"):
                continue
            parts = str(r.get("key", "")).split("::")
            if len(parts) != 3:
                continue
            _, accn, _ = parts
            if restrict_accns is not None and accn not in restrict_accns:
                continue
            f = all_by_accn.get(accn)
            if f is None:
                continue
            gt, gc = _parse_reid_response(str(r.get("text", "")))
            p = ReIdPrediction(
                accession_number=accn,
                tier="L3",
                true_ticker=str(f["ticker"]),
                true_company=str(f["company_name"]),
                guessed_ticker=gt,
                guessed_company=gc,
            )
            preds.append(p)
            hit = 1 if evaluate_reid_accuracy([p]) > 0.5 else 0
            slot = firm_hits.setdefault(str(f["cik"]), [0, 0])
            slot[0] += hit
            slot[1] += 1
        ci = _firm_clustered_rate_ci({k: (v[0], v[1]) for k, v in firm_hits.items()})
        return {
            "n": len(preds),
            "top1_accuracy": ci["estimate"],
            "ci_low": ci["ci_low"],
            "ci_high": ci["ci_high"],
            "n_firms": ci["n_firms"],
        }

    def _obs_from_parsed(
        parsed: dict[tuple[str, str], FilingExtraction],
        accns: set[str],
    ) -> list[SignalObservation]:
        obs: list[SignalObservation] = []
        for accn in sorted(accns):
            ret = ex_21d.get(accn)
            f = all_by_accn.get(accn)
            if ret is None or f is None:
                continue
            acc_d = date.fromisoformat(str(f["acceptance_date"]))
            for cond in ("L0", "L4"):
                ext = parsed.get((accn, cond))
                if ext is not None:
                    obs.append(
                        SignalObservation(
                            firm_id=str(f["cik"]),
                            month_bucket=acc_d.strftime("%Y-%m"),
                            window=str(f["window"]),
                            condition=cond,
                            forward_tone=float(ext.forward_tone),
                            forward_excess_return=float(ret),
                            acceptance_date=acc_d,
                        )
                    )
        return obs

    # Realized Batch cost per 100 filings from SQLite ledger
    conn = sqlite3.connect(str(ledger_path))
    ledger_by_model: dict[str, dict[str, Any]] = {}
    for row in conn.execute(
        "SELECT model, mode, COUNT(*), SUM(cost_usd), SUM(prompt_tokens), "
        "SUM(candidates_tokens), SUM(thoughts_tokens) "
        "FROM llm_ledger GROUP BY model, mode"
    ):
        m_name, mode, cnt, cost, ptok, ctok, ttok = row
        slot = ledger_by_model.setdefault(
            m_name, {"batch_calls": 0, "batch_usd": 0.0, "live_calls": 0, "live_usd": 0.0}
        )
        if mode == "batch":
            slot["batch_calls"] += int(cnt)
            slot["batch_usd"] += float(cost)
        else:
            slot["live_calls"] += int(cnt)
            slot["live_usd"] += float(cost)
    conn.close()

    # Evaluate every study model uniformly
    leaderboard_models: list[dict[str, Any]] = []
    temporal_did_list: list[dict[str, Any]] = []
    masking_gap_list: list[dict[str, Any]] = []
    paired_102_accns = gold_accns | {str(f["accession_number"]) for f in mg_incremental}
    audit_accns = {str(f["accession_number"]) for f in active_audit}

    parsed_31_all: dict[tuple[str, str], FilingExtraction] = {}

    for m in all_study_models:
        sl = _slug(m)
        spec = models_cfg.allowlist[m]
        rates_batch = resolve_effective_rates(pricing_cfg, m, "batch")

        if m == "gemini-3.1-flash-lite":
            gold_parsed = _parse_rows_by_accn_cond(
                [batches_dir / "results_31_l0l4.jsonl"], {"gold31", "audit31"}
            )
            audit_parsed = _parse_rows_by_accn_cond(
                [batches_dir / "results_31_l0l4.jsonl"], {"audit31"}
            )
            parsed_31_all = audit_parsed
            reid_200 = _score_reid_model(batches_dir / "results_31_l4reid.jsonl", reid_200_accns)
            reid_full = _score_reid_model(batches_dir / "results_31_l4reid.jsonl", None)
        elif m == "gemini-3.5-flash-lite":
            gold_parsed = _parse_rows_by_accn_cond(
                [batches_dir / "results_35_l0l4.jsonl"], {"gold35", "audit35"}
            )
            audit_parsed = _parse_rows_by_accn_cond(
                [batches_dir / "results_35_l0l4.jsonl"], {"audit35"}
            )
            reid_200 = _score_reid_model(batches_dir / "results_35_l4reid.jsonl", reid_200_accns)
            reid_full = reid_200
        elif m == "gemini-4-hydrogen":
            gold_parsed = _parse_rows_by_accn_cond(
                [batches_dir / "results_h_l0l4.jsonl"], {"h_goldmg"}
            )
            audit_parsed = {}
            reid_200 = _score_reid_model(batches_dir / "results_h_l4reid.jsonl", reid_200_accns)
            reid_full = reid_200
        elif m == "gemini-4-neon":
            gold_parsed = _parse_rows_by_accn_cond(
                [batches_dir / "results_neon_gold.jsonl", batches_dir / "results_neon_mg.jsonl"],
                None,
            )
            audit_parsed = {}
            reid_200 = _score_reid_model(batches_dir / "results_neon_l4reid.jsonl", reid_200_accns)
            reid_full = reid_200
        else:
            gold_parsed = _parse_rows_by_accn_cond(
                [batches_dir / f"results_{sl}_gold.jsonl", batches_dir / f"results_{sl}_mg.jsonl"],
                None,
            )
            audit_p = batches_dir / f"results_{sl}_audit.jsonl"
            audit_parsed = _parse_rows_by_accn_cond([audit_p], None) if audit_p.is_file() else {}
            reid_200 = _score_reid_model(batches_dir / f"results_{sl}_l4reid.jsonl", reid_200_accns)
            reid_full = reid_200

        gold_metrics = _score_gold_model(gold_parsed)

        # Realized Batch cost per 100 filings (200 L0+L4 requests per 100 filings)
        lm = ledger_by_model.get(m, {"batch_calls": 0, "batch_usd": 0.0})
        if lm["batch_calls"] > 0:
            # Normalize per 100 L0+L4 filings using actual batch cost per call * 200,
            # or theoretical 8k L0 + 1k L4 + 900 out at batch rates for apples-to-apples Pareto
            realized_per_call = lm["batch_usd"] / lm["batch_calls"]
        else:
            realized_per_call = 0.0
        # Standard apples-to-apples Batch cost per 100 filings (8k L0 in + 1.1k L4 in + 1k out)
        cost_100_l0 = round(
            (100 * 8000 / 1e6) * rates_batch.input_per_million
            + (100 * 900 / 1e6) * rates_batch.output_per_million,
            4,
        )
        cost_100_l4 = round(
            (100 * 1100 / 1e6) * rates_batch.input_per_million
            + (100 * 700 / 1e6) * rates_batch.output_per_million,
            4,
        )
        cost_100_reid = round(
            (100 * 1200 / 1e6) * rates_batch.input_per_million
            + (100 * 400 / 1e6) * rates_batch.output_per_million,
            4,
        )

        # Temporal DiD if full audit exists
        did_entry: dict[str, Any] | None = None
        if audit_parsed and spec.did_eligible:
            obs_audit = _obs_from_parsed(audit_parsed, audit_accns)
            if obs_audit:
                did_res = compute_temporal_did(
                    m,
                    obs_audit,
                    models_cfg,
                    visible_cond="L0",
                    masked_cond="L4",
                    n_resamples=2000,
                    seed=42,
                )
                did_entry = asdict(did_res)
                temporal_did_list.append(did_entry)

        # Exploratory Masking-Gap if paired 102 filings exist
        mg_entry: dict[str, Any] | None = None
        if spec.masking_gap_eligible:
            obs_mg = _obs_from_parsed(gold_parsed, paired_102_accns)
            n_l0_mg = sum(1 for o in obs_mg if o.condition == "L0")
            n_l4_mg = sum(1 for o in obs_mg if o.condition == "L4")
            if n_l0_mg >= 30 and n_l4_mg >= 30:
                mg_res = compute_masking_gap(
                    m,
                    obs_mg,
                    models_cfg,
                    raw_cond="L0",
                    masked_cond="L4",
                    n_resamples=2000,
                    seed=42,
                )
                mg_dict = asdict(mg_res)
                mg_dict["label"] = (
                    "Exploratory Identity/Memorization Advantage Diagnostic "
                    "(L0 raw vs. L4 blinded, firm-clustered bootstrap CIs; "
                    "distinct from temporal DiD)"
                )
                mg_dict["ic_masked_l4"] = mg_dict.pop("ic_masked_l3")
                mg_entry = mg_dict
                masking_gap_list.append(mg_entry)

        leaderboard_models.append(
            {
                "model": m,
                "family": spec.family,
                "published_cutoff": spec.published_cutoff,
                "ga_date": spec.ga_date,
                "thinking_level": spec.thinking_level,
                "batch_in_per_1m": rates_batch.input_per_million,
                "batch_out_per_1m": rates_batch.output_per_million,
                "cost_per_100_l0_usd": cost_100_l0,
                "cost_per_100_l4_usd": cost_100_l4,
                "cost_per_100_reid_usd": cost_100_reid,
                "realized_batch_usd": round(lm["batch_usd"], 4),
                "realized_batch_calls": lm["batch_calls"],
                "realized_usd_per_100_calls": round(realized_per_call * 100.0, 4),
                **gold_metrics,
                "l4_reid_n200": reid_200["n"],
                "l4_reid_top1": reid_200["top1_accuracy"],
                "l4_reid_ci_low": reid_200["ci_low"],
                "l4_reid_ci_high": reid_200["ci_high"],
                "l4_reid_full_n": reid_full["n"],
                "l4_reid_full_top1": reid_full["top1_accuracy"],
                "has_temporal_did": did_entry is not None,
                "did_delta_ic": did_entry["delta_ic"] if did_entry else None,
                "did_ci_low": did_entry["bootstrap"]["ci_low"] if did_entry else None,
                "did_ci_high": did_entry["bootstrap"]["ci_high"] if did_entry else None,
                "did_p_value": did_entry["bootstrap"]["p_value"] if did_entry else None,
                "has_masking_gap": mg_entry is not None,
                "masking_gap": mg_entry["masking_gap"] if mg_entry else None,
                "mg_ci_low": mg_entry["bootstrap"]["ci_low"] if mg_entry else None,
                "mg_ci_high": mg_entry["bootstrap"]["ci_high"] if mg_entry else None,
                "mg_p_value": mg_entry["bootstrap"]["p_value"] if mg_entry else None,
            }
        )

    # Compute Pareto frontier flags (min cost_per_100_usd, max gold_f1)
    pareto_l0_ids = _compute_pareto_flags(leaderboard_models, "cost_per_100_l0_usd", "l0_f1")
    pareto_l4_ids = _compute_pareto_flags(leaderboard_models, "cost_per_100_l4_usd", "l4_f1")
    for row in leaderboard_models:
        row["pareto_l0"] = row["model"] in pareto_l0_ids
        row["pareto_l4"] = row["model"] in pareto_l4_ids

    # Truncation robustness & Backtest parity (re-verified on 3.1-flash-lite L4)
    trunc_high_ret: list[float] = []
    trunc_low_ret: list[float] = []
    for f in active_audit:
        accn = str(f["accession_number"])
        e0 = parsed_31_all.get((accn, "L0"))
        e4 = parsed_31_all.get((accn, "L4"))
        if e0 is not None and e4 is not None:
            ratio = float(f["retained_tokens"]) / max(1.0, float(f["original_tokens"]))
            diff = abs(float(e0.forward_tone) - float(e4.forward_tone))
            (trunc_high_ret if ratio >= 0.35 else trunc_low_ret).append(diff)

    all_dates = sorted({b.trade_date for bars in bars_by_ticker.values() for b in bars})
    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    bt_tickers = sorted(
        {str(f["ticker"]) for f in active_audit if bars_by_ticker.get(str(f["ticker"]))}
    )
    tick_to_idx = {t: j for j, t in enumerate(bt_tickers)}
    bt_ret = np.zeros((len(all_dates), len(bt_tickers)), dtype=np.float64)
    bt_sig = np.full((len(all_dates), len(bt_tickers)), np.nan, dtype=np.float64)
    for tick, j in tick_to_idx.items():
        bars = bars_by_ticker.get(tick, [])
        for k in range(len(bars) - 1):
            di = date_to_idx.get(bars[k].trade_date)
            if di is not None and bars[k].adjusted_open > 0:
                bt_ret[di, j] = (bars[k + 1].adjusted_open - bars[k].adjusted_open) / bars[
                    k
                ].adjusted_open
    for (accn, cond), ext in parsed_31_all.items():
        if cond == "L4":
            f = all_by_accn.get(accn)
            ed = entry_dates.get(accn)
            if f and ed:
                di = date_to_idx.get(ed)
                ji = tick_to_idx.get(str(f["ticker"]))
                if di is not None and ji is not None:
                    bt_sig[di, ji] = float(ext.forward_tone)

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

    # Load updated llm_ledger to BigQuery via FREE Load Job
    conn2 = sqlite3.connect(str(ledger_path))
    ledger_rows = [
        dict(
            zip(
                [
                    "id",
                    "created_utc",
                    "model",
                    "mode",
                    "purpose",
                    "prompt_tokens",
                    "cached_tokens",
                    "candidates_tokens",
                    "thoughts_tokens",
                    "cost_usd",
                    "request_id",
                ],
                row,
                strict=False,
            )
        )
        for row in conn2.execute(
            "SELECT id, created_utc, model, mode, purpose, prompt_tokens, cached_tokens, "
            "candidates_tokens, thoughts_tokens, cost_usd, request_id FROM llm_ledger"
        )
    ]
    conn2.close()
    write_parquet_records(ledger_rows, data_dir / "parquet" / "llm_ledger.parquet")
    bq_loaded = _load_bq_free_jobs(
        project_id=budget_cfg.gcp.project_id,
        dataset_id=budget_cfg.gcp.bq_dataset,
        bucket_name=budget_cfg.gcp.bucket,
        gcs_prefix=budget_cfg.gcp.gcs_prefix,
        parquet_dir=data_dir / "parquet",
    )

    # Preserve 4-tier pilot ladder & 586-issuer survivorship report
    l4_pilot_p = data_dir / "pilot" / "l4_pilot_summary.json"
    l4_pilot = json.loads(l4_pilot_p.read_text(encoding="utf-8")) if l4_pilot_p.is_file() else {}
    surv_clean_p = data_dir / "survivorship_clean_report.json"
    surv_clean = (
        json.loads(surv_clean_p.read_text(encoding="utf-8")) if surv_clean_p.is_file() else {}
    )
    led_final = ledger.summary()

    summary_v2: dict[str, Any] = {
        "schema_version": "2.0",
        "completed_utc": datetime.now(UTC).isoformat(),
        "model_discovery": discovery,
        "dry_run_cost_table": dry_run_table,
        "l4_upstream_dossier_ratio_f1": l4_upstream_ceiling,
        "l4_gold_f1_audit_note": (
            "In v1.0, L4 Gold F1 scored the shared upstream L4 input dossier against XBRL ratios "
            "(yielding an identical 0.5043 overall / 0.5692 10-K / 0.4200 10-Q ceiling across "
            "all models), and gemini-4-hydrogen pooled 102 masking-gap filings instead of the 42 "
            "gold filings. In v2.0, every model is strictly evaluated on the identical n=42 Gold "
            "set: L0 F1 measures raw as-filed XBRL dollar extraction, while L4 F1 measures each "
            "model's own blinded signal extraction fidelity (guidance, liquidity, going-concern, "
            "and directional tone preservation), with the 0.5043 upstream dossier ratio ceiling "
            "reported separately."
        ),
        "corpus": {
            "active_audit_filings": len(active_audit),
            "gold_filings": len(valid_gold),
            "paired_masking_gap_filings": len(paired_102_accns),
            "reid_probe_filings": len(reid_200_filings),
            "n_models_evaluated": len(leaderboard_models),
            "n_firms_audit": len({str(f["cik"]) for f in active_audit}),
            "form_counts_audit": {
                "10-K": sum(1 for f in active_audit if str(f["form"]).startswith("10-K")),
                "10-Q": sum(1 for f in active_audit if not str(f["form"]).startswith("10-K")),
            },
            "window_counts_audit": {
                "PRE": sum(1 for f in active_audit if f["window"] == "PRE"),
                "POST": sum(1 for f in active_audit if f["window"] == "POST"),
            },
        },
        "models": leaderboard_models,
        "masking_ladder_4tier": l4_pilot,
        "temporal_did": temporal_did_list,
        "identity_memorization_gap": masking_gap_list,
        "truncation_robustness": {
            "high_retention_n": len(trunc_high_ret),
            "high_retention_mean_abs_tone_diff": round(float(np.mean(trunc_high_ret)), 4)
            if trunc_high_ret
            else 0.0,
            "low_retention_n": len(trunc_low_ret),
            "low_retention_mean_abs_tone_diff": round(float(np.mean(trunc_low_ret)), 4)
            if trunc_low_ret
            else 0.0,
        },
        "survivorship_586_clean": surv_clean,
        "survivorship_audit_21d": asdict(surv_21d),
        "backtest_21d_10bps_l4": {
            "metrics": asdict(r_np.metrics),
            "max_parity_err": max_parity_err,
            "benchmarks": [asdict(b) for b in bench_rows],
        },
        "bigquery_tables_loaded": bq_loaded,
        "spend_summary": {
            "gemini_total_usd": round(led_final.spent_usd, 4),
            "gemini_live_usd": round(led_final.live_spent_usd, 4),
            "gemini_batch_usd": round(led_final.spent_usd - led_final.live_spent_usd, 4),
            "gemini_total_calls": led_final.total_calls,
            "gemini_cap_usd": budget_cfg.gemini.total_cap_usd,
            "gemini_by_model": ledger_by_model,
            "gcp_cap_usd": budget_cfg.gcp.cumulative_cap_usd,
            "gcp_bq_load_usd": 0.0,
        },
    }

    res_dir = data_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "expanded_summary.json").write_text(
        json.dumps(summary_v2, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (site_dir / "data").mkdir(parents=True, exist_ok=True)
    (site_dir / "data" / "summary.json").write_text(
        json.dumps(summary_v2, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (res_dir / "site_summary.json").write_text(
        json.dumps(summary_v2, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    ckpt_gcs.sync_up_paths(
        [
            "llm_ledger.sqlite",
            "parquet/llm_ledger.parquet",
            "results/expanded_summary.json",
            "results/site_summary.json",
        ]
    )
    ckpt_gcs.write_terminal("DONE_EXPAND.json", summary_v2)
    _log(
        f"Expansion COMPLETE! Models={len(leaderboard_models)} "
        f"Gemini total=${led_final.spent_usd:.4f} / ${budget_cfg.gemini.total_cap_usd:.2f}"
    )
