"""Stage 2: 100-filing ~25/75 pilot pool, 3-filing canary, and live 3-tier masking ladder."""

from __future__ import annotations

import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np

from pit_alpha.audit.reid_probe import (
    MaskingLadderReport,
    ReIdPrediction,
    evaluate_masking_ladder,
)
from pit_alpha.config import (
    BudgetConfig,
    ModelsConfig,
    PricingConfig,
    UniverseConfig,
    load_extraction_schema,
)
from pit_alpha.edgar.client import EdgarClient
from pit_alpha.edgar.ingest import map_sic_to_sector
from pit_alpha.edgar.sections import extract_sections
from pit_alpha.edgar.submissions import parse_submissions_filings
from pit_alpha.edgar.truncate import truncate_filing_sections
from pit_alpha.edgar.xbrl import AsFiledXbrlMetrics, extract_canonical_metrics
from pit_alpha.extract.parse import parse_extraction_json
from pit_alpha.llm.batch import estimate_tokens
from pit_alpha.llm.client import GoogleGenAITransport, GuardedGeminiClient
from pit_alpha.llm.guard import BudgetGuard
from pit_alpha.llm.ledger import SQLiteLedger
from pit_alpha.llm.prompts import build_extraction_prompt, build_reid_prompt
from pit_alpha.masking.masker import MaskTier, mask_filing_text
from pit_alpha.store.local import read_parquet_records
from pit_alpha.universe.frozen import classify_window
from pit_alpha.verify.xbrl_crosscheck import crosscheck_extraction_against_xbrl

_REID_JSON_RE = re.compile(r"\{.*?\}", re.DOTALL)


def _parse_reid_response(raw_text: str) -> tuple[str, str]:
    text = raw_text.strip()
    m = _REID_JSON_RE.search(text)
    if m is not None:
        try:
            obj = json.loads(m.group(0))
            return str(obj.get("guessed_ticker") or ""), str(obj.get("guessed_company") or "")
        except ValueError:
            pass
    return "", ""


def ingest_pilot_100_pool(
    *,
    client: EdgarClient,
    universe_cfg: UniverseConfig,
    data_dir: Path,
    target_10k: int = 25,
    target_10q: int = 75,
    max_issuers: int = 160,
) -> list[dict[str, Any]]:
    """Build 100 filings stratified ~25% 10-K / 75% 10-Q from the cleaned equity universe."""
    out_path = data_dir / "pilot" / "pilot_100.json"
    if out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        if len(existing) == target_10k + target_10q:
            return existing

    out_path.parent.mkdir(parents=True, exist_ok=True)
    uni_path = data_dir / "universe_public_equity_2022.parquet"
    rows = read_parquet_records(uni_path)
    # Active public equity issuers interleaved by Large/Mid/Small
    buckets: dict[str, list[dict[str, Any]]] = {"Large": [], "Mid": [], "Small": []}
    for r in rows:
        if r.get("issuer_class") == "active_public_equity" and r.get("ticker"):
            buckets[str(r["size_tercile"])].append(r)
    ordered: list[dict[str, Any]] = []
    max_len = max((len(v) for v in buckets.values()), default=0)
    for i in range(max_len):
        for t in ("Large", "Mid", "Small"):
            if i < len(buckets[t]):
                ordered.append(buckets[t][i])

    schema = load_extraction_schema()
    prefix_tokens = estimate_tokens(
        build_extraction_prompt(schema=schema, filing_text="", form="10-K", condition="L0")
    )
    budget = universe_cfg.samples.unified_prompt_token_cap

    picked: list[dict[str, Any]] = []
    seen_accn: set[str] = set()
    form_counts: Counter[str] = Counter()
    win_counts: Counter[str] = Counter()
    target_total = target_10k + target_10q

    for idx_iss, iss in enumerate(ordered):
        if len(picked) >= target_total or idx_iss >= max_issuers:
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

        # Pick at most 1 PRE and 1 POST per issuer to maximize firm diversity
        picked_windows: set[str] = set()
        for pf in parsed:
            if len(picked) >= target_total:
                break
            accn = str(pf["accession_number"])
            if accn in seen_accn:
                continue
            form = str(pf["form"])
            if form == "10-K" and form_counts["10-K"] >= target_10k:
                continue
            if form == "10-Q" and form_counts["10-Q"] >= target_10q:
                continue
            win = classify_window(date.fromisoformat(pf["acceptance_date"]), universe_cfg)
            if win not in ("PRE", "POST") or win in picked_windows:
                continue
            if win_counts[win] >= target_total // 2:
                continue

            primary_doc = str(pf["primary_document"])
            if not primary_doc.lower().endswith((".htm", ".html")):
                continue
            xbrl = extract_canonical_metrics(cf_json, accn)
            if xbrl.revenue is None and xbrl.operating_income is None:
                continue

            accn_nodash = accn.replace("-", "")
            doc_url = (
                f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accn_nodash}/{primary_doc}"
            )
            try:
                raw_html = client.get_text(doc_url)
            except Exception:
                continue

            sections = extract_sections(raw_html, form)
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

            seen_accn.add(accn)
            picked_windows.add(win)
            form_counts[form] += 1
            win_counts[win] += 1
            picked.append(
                {
                    "accession_number": accn,
                    "cik": cik,
                    "ticker": ticker,
                    "company_name": str(pf["company_name"] or iss["entity_name"]),
                    "former_names": pf.get("former_names", []),
                    "form": form,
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

    out_path.write_text(json.dumps(picked, indent=2), encoding="utf-8")
    return picked


def _load_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                if obj.get("call_key"):
                    done[str(obj["call_key"])] = obj
    return done


def _append_checkpoint(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, separators=(",", ":")) + "\n")


def run_pilot_subset(
    *,
    filings: list[dict[str, Any]],
    tiers: tuple[MaskTier, ...],
    tasks: tuple[str, ...],
    checkpoint_path: Path,
    client: GuardedGeminiClient,
    schema: dict[str, Any],
    salt: str = "pit-alpha-prod-salt-v1",
    max_workers: int = 4,
) -> list[dict[str, Any]]:
    """Run live gemini-3.1-flash-lite calls with per-call disk checkpointing."""
    done = _load_checkpoint(checkpoint_path)
    jobs: list[tuple[str, dict[str, Any], MaskTier, str, float, str]] = []

    for f in filings:
        accn = str(f["accession_number"])
        ref_fy = int(str(f["report_date"])[:4]) if str(f["report_date"])[:4].isdigit() else 2024
        for tier in tiers:
            masked = mask_filing_text(
                str(f["sliced_text"]),
                cik=str(f["cik"]),
                company_name=str(f["company_name"]),
                former_names=list(f.get("former_names", [])),
                tickers=[str(f["ticker"])],
                reference_fiscal_year=ref_fy,
                tier=tier,
                salt=salt,
            )
            for task_name in tasks:
                call_key = f"{accn}::{tier}::{task_name}"
                if call_key in done:
                    continue
                if task_name == "extraction":
                    prompt = build_extraction_prompt(
                        schema=schema,
                        filing_text=masked.text,
                        form=str(f["form"]),
                        condition=tier,
                    )
                else:
                    prompt = build_reid_prompt(masked_text=masked.text, tier=tier)
                jobs.append((call_key, f, tier, task_name, masked.scale_factor, prompt))

    def _exec_one(job: tuple[str, dict[str, Any], MaskTier, str, float, str]) -> dict[str, Any]:
        call_key, f, tier, task_name, scale_factor, prompt = job
        prompt_task = "extraction" if task_name == "extraction" else "reid"
        est_out = 1000 if prompt_task == "extraction" else 500
        _, resp = client.generate(
            model="gemini-3.1-flash-lite",
            prompt=prompt,
            mode="live",
            purpose="pilot_ladder",
            estimated_input_tokens=estimate_tokens(prompt),
            estimated_output_tokens=est_out,
            task=prompt_task,
            request_id=call_key,
            at_utc=datetime.now(UTC),
        )
        return {
            "call_key": call_key,
            "accession_number": str(f["accession_number"]),
            "cik": str(f["cik"]),
            "ticker": str(f["ticker"]),
            "company_name": str(f["company_name"]),
            "form": str(f["form"]),
            "window": str(f["window"]),
            "tier": tier,
            "task": task_name,
            "scale_factor": scale_factor,
            "text": resp.text,
            "prompt_tokens": resp.prompt_tokens,
            "cached_tokens": resp.cached_tokens,
            "candidates_tokens": resp.candidates_tokens,
            "thoughts_tokens": resp.thoughts_tokens,
        }

    if jobs:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_exec_one, j) for j in jobs]
            for fut in as_completed(futs):
                row = fut.result()
                done[str(row["call_key"])] = row
                _append_checkpoint(checkpoint_path, row)

    return [
        done[f"{f['accession_number']}::{tier}::{task_name}"]
        for f in filings
        for tier in tiers
        for task_name in tasks
        if f"{f['accession_number']}::{tier}::{task_name}" in done
    ]


def score_pilot_results(
    *,
    filings: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    l3_max_reid_gate: float = 0.10,
) -> dict[str, Any]:
    """Score L0/L1+L2/L3 re-ID accuracy and unscaled as-filed XBRL F1 (overall/10-K/10-Q)."""
    by_accn = {str(f["accession_number"]): f for f in filings}
    reid_by_tier: dict[MaskTier, list[ReIdPrediction]] = {"L0": [], "L1+L2": [], "L3": []}
    # Track XBRL match counts per (tier, form_bucket)
    xbrl_counts: dict[tuple[str, str], dict[str, int]] = {}
    parse_ok: Counter[str] = Counter()
    parse_total: Counter[str] = Counter()
    out_tokens_ext: list[int] = []
    out_tokens_reid: list[int] = []

    for r in rows:
        tier = str(r["tier"])
        task = str(r["task"])
        accn = str(r["accession_number"])
        f = by_accn[accn]
        form_bucket = "10-K" if str(f["form"]).startswith("10-K") else "10-Q"
        tot_out = int(r["candidates_tokens"]) + int(r["thoughts_tokens"])
        if task == "reid":
            out_tokens_reid.append(tot_out)
            gt, gc = _parse_reid_response(str(r["text"]))
            reid_by_tier[tier].append(  # type: ignore[index]
                ReIdPrediction(
                    accession_number=accn,
                    tier=tier,  # type: ignore[arg-type]
                    true_ticker=str(f["ticker"]),
                    true_company=str(f["company_name"]),
                    guessed_ticker=gt,
                    guessed_company=gc,
                )
            )
        else:
            out_tokens_ext.append(tot_out)
            parse_total[tier] += 1
            xbrl_dict = f["xbrl"]
            xbrl = AsFiledXbrlMetrics(
                accession_number=accn,
                revenue=xbrl_dict["revenue"],
                operating_income=xbrl_dict["operating_income"],
                cash_and_equivalents=xbrl_dict["cash_and_equivalents"],
                total_debt=xbrl_dict["total_debt"],
            )
            try:
                ext = parse_extraction_json(str(r["text"]))
                parse_ok[tier] += 1
            except Exception:
                # Count all non-null XBRL fields as FN on parse failure
                for fb in ("overall", form_bucket):
                    slot = xbrl_counts.setdefault((tier, fb), {"tp": 0, "fp": 0, "fn": 0})
                    for fld in (
                        "revenue",
                        "operating_income",
                        "cash_and_equivalents",
                        "total_debt",
                    ):
                        if getattr(xbrl, fld) is not None:
                            slot["fn"] += 1
                continue

            checks = crosscheck_extraction_against_xbrl(
                ext,
                xbrl,
                scale_factor=float(r["scale_factor"]),
                rel_tol=0.02,
            )
            for fb in ("overall", form_bucket):
                slot = xbrl_counts.setdefault((tier, fb), {"tp": 0, "fp": 0, "fn": 0})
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

    f1_summary: dict[str, dict[str, float]] = {}
    overall_f1_by_tier: dict[MaskTier, float] = {"L0": 0.0, "L1+L2": 0.0, "L3": 0.0}
    for tier in ("L0", "L1+L2", "L3"):
        f1_summary[tier] = {}
        for fb in ("overall", "10-K", "10-Q"):
            s = xbrl_counts.get((tier, fb), {"tp": 0, "fp": 0, "fn": 0})
            tp, fp, fn = s["tp"], s["fp"], s["fn"]
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
            f1_summary[tier][fb] = round(f1, 4)
        overall_f1_by_tier[tier] = f1_summary[tier]["overall"]

    ladder: MaskingLadderReport = evaluate_masking_ladder(
        reid_by_tier,
        overall_f1_by_tier,
        l3_max_reid_gate=l3_max_reid_gate,
    )

    return {
        "n_filings": len(filings),
        "parse_rates": {
            t: round(parse_ok[t] / max(1, parse_total[t]), 4) for t in ("L0", "L1+L2", "L3")
        },
        "reid_top1": {
            t: round(ladder.tiers[t].top1_reid_accuracy, 4) for t in ("L0", "L1+L2", "L3")
        },
        "xbrl_f1": f1_summary,
        "l3_gate_passed": ladder.l3_gate_passed,
        "p95_output_tokens_extraction": (
            int(round(float(np.percentile(out_tokens_ext, 95)))) if out_tokens_ext else 1000
        ),
        "p95_output_tokens_reid": (
            int(round(float(np.percentile(out_tokens_reid, 95)))) if out_tokens_reid else 500
        ),
    }


def make_live_guarded_client(
    *,
    pricing_cfg: PricingConfig,
    models_cfg: ModelsConfig,
    budget_cfg: BudgetConfig,
    ledger_path: Path,
) -> tuple[GuardedGeminiClient, GoogleGenAITransport, SQLiteLedger, BudgetGuard]:
    ledger = SQLiteLedger(ledger_path)
    guard = BudgetGuard(pricing_cfg, models_cfg, budget_cfg, ledger)
    transport = GoogleGenAITransport(project_id=budget_cfg.gcp.project_id)
    client = GuardedGeminiClient(guard, transport=transport)
    return client, transport, ledger, guard
