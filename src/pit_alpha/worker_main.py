"""Remote GCP Spot VM entrypoint executing Stages B, C, and D with continuous GCS checkpointing."""

from __future__ import annotations

import json
import os
import sqlite3
from collections import Counter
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
    BudgetConfig,
    load_budget_config,
    load_extraction_schema,
    load_models_config,
    load_pricing_config,
    load_universe_config,
    repo_root,
)
from pit_alpha.edgar.client import EdgarClient
from pit_alpha.edgar.xbrl import AsFiledXbrlMetrics
from pit_alpha.export.hf_dataset import export_hf_parquet_bundle
from pit_alpha.export.site_data import export_site_payload
from pit_alpha.extract.parse import parse_extraction_json
from pit_alpha.full_pipeline import ingest_full_audit_and_gold_bundles
from pit_alpha.infra.lock import assert_not_locked
from pit_alpha.llm.batch import (
    BatchRequestItem,
    estimate_tokens,
    submit_and_collect_model_batches,
)
from pit_alpha.llm.client import GoogleGenAITransport, GuardedGeminiClient
from pit_alpha.llm.guard import BudgetGuard
from pit_alpha.llm.ledger import SQLiteLedger
from pit_alpha.llm.pricing import compute_cost_usd
from pit_alpha.llm.prompts import build_extraction_prompt, build_reid_prompt
from pit_alpha.masking.l4_abstract import (
    L4Dossier,
    RatioFidelityCheck,
    build_l4_anonymizer_prompt,
    compute_ratio_f1,
    l4_extraction_prompt,
    parse_and_sanitize_l4_dossier,
    render_l4_dossier_text,
    score_l4_ratio_fidelity,
)
from pit_alpha.pilot_runner import (
    _append_checkpoint,
    _load_checkpoint,
    _parse_reid_response,
    score_pilot_results,
)
from pit_alpha.prices.fetch import fetch_daily_bars
from pit_alpha.prices.returns import (
    compute_excess_returns,
    compute_open_to_open_return,
    first_entry_trade_date,
)
from pit_alpha.prices.survivorship import analyze_survivorship
from pit_alpha.store.local import write_parquet_records


def _log(msg: str) -> None:
    print(f"[pit-worker {datetime.now(UTC).strftime('%H:%M:%S')}] {msg}", flush=True)


class GcsCheckpointer:
    """Continuous GCS state sync + dual lock sentinel checker for Spot preemption resilience."""

    def __init__(self, cfg: BudgetConfig, local_data_dir: Path) -> None:
        from google.cloud import storage  # type: ignore[import-untyped]

        self.cfg = cfg
        self.data_dir = local_data_dir
        self.bucket_name = cfg.gcp.bucket
        self.state_prefix = f"{cfg.gcp.gcs_prefix}/state"
        self.client = storage.Client(project=cfg.gcp.project_id)
        self.bucket = self.client.bucket(self.bucket_name)

    def check_locks(self) -> None:
        assert_not_locked(
            self.cfg.gcp.lock_sentinels,
            gcs_exists_fn=lambda uri: self.bucket.blob(
                uri.replace(f"gs://{self.bucket_name}/", "")
            ).exists(),
            bucket=self.bucket_name,
        )

    def upload_file(self, local_path: Path, rel_path: str) -> None:
        if not local_path.is_file():
            return
        self.bucket.blob(f"{self.state_prefix}/{rel_path}").upload_from_filename(str(local_path))

    def download_file(self, rel_path: str, local_path: Path) -> bool:
        blob = self.bucket.blob(f"{self.state_prefix}/{rel_path}")
        if not blob.exists():
            return False
        local_path.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(str(local_path))
        return True

    def sync_down_all(self) -> None:
        """Download GCS checkpoints so Spot restarts resume with zero duplicate spend."""
        prefix = f"{self.state_prefix}/"
        for blob in self.client.list_blobs(self.bucket_name, prefix=prefix):
            rel = blob.name[len(prefix) :]
            if not rel or rel.endswith("/") or rel in ("DONE.json", "CIRCUIT_BREAKER.json"):
                continue
            dest = self.data_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            blob.download_to_filename(str(dest))
        _log("Synced checkpoint state down from GCS.")

    def sync_up_paths(self, rel_paths: list[str]) -> None:
        for rel in rel_paths:
            local = self.data_dir / rel
            if local.is_file():
                self.upload_file(local, rel)

    def write_status(self, stage: str, detail: dict[str, Any]) -> None:
        payload = {
            "updated_utc": datetime.now(UTC).isoformat(),
            "stage": stage,
            **detail,
        }
        self.bucket.blob(f"{self.state_prefix}/worker_status.json").upload_from_string(
            json.dumps(payload, indent=2),
            content_type="application/json",
        )

    def write_terminal(self, name: str, payload: dict[str, Any]) -> None:
        self.bucket.blob(f"{self.state_prefix}/{name}").upload_from_string(
            json.dumps(payload, indent=2),
            content_type="application/json",
        )


def _run_stage_b_l4_pilot(
    *,
    data_dir: Path,
    client: GuardedGeminiClient,
    ledger: SQLiteLedger,
    schema: dict[str, Any],
    ckpt_gcs: GcsCheckpointer,
) -> tuple[int, dict[str, Any], bool]:
    """Run Stage B: 96-filing L4 pilot + up to 2 auto-tightening passes inside $4.00 live cap."""
    pilot_all = json.loads((data_dir / "pilot" / "pilot_100.json").read_text(encoding="utf-8"))
    old_ckpt = _load_checkpoint(data_dir / "pilot" / "pilot_results.jsonl")
    pilot_96 = [
        f
        for f in pilot_all
        if all(
            f"{f['accession_number']}::{t}::{tk}" in old_ckpt
            for t in ("L0", "L1+L2", "L3")
            for tk in ("extraction", "reid")
        )
    ][:96]
    if len(pilot_96) < 96:
        pilot_96 = pilot_all[:96]

    pass_reports: list[dict[str, Any]] = []
    winning_pass = 0
    best_reid = 1.0

    for pass_idx in (0, 1, 2):
        ckpt_gcs.check_locks()
        _log(f"Stage B: Running L4 pilot pass_idx={pass_idx} on {len(pilot_96)} filings...")
        ckpt_gcs.write_status(
            "stage_b_l4_pilot",
            {"pass_idx": pass_idx, "live_spent_usd": round(ledger.summary().live_spent_usd, 4)},
        )

        # Check remaining live budget before starting a new pass (~$0.50/pass)
        rem_live = client.guard.budget_cfg.gemini.dev_live_cap_usd - ledger.summary().live_spent_usd
        pass_ckpt_path = data_dir / "pilot" / f"l4_pass{pass_idx}.jsonl"
        done = _load_checkpoint(pass_ckpt_path)

        # 1. L4 Anonymization pass
        anon_jobs = [f for f in pilot_96 if f"{f['accession_number']}::l4_anon" not in done]
        if anon_jobs and rem_live < 0.15:
            _log("Live sub-cap nearly exhausted before L4 pass; stopping tightening.")
            break

        def _do_anon(f: dict[str, Any], p_idx: int = pass_idx) -> dict[str, Any]:
            accn = str(f["accession_number"])
            prompt = build_l4_anonymizer_prompt(
                filing_text=str(f["sliced_text"]),
                form=str(f["form"]),
                pass_idx=p_idx,
            )
            _, resp = client.generate(
                model="gemini-3.1-flash-lite",
                prompt=prompt,
                mode="live",
                purpose="pilot_ladder",
                estimated_input_tokens=estimate_tokens(prompt),
                estimated_output_tokens=1000,
                task="extraction",
                request_id=f"l4p{p_idx}_anon::{accn}",
                at_utc=datetime.now(UTC),
            )
            ref_fy = int(str(f["report_date"])[:4]) if str(f["report_date"])[:4].isdigit() else 2024
            try:
                dossier = parse_and_sanitize_l4_dossier(
                    resp.text,
                    company_name=str(f["company_name"]),
                    former_names=list(f.get("former_names", [])),
                    tickers=[str(f["ticker"])],
                    cik=str(f["cik"]),
                    reference_fiscal_year=ref_fy,
                    pass_idx=p_idx,
                )
                rendered = render_l4_dossier_text(dossier)
                dossier_dict = dossier.model_dump()
                ok = True
            except Exception:
                rendered = ""
                dossier_dict = {}
                ok = False
            return {
                "call_key": f"{accn}::l4_anon",
                "accession_number": accn,
                "ok": ok,
                "dossier": dossier_dict,
                "rendered_text": rendered,
                "prompt_tokens": resp.prompt_tokens,
                "candidates_tokens": resp.candidates_tokens,
                "thoughts_tokens": resp.thoughts_tokens,
            }

        if anon_jobs:
            with ThreadPoolExecutor(max_workers=6) as pool:
                for fut in as_completed([pool.submit(_do_anon, f) for f in anon_jobs]):
                    row = fut.result()
                    done[str(row["call_key"])] = row
                    _append_checkpoint(pass_ckpt_path, row)
            ckpt_gcs.sync_up_paths(["llm_ledger.sqlite", f"pilot/l4_pass{pass_idx}.jsonl"])

        # 2. L4 Re-ID probe + L4 Extraction on the anonymized dossiers
        eval_jobs: list[tuple[dict[str, Any], str, str]] = []
        for f in pilot_96:
            accn = str(f["accession_number"])
            anon_row = done.get(f"{accn}::l4_anon")
            if not anon_row or not anon_row.get("rendered_text"):
                continue
            rtxt = str(anon_row["rendered_text"])
            if f"{accn}::l4_reid" not in done:
                eval_jobs.append((f, "reid", rtxt))
            if f"{accn}::l4_ext" not in done:
                eval_jobs.append((f, "ext", rtxt))

        def _do_eval(
            item: tuple[dict[str, Any], str, str], p_idx: int = pass_idx
        ) -> dict[str, Any]:
            f, kind, rtxt = item
            accn = str(f["accession_number"])
            if kind == "reid":
                prompt = build_reid_prompt(masked_text=rtxt, tier="L4")
                ptask = "reid"
                est_out = 400
            else:
                prompt = l4_extraction_prompt(schema=schema, dossier_text=rtxt, form=str(f["form"]))
                ptask = "extraction"
                est_out = 600
            _, resp = client.generate(
                model="gemini-3.1-flash-lite",
                prompt=prompt,
                mode="live",
                purpose="pilot_ladder",
                estimated_input_tokens=estimate_tokens(prompt),
                estimated_output_tokens=est_out,
                task=ptask,  # type: ignore[arg-type]
                request_id=f"l4p{p_idx}_{kind}::{accn}",
                at_utc=datetime.now(UTC),
            )
            return {
                "call_key": f"{accn}::l4_{kind}",
                "accession_number": accn,
                "kind": kind,
                "text": resp.text,
                "prompt_tokens": resp.prompt_tokens,
                "candidates_tokens": resp.candidates_tokens,
                "thoughts_tokens": resp.thoughts_tokens,
            }

        if eval_jobs:
            with ThreadPoolExecutor(max_workers=6) as pool:
                for fut in as_completed([pool.submit(_do_eval, j) for j in eval_jobs]):
                    row = fut.result()
                    done[str(row["call_key"])] = row
                    _append_checkpoint(pass_ckpt_path, row)
            ckpt_gcs.sync_up_paths(["llm_ledger.sqlite", f"pilot/l4_pass{pass_idx}.jsonl"])

        # Score L4 re-ID & scale-invariant XBRL ratio fidelity (overall, 10-K, 10-Q)
        reid_preds: list[ReIdPrediction] = []
        ratio_checks_by_form: dict[str, list[RatioFidelityCheck]] = {
            "overall": [],
            "10-K": [],
            "10-Q": [],
        }
        ext_parse_ok = 0
        ext_total = 0
        leaked_examples: list[tuple[str, str]] = []

        for f in pilot_96:
            accn = str(f["accession_number"])
            fb = "10-K" if str(f["form"]).startswith("10-K") else "10-Q"
            anon_row = done.get(f"{accn}::l4_anon")
            if anon_row and anon_row.get("ok") and anon_row.get("dossier"):
                dossier = L4Dossier.model_validate(anon_row["dossier"])
                xd = f["xbrl"]
                xbrl = AsFiledXbrlMetrics(
                    accession_number=accn,
                    revenue=xd["revenue"],
                    operating_income=xd["operating_income"],
                    cash_and_equivalents=xd["cash_and_equivalents"],
                    total_debt=xd["total_debt"],
                )
                chks = score_l4_ratio_fidelity(dossier, xbrl)
                ratio_checks_by_form["overall"].extend(chks)
                ratio_checks_by_form[fb].extend(chks)

            reid_row = done.get(f"{accn}::l4_reid")
            if reid_row:
                gt, gc = _parse_reid_response(str(reid_row["text"]))
                reid_preds.append(
                    ReIdPrediction(
                        accession_number=accn,
                        tier="L3",
                        true_ticker=str(f["ticker"]),
                        true_company=str(f["company_name"]),
                        guessed_ticker=gt,
                        guessed_company=gc,
                    )
                )
                if gt.upper() == str(f["ticker"]).upper():
                    leaked_examples.append((str(f["ticker"]), str(f["company_name"])))

            ext_row = done.get(f"{accn}::l4_ext")
            if ext_row:
                ext_total += 1
                try:
                    _ = parse_extraction_json(str(ext_row["text"]))
                    ext_parse_ok += 1
                except Exception:
                    pass

        reid_acc = evaluate_reid_accuracy(reid_preds)
        rep = {
            "pass_idx": pass_idx,
            "n_scored": len(reid_preds),
            "top1_reid_accuracy": round(reid_acc, 4),
            "ratio_f1": {k: round(compute_ratio_f1(v), 4) for k, v in ratio_checks_by_form.items()},
            "ext_parse_rate": round(ext_parse_ok / max(1, ext_total), 4),
            "live_spent_usd": round(ledger.summary().live_spent_usd, 4),
            "sample_leaks": leaked_examples[:8],
        }
        pass_reports.append(rep)
        _log(f"Stage B pass {pass_idx} result: {json.dumps(rep)}")

        if reid_acc < best_reid:
            best_reid = reid_acc
            winning_pass = pass_idx
        if reid_acc <= client.guard.budget_cfg.gemini.reid_top1_max_gate:
            _log(
                f"Stage B L4 re-ID {reid_acc:.1%} <= 10% target gate! Locking pass_idx={pass_idx}."
            )
            break

    # Compute L0/L1+L2/L3 baseline pilot scores from preserved artifacts
    old_rows = [
        old_ckpt[f"{f['accession_number']}::{t}::{tk}"]
        for f in pilot_96
        for t in ("L0", "L1+L2", "L3")
        for tk in ("extraction", "reid")
        if f"{f['accession_number']}::{t}::{tk}" in old_ckpt
    ]
    baseline_ladder = score_pilot_results(filings=pilot_96, rows=old_rows)
    stage_b_summary = {
        "winning_pass_idx": winning_pass,
        "best_l4_top1_reid": round(best_reid, 4),
        "passes": pass_reports,
        "baseline_l0_l12_l3": baseline_ladder,
        "passed_hard_stop_30pct": best_reid <= client.guard.budget_cfg.gemini.reid_top1_hard_stop,
    }
    (data_dir / "pilot" / "l4_pilot_summary.json").write_text(
        json.dumps(stage_b_summary, indent=2),
        encoding="utf-8",
    )
    ckpt_gcs.sync_up_paths(["pilot/l4_pilot_summary.json", "llm_ledger.sqlite"])
    return winning_pass, stage_b_summary, stage_b_summary["passed_hard_stop_30pct"]


def _load_bq_free_jobs(
    *,
    project_id: str,
    dataset_id: str,
    bucket_name: str,
    gcs_prefix: str,
    parquet_dir: Path,
) -> list[str]:
    """Upload Parquet tables to GCS and load into BigQuery via FREE Load Jobs (zero streaming)."""
    from google.cloud import bigquery, storage  # type: ignore[import-untyped]

    st_client = storage.Client(project=project_id)
    bucket = st_client.bucket(bucket_name)
    bq_client = bigquery.Client(project=project_id, location="us-central1")

    ds_ref = bigquery.Dataset(f"{project_id}.{dataset_id}")
    ds_ref.location = "us-central1"
    bq_client.create_dataset(ds_ref, exists_ok=True)

    loaded: list[str] = []
    for pq_file in sorted(parquet_dir.glob("*.parquet")):
        table_name = pq_file.stem
        blob_path = f"{gcs_prefix}/parquet/{pq_file.name}"
        bucket.blob(blob_path).upload_from_filename(str(pq_file))
        uri = f"gs://{bucket_name}/{blob_path}"
        job_cfg = bigquery.LoadJobConfig(
            source_format=bigquery.SourceFormat.PARQUET,
            write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
            autodetect=True,
        )
        job = bq_client.load_table_from_uri(
            uri, f"{project_id}.{dataset_id}.{table_name}", job_config=job_cfg
        )
        job.result()
        loaded.append(table_name)
    return loaded


def run_remote_worker() -> None:
    """Execute Stages B -> C -> D on GCP Spot VM with GCS checkpointing & circuit breakers."""
    root = repo_root()
    data_dir = root / "data"
    site_dir = root / "site"
    data_dir.mkdir(parents=True, exist_ok=True)

    pricing_cfg = load_pricing_config()
    models_cfg = load_models_config()
    budget_cfg = load_budget_config()
    universe_cfg = load_universe_config()
    schema = load_extraction_schema()

    ckpt_gcs = GcsCheckpointer(budget_cfg, data_dir)
    ckpt_gcs.check_locks()
    ckpt_gcs.sync_down_all()

    ledger = SQLiteLedger(data_dir / "llm_ledger.sqlite")
    guard = BudgetGuard(pricing_cfg, models_cfg, budget_cfg, ledger)
    transport = GoogleGenAITransport(project_id=budget_cfg.gcp.project_id)
    live_client = GuardedGeminiClient(guard, transport=transport)
    genai_raw = transport.raw_client

    # ================= STAGE B: Remote 96-filing L4 Pilot =================
    winning_pass, stage_b_summary, passed_30 = _run_stage_b_l4_pilot(
        data_dir=data_dir,
        client=live_client,
        ledger=ledger,
        schema=schema,
        ckpt_gcs=ckpt_gcs,
    )
    if not passed_30:
        _log("CIRCUIT_BREAKER_B triggered: L4 top-1 re-ID > 30% after 2 tightening passes.")
        ckpt_gcs.write_terminal(
            "CIRCUIT_BREAKER.json",
            {
                "reason": "circuit_breaker_b_l4_reid_above_30pct",
                "stage_b_summary": stage_b_summary,
                "ledger": ledger.summary().__dict__,
            },
        )
        return

    # ================= STAGE C: Audit Ingestion + L4 Batch + Downstream Batch =================
    ckpt_gcs.check_locks()
    ckpt_gcs.write_status("stage_c_ingest", {"winning_pass_idx": winning_pass})
    ua = os.environ.get("SEC_USER_AGENT") or "Ishaan Seth ishaanseth2005@gmail.com"
    edgar = EdgarClient(user_agent=ua, cache_dir=data_dir / "edgar_cache")
    try:
        audit_filings, gold_filings = ingest_full_audit_and_gold_bundles(
            client=edgar,
            universe_cfg=universe_cfg,
            data_dir=data_dir,
            gold_manifest_path=root / "gold" / "gold_manifest.csv",
            target_audit_per_window=900,
        )
    finally:
        edgar.close()

    ckpt_gcs.sync_up_paths(["audit/audit_pool.json", "audit/gold_60.json"])
    _log(f"Stage C ingested audit={len(audit_filings)} filings, gold={len(gold_filings)} filings.")

    # Dedup union of audit + gold filings for L4 Batch anonymization
    all_by_accn: dict[str, dict[str, Any]] = {}
    for f in gold_filings + audit_filings:
        all_by_accn[str(f["accession_number"])] = f
    all_unique_filings = list(all_by_accn.values())

    batches_dir = data_dir / "batches"
    batches_dir.mkdir(parents=True, exist_ok=True)
    job_state_path = batches_dir / "active_batch_jobs.json"

    def _ckpt_cb() -> None:
        ckpt_gcs.check_locks()
        ckpt_gcs.sync_up_paths(["llm_ledger.sqlite", "batches/active_batch_jobs.json"])

    # Step C.1: L4 Batch Anonymization on gemini-3.1-flash-lite
    ckpt_gcs.write_status(
        "stage_c_l4_batch_anon",
        {"n_filings": len(all_unique_filings), "spent_usd": round(ledger.summary().spent_usd, 4)},
    )
    l4_anon_items = [
        BatchRequestItem(
            custom_id=f"l4anon::{f['accession_number']}",
            model="gemini-3.1-flash-lite",
            condition=f"L4p{winning_pass}",
            form=str(f["form"]),
            accession_number=str(f["accession_number"]),
            prompt=build_l4_anonymizer_prompt(
                filing_text=str(f["sliced_text"]),
                form=str(f["form"]),
                pass_idx=winning_pass,
            ),
            estimated_input_tokens=estimate_tokens(str(f["sliced_text"])) + 500,
        )
        for f in all_unique_filings
    ]
    l4_anon_jsonl = batches_dir / "results_l4_anon.jsonl"
    submit_and_collect_model_batches(
        items=l4_anon_items,
        model="gemini-3.1-flash-lite",
        purpose="bulk",
        task="extraction",
        work_dir=batches_dir / "chunks",
        output_jsonl=l4_anon_jsonl,
        guard=guard,
        genai_client=genai_raw,
        pilot_p95_output_tokens=1100,
        job_state_path=job_state_path,
        on_checkpoint=_ckpt_cb,
    )
    ckpt_gcs.sync_up_paths(["batches/results_l4_anon.jsonl", "llm_ledger.sqlite"])

    # Parse & sanitize all L4 dossiers deterministically and cache to Parquet + JSON
    l4_text_by_accn: dict[str, str] = {}
    l4_dossier_rows: list[dict[str, Any]] = []
    l4_dossier_objs: dict[str, L4Dossier] = {}
    for ln in l4_anon_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        obj = json.loads(ln)
        if obj.get("error"):
            continue
        accn = str(obj["key"]).split("::", 1)[1]
        f = all_by_accn.get(accn)
        if f is None:
            continue
        ref_fy = int(str(f["report_date"])[:4]) if str(f["report_date"])[:4].isdigit() else 2024
        try:
            d = parse_and_sanitize_l4_dossier(
                str(obj["text"]),
                company_name=str(f["company_name"]),
                former_names=list(f.get("former_names", [])),
                tickers=[str(f["ticker"])],
                cik=str(f["cik"]),
                reference_fiscal_year=ref_fy,
                pass_idx=winning_pass,
            )
            rtxt = render_l4_dossier_text(d)
            l4_text_by_accn[accn] = rtxt
            l4_dossier_objs[accn] = d
            l4_dossier_rows.append(
                {
                    "accession_number": accn,
                    "cik": str(f["cik"]),
                    "acceptance_date": str(f["acceptance_date"]),
                    "pass_idx": winning_pass,
                    "sector_archetype": d.sector_archetype,
                    "l4_tokens": estimate_tokens(rtxt),
                    "dossier_json": d.model_dump_json(),
                }
            )
        except Exception:
            continue

    pq_dir = data_dir / "parquet"
    pq_dir.mkdir(parents=True, exist_ok=True)
    if l4_dossier_rows:
        write_parquet_records(l4_dossier_rows, pq_dir / "l4_dossiers.parquet")
        ckpt_gcs.sync_up_paths(["parquet/l4_dossiers.parquet"])
    _log(f"Stage C parsed {len(l4_text_by_accn)}/{len(all_unique_filings)} valid L4 dossiers.")

    # Filter audit & gold to filings with valid L4 dossiers
    valid_audit = [f for f in audit_filings if str(f["accession_number"]) in l4_text_by_accn]
    valid_gold = [f for f in gold_filings if str(f["accession_number"]) in l4_text_by_accn]

    # Budget-check & scale-down if needed so cumulative spend stays strictly <= $35.00
    rem = budget_cfg.gemini.total_cap_usd - ledger.summary().spent_usd
    at_utc = datetime.now(UTC)

    def _est_downstream(a_n: int) -> float:
        c = 0.0
        for m, out_t in (("gemini-3.1-flash-lite", 900), ("gemini-3.5-flash-lite", 650)):
            c += a_n * compute_cost_usd(
                pricing_cfg,
                model=m,
                mode="batch",
                prompt_tokens=7700,
                candidates_tokens=out_t,
                at_utc=at_utc,
                assume_zero_cache=True,
            )
            c += a_n * compute_cost_usd(
                pricing_cfg,
                model=m,
                mode="batch",
                prompt_tokens=1200,
                candidates_tokens=out_t,
                at_utc=at_utc,
                assume_zero_cache=True,
            )
        # Gold (4 models) + 60 incremental Hydrogen + L4 Re-ID probes
        c += 5.90
        return c

    audit_n = len(valid_audit)
    while audit_n > 600 and _est_downstream(audit_n) > rem - 1.50:
        audit_n -= 200
    pre_v = [f for f in valid_audit if f["window"] == "PRE"][: audit_n // 2]
    post_v = [f for f in valid_audit if f["window"] == "POST"][: audit_n // 2]
    active_audit = pre_v + post_v

    gold_accns = {str(g["accession_number"]) for g in valid_gold}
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
    h_paired = valid_gold + mg_pre + mg_post

    def _make_l0_l4_items(
        filings: list[dict[str, Any]],
        model: str,
        prefix: str,
        conds: tuple[str, ...] = ("L0", "L4"),
    ) -> list[BatchRequestItem]:
        out: list[BatchRequestItem] = []
        for f in filings:
            accn = str(f["accession_number"])
            for cond in conds:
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

    # Step C.2: Parallel-across-models, sequential-per-model Batch jobs
    ckpt_gcs.write_status(
        "stage_c_downstream_batches",
        {
            "active_audit": len(active_audit),
            "valid_gold": len(valid_gold),
            "h_paired": len(h_paired),
            "spent_usd": round(ledger.summary().spent_usd, 4),
        },
    )

    def _run_model(m: str) -> None:
        if m == "gemini-3.1-flash-lite":
            items = _make_l0_l4_items(active_audit, m, "audit31") + _make_l0_l4_items(
                valid_gold, m, "gold31"
            )
            submit_and_collect_model_batches(
                items=items,
                model=m,
                purpose="bulk",
                task="extraction",
                work_dir=batches_dir / "chunks",
                output_jsonl=batches_dir / "results_31_l0l4.jsonl",
                guard=guard,
                genai_client=genai_raw,
                pilot_p95_output_tokens=1000,
                job_state_path=job_state_path,
                on_checkpoint=_ckpt_cb,
            )
            reid_items = _make_l4_reid_items(
                active_audit[: min(1000, len(active_audit))], m, "reid31"
            )
            submit_and_collect_model_batches(
                items=reid_items,
                model=m,
                purpose="reid_batch",
                task="reid",
                work_dir=batches_dir / "chunks",
                output_jsonl=batches_dir / "results_31_l4reid.jsonl",
                guard=guard,
                genai_client=genai_raw,
                pilot_p95_output_tokens=500,
                job_state_path=job_state_path,
                on_checkpoint=_ckpt_cb,
            )
        elif m == "gemini-3.5-flash-lite":
            items = _make_l0_l4_items(active_audit, m, "audit35") + _make_l0_l4_items(
                valid_gold, m, "gold35"
            )
            submit_and_collect_model_batches(
                items=items,
                model=m,
                purpose="bulk",
                task="extraction",
                work_dir=batches_dir / "chunks",
                output_jsonl=batches_dir / "results_35_l0l4.jsonl",
                guard=guard,
                genai_client=genai_raw,
                pilot_p95_output_tokens=700,
                job_state_path=job_state_path,
                on_checkpoint=_ckpt_cb,
            )
        elif m == "gemini-4-hydrogen":
            items = _make_l0_l4_items(h_paired, m, "h_goldmg")
            submit_and_collect_model_batches(
                items=items,
                model=m,
                purpose="masking_gap",
                task="extraction",
                work_dir=batches_dir / "chunks",
                output_jsonl=batches_dir / "results_h_l0l4.jsonl",
                guard=guard,
                genai_client=genai_raw,
                pilot_p95_output_tokens=1000,
                job_state_path=job_state_path,
                on_checkpoint=_ckpt_cb,
            )
            reid_items = _make_l4_reid_items(
                active_audit[: min(200, len(active_audit))], m, "reid_h"
            )
            submit_and_collect_model_batches(
                items=reid_items,
                model=m,
                purpose="reid_batch",
                task="reid",
                work_dir=batches_dir / "chunks",
                output_jsonl=batches_dir / "results_h_l4reid.jsonl",
                guard=guard,
                genai_client=genai_raw,
                pilot_p95_output_tokens=500,
                job_state_path=job_state_path,
                on_checkpoint=_ckpt_cb,
            )
        elif m == "gemini-4-neon":
            items = _make_l0_l4_items(valid_gold, m, "neon_gold", conds=("L0", "L4"))
            submit_and_collect_model_batches(
                items=items,
                model=m,
                purpose="gold",
                task="extraction",
                work_dir=batches_dir / "chunks",
                output_jsonl=batches_dir / "results_neon_gold.jsonl",
                guard=guard,
                genai_client=genai_raw,
                pilot_p95_output_tokens=1100,
                job_state_path=job_state_path,
                on_checkpoint=_ckpt_cb,
            )

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(_run_model, m)
            for m in (
                "gemini-3.1-flash-lite",
                "gemini-3.5-flash-lite",
                "gemini-4-hydrogen",
                "gemini-4-neon",
            )
        ]
        for fut in as_completed(futs):
            fut.result()

    ckpt_gcs.sync_up_paths(
        [
            "llm_ledger.sqlite",
            "batches/results_31_l0l4.jsonl",
            "batches/results_31_l4reid.jsonl",
            "batches/results_35_l0l4.jsonl",
            "batches/results_h_l0l4.jsonl",
            "batches/results_h_l4reid.jsonl",
            "batches/results_neon_gold.jsonl",
        ]
    )

    # ================= STAGE D: Statistical Audit, Backtests, BQ Load & Exports =================
    ckpt_gcs.write_status("stage_d_evaluation", {"spent_usd": round(ledger.summary().spent_usd, 4)})

    prices_dir = data_dir / "prices"
    tickers = sorted({str(f["ticker"]) for f in all_unique_filings if f.get("ticker")})
    bars_by_ticker: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs_p = {
            pool.submit(
                fetch_daily_bars, t, cache_dir=prices_dir, skip_stooq=True, throttle_sec=0.05
            ): t
            for t in tickers
        }
        for fut in as_completed(futs_p):
            t = futs_p[fut]
            bars_by_ticker[t] = fut.result().bars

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

    def _load_jsonl(p: Path) -> list[dict[str, Any]]:
        if not p.exists():
            return []
        return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    def _parse_scored(
        rows: list[dict[str, Any]],
        prefix: str,
    ) -> tuple[list[SignalObservation], dict[str, dict[str, float]], dict[str, Any]]:
        obs: list[SignalObservation] = []
        counts: dict[tuple[str, str], dict[str, int]] = {}
        parsed_map: dict[str, Any] = {}
        for r in rows:
            if r.get("error"):
                continue
            key = str(r.get("key", ""))
            if not key.startswith(prefix + "::"):
                continue
            parts = key.split("::")
            if len(parts) != 3:
                continue
            _, accn, cond = parts
            f = all_by_accn.get(accn)
            if f is None:
                continue
            try:
                ext = parse_extraction_json(str(r.get("text", "")))
            except Exception:
                continue
            parsed_map[key] = ext
            fb = "10-K" if str(f["form"]).startswith("10-K") else "10-Q"

            # L0 scored against raw XBRL dollars; L4 scored against scale-invariant XBRL ratios
            xd = f["xbrl"]
            xbrl = AsFiledXbrlMetrics(
                accession_number=accn,
                revenue=xd["revenue"],
                operating_income=xd["operating_income"],
                cash_and_equivalents=xd["cash_and_equivalents"],
                total_debt=xd["total_debt"],
            )
            if cond == "L0":
                from pit_alpha.verify.xbrl_crosscheck import crosscheck_extraction_against_xbrl

                for fb_k in ("overall", fb):
                    slot = counts.setdefault((cond, fb_k), {"tp": 0, "fp": 0, "fn": 0})
                    for chk in crosscheck_extraction_against_xbrl(ext, xbrl, rel_tol=0.02):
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
            elif cond == "L4" and accn in l4_dossier_objs:
                for fb_k in ("overall", fb):
                    slot = counts.setdefault((cond, fb_k), {"tp": 0, "fp": 0, "fn": 0})
                    for rchk in score_l4_ratio_fidelity(l4_dossier_objs[accn], xbrl):
                        if rchk.matched is None:
                            continue
                        if rchk.matched:
                            slot["tp"] += 1
                        elif rchk.xbrl_ratio is not None and rchk.l4_ratio is None:
                            slot["fn"] += 1
                        elif rchk.xbrl_ratio is None and rchk.l4_ratio is not None:
                            slot["fp"] += 1
                        else:
                            slot["fp"] += 1
                            slot["fn"] += 1

            ret = ex_21d.get(accn)
            if ret is not None:
                acc_d = date.fromisoformat(str(f["acceptance_date"]))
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

        f1_out: dict[str, dict[str, float]] = {}
        for cond in ("L0", "L4"):
            f1_out[cond] = {}
            for fb_k in ("overall", "10-K", "10-Q"):
                s = counts.get((cond, fb_k), {"tp": 0, "fp": 0, "fn": 0})
                tp, fp, fn = s["tp"], s["fp"], s["fn"]
                p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                rc = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                f1_out[cond][fb_k] = round((2 * p * rc) / (p + rc) if (p + rc) > 0 else 0.0, 4)
        return obs, f1_out, parsed_map

    r31 = _load_jsonl(batches_dir / "results_31_l0l4.jsonl")
    r35 = _load_jsonl(batches_dir / "results_35_l0l4.jsonl")
    rh = _load_jsonl(batches_dir / "results_h_l0l4.jsonl")
    rn = _load_jsonl(batches_dir / "results_neon_gold.jsonl")

    obs_31, f1_31_audit, parsed_31 = _parse_scored(r31, "audit31")
    obs_35, f1_35_audit, _ = _parse_scored(r35, "audit35")
    _, f1_31_gold, _ = _parse_scored(r31, "gold31")
    _, f1_35_gold, _ = _parse_scored(r35, "gold35")
    obs_h, f1_h_goldmg, _ = _parse_scored(rh, "h_goldmg")
    _, f1_n_gold, _ = _parse_scored(rn, "neon_gold")

    # Temporal DiD (L0 vs L4) on Flash-Lite models + Exploratory Hydrogen Masking-Gap (L0 vs L4)
    did_31 = compute_temporal_did(
        "gemini-3.1-flash-lite",
        obs_31,
        models_cfg,
        visible_cond="L0",
        masked_cond="L4",
        n_resamples=2000,
        seed=42,
    )
    did_35 = compute_temporal_did(
        "gemini-3.5-flash-lite",
        obs_35,
        models_cfg,
        visible_cond="L0",
        masked_cond="L4",
        n_resamples=2000,
        seed=42,
    )
    mg_h = compute_masking_gap(
        "gemini-4-hydrogen",
        obs_h,
        models_cfg,
        raw_cond="L0",
        masked_cond="L4",
        n_resamples=2000,
        seed=42,
    )

    def _eval_reid(rows: list[dict[str, Any]]) -> dict[str, Any]:
        preds: list[ReIdPrediction] = []
        for r in rows:
            if r.get("error"):
                continue
            parts = str(r.get("key", "")).split("::")
            if len(parts) != 3:
                continue
            _, accn, _ = parts
            f = all_by_accn.get(accn)
            if f is None:
                continue
            gt, gc = _parse_reid_response(str(r.get("text", "")))
            preds.append(
                ReIdPrediction(
                    accession_number=accn,
                    tier="L3",
                    true_ticker=str(f["ticker"]),
                    true_company=str(f["company_name"]),
                    guessed_ticker=gt,
                    guessed_company=gc,
                )
            )
        return {"n": len(preds), "top1_accuracy": round(evaluate_reid_accuracy(preds), 4)}

    reid_batch_31 = _eval_reid(_load_jsonl(batches_dir / "results_31_l4reid.jsonl"))
    reid_batch_h = _eval_reid(_load_jsonl(batches_dir / "results_h_l4reid.jsonl"))

    # Truncation robustness: compare mean |L0 - L4| forward_tone diff on high vs low retention
    trunc_high_ret: list[float] = []
    trunc_low_ret: list[float] = []
    for f in active_audit:
        accn = str(f["accession_number"])
        e0 = parsed_31.get(f"audit31::{accn}::L0")
        e4 = parsed_31.get(f"audit31::{accn}::L4")
        if e0 is not None and e4 is not None:
            ratio = float(f["retained_tokens"]) / max(1.0, float(f["original_tokens"]))
            diff = abs(float(e0.forward_tone) - float(e4.forward_tone))
            if ratio >= 0.35:
                trunc_high_ret.append(diff)
            else:
                trunc_low_ret.append(diff)

    # Backtest parity & throughput on real 3.1-flash-lite L4 signal panel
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

    for key, ext in parsed_31.items():
        parts = key.split("::")
        if len(parts) == 3 and parts[2] == "L4":
            accn = parts[1]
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

    # Export Parquet tables & mirror to BigQuery via FREE Load Jobs
    write_parquet_records(
        [
            {
                "accession_number": str(f["accession_number"]),
                "cik": str(f["cik"]),
                "ticker": str(f["ticker"]),
                "form": str(f["form"]),
                "acceptance_date": str(f["acceptance_date"]),
                "window": str(f["window"]),
                "sector": str(f["sector"]),
                "size_tercile": str(f["size_tercile"]),
                "original_tokens": int(f["original_tokens"]),
                "retained_tokens": int(f["retained_tokens"]),
                "truncated_flag": bool(f["truncated_flag"]),
                "rf_included_flag": bool(f["rf_included_flag"]),
            }
            for f in active_audit
        ],
        pq_dir / "audit_filings.parquet",
    )

    ledger_rows: list[dict[str, Any]] = []
    conn = sqlite3.connect(data_dir / "llm_ledger.sqlite")
    try:
        for row in conn.execute(
            "SELECT created_utc, model, mode, purpose, prompt_tokens, cached_tokens, "
            "candidates_tokens, thoughts_tokens, cost_usd, request_id FROM llm_ledger"
        ).fetchall():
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
        write_parquet_records(ledger_rows, pq_dir / "llm_ledger.parquet")

    bq_tables: list[str] = []
    try:
        bq_tables = _load_bq_free_jobs(
            project_id=budget_cfg.gcp.project_id,
            dataset_id=budget_cfg.gcp.bq_dataset,
            bucket_name=budget_cfg.gcp.bucket,
            gcs_prefix=budget_cfg.gcp.gcs_prefix,
            parquet_dir=pq_dir,
        )
    except Exception as exc:
        _log(f"Warning: BigQuery load failed ({exc}); Parquet files remain preserved in GCS.")

    export_hf_parquet_bundle(
        out_dir=data_dir / "hf_export",
        temporal_did_rows=[asdict(did_31), asdict(did_35)],
        masking_gap_rows=[asdict(mg_h)],
        ladder_rows=stage_b_summary.get("passes", []),
    )
    export_site_payload(
        out_path=site_dir / "data" / "summary.json",
        temporal_did=[did_31, did_35],
        masking_gap=[mg_h],
        masking_ladder=None,
        backtest_bench=bench_rows,
    )

    clean_surv_path = data_dir / "survivorship_clean_report.json"
    clean_surv = (
        json.loads(clean_surv_path.read_text(encoding="utf-8")) if clean_surv_path.exists() else {}
    )

    final_results = {
        "completed_utc": datetime.now(UTC).isoformat(),
        "winning_l4_pass_idx": winning_pass,
        "stage_b_4tier_ladder": stage_b_summary,
        "corpus": {
            "active_audit_filings": len(active_audit),
            "gold_filings": len(valid_gold),
            "hydrogen_paired_filings": len(h_paired),
            "form_counts_audit": dict(Counter(f["form"] for f in active_audit)),
            "window_counts_audit": dict(Counter(f["window"] for f in active_audit)),
        },
        "temporal_did_l0_vs_l4": {
            "gemini-3.1-flash-lite": asdict(did_31),
            "gemini-3.5-flash-lite": asdict(did_35),
        },
        "hydrogen_masking_gap_l0_vs_l4": asdict(mg_h),
        "extraction_fidelity_f1": {
            "audit_31": f1_31_audit,
            "audit_35": f1_35_audit,
            "gold_31": f1_31_gold,
            "gold_35": f1_35_gold,
            "gold_hydrogen": f1_h_goldmg,
            "gold_neon": f1_n_gold,
        },
        "batch_l4_reid": {
            "gemini-3.1-flash-lite": reid_batch_31,
            "gemini-4-hydrogen": reid_batch_h,
        },
        "truncation_robustness": {
            "high_retention_n": len(trunc_high_ret),
            "high_retention_mean_abs_tone_diff": (
                round(float(np.mean(trunc_high_ret)), 4) if trunc_high_ret else None
            ),
            "low_retention_n": len(trunc_low_ret),
            "low_retention_mean_abs_tone_diff": (
                round(float(np.mean(trunc_low_ret)), 4) if trunc_low_ret else None
            ),
        },
        "survivorship_586_clean": clean_surv,
        "survivorship_audit_21d": asdict(surv_21d),
        "backtest_21d_10bps_l4": {
            "metrics": asdict(r_np.metrics),
            "max_parity_err": max_parity_err,
            "benchmarks": [asdict(b) for b in bench_rows],
        },
        "bigquery_tables_loaded": bq_tables,
        "ledger_final": ledger.summary().__dict__,
    }

    res_path = data_dir / "results" / "final_results.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(final_results, indent=2), encoding="utf-8")
    ckpt_gcs.upload_file(res_path, "results/final_results.json")
    ckpt_gcs.upload_file(site_dir / "data" / "summary.json", "results/site_summary.json")
    ckpt_gcs.upload_file(data_dir / "llm_ledger.sqlite", "llm_ledger.sqlite")
    ckpt_gcs.write_terminal("DONE.json", final_results)
    _log(f"ALL STAGES COMPLETE! Final Gemini spend: ${ledger.summary().spent_usd:.4f}")
