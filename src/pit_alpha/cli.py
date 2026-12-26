"""Typer CLI entry point for PIT-Alpha (`pit`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import typer

from pit_alpha.backtest.bench import benchmark_backends
from pit_alpha.config import load_budget_config, repo_root
from pit_alpha.infra.lock import assert_not_locked
from pit_alpha.llm.ledger import SQLiteLedger

app = typer.Typer(help="PIT-Alpha: Point-in-time SEC EDGAR benchmark and leakage audit.")


def _check_local_locks(local_lock_root: Path | None = None) -> None:
    cfg = load_budget_config()
    if local_lock_root is not None:
        assert_not_locked(cfg.gcp.lock_sentinels, local_root=local_lock_root)


@app.command("budget-status")
def budget_status(
    ledger_path: Path = typer.Option(
        Path("data/llm_ledger.sqlite"),
        help="Path to local SQLite Gemini ledger.",
    ),
) -> None:
    """Print current local Gemini ledger spend vs. $30.00 hard cap."""
    _check_local_locks()
    cfg = load_budget_config()
    ledger = SQLiteLedger(ledger_path)
    s = ledger.summary()
    typer.echo(
        f"spent=${s.spent_usd:.4f} | in_flight=${s.in_flight_usd:.4f} | "
        f"live=${s.live_spent_usd:.4f}/{cfg.gemini.dev_live_cap_usd:.2f} | "
        f"cap=${cfg.gemini.total_cap_usd:.2f} | calls={s.total_calls}"
    )


@app.command("backtest-bench")
def backtest_bench(
    n_days: int = typer.Option(120, help="Number of synthetic trading days."),
    n_assets: int = typer.Option(25, help="Number of synthetic assets."),
) -> None:
    """Benchmark NumPy, pandas, and Polars backtest backends in configs/sec."""
    _check_local_locks()
    rng = np.random.default_rng(7)
    signals = rng.uniform(-1.0, 1.0, size=(n_days, n_assets))
    signals[rng.random(size=(n_days, n_assets)) < 0.7] = np.nan
    returns = rng.normal(0.0003, 0.015, size=(n_days, n_assets))
    rows = benchmark_backends(signals, returns)
    for row in rows:
        typer.echo(
            f"{row.backend:8s} | configs={row.n_configs:2d} | "
            f"elapsed={row.elapsed_sec:.4f}s | {row.configs_per_sec:.1f} configs/sec"
        )


@app.command("vertical-slice")
def vertical_slice() -> None:
    """Run the $0 offline local vertical-slice MVP over tests/fixtures/edgar/."""
    _check_local_locks()
    from pit_alpha.vertical_slice import run_local_vertical_slice

    summary = run_local_vertical_slice(repo_root() / "tests" / "fixtures" / "edgar")
    typer.echo(
        f"vertical-slice OK | filings={summary['n_filings']} | "
        f"gemini_spend=${summary['gemini_live_spend_usd']:.2f} | "
        f"l3_reid={summary['l3_top1_reid']:.1%} [synthetic/fixture-only] "
        f"(gate_passed={summary['l3_gate_passed']}) | "
        f"did_31={summary['did_delta_ic']:.4f} | "
        f"g4_masking_gap={summary['g4_masking_gap']:.4f} | "
        f"max_backend_parity_err={summary['max_backend_parity_err']:.2e}"
    )


@app.command("ingest-prep")
def ingest_prep(
    user_agent: str = typer.Option(
        "",
        envvar="SEC_USER_AGENT",
        help="SEC fair-access User-Agent ('Name email@domain').",
    ),
    target_gold: int = typer.Option(60, help="Number of stratified gold filings to collect."),
    max_issuers: int = typer.Option(120, help="Max frozen-universe issuers to scan."),
) -> None:
    """Run $0 real SEC EDGAR ingestion, Stooq->Yahoo prices, gold_manifest.csv, and dry-run cost."""
    import json

    from pit_alpha.config import load_models_config, load_pricing_config, load_universe_config
    from pit_alpha.edgar.client import EdgarClient
    from pit_alpha.edgar.ingest import ingest_real_prep_and_gold_manifest

    _check_local_locks()
    root = repo_root()
    data_dir = root / "data"
    client = EdgarClient(user_agent=user_agent, cache_dir=data_dir / "edgar_cache")
    try:
        report = ingest_real_prep_and_gold_manifest(
            client=client,
            universe_cfg=load_universe_config(),
            pricing_cfg=load_pricing_config(),
            models_cfg=load_models_config(),
            budget_cfg=load_budget_config(),
            data_dir=data_dir,
            gold_manifest_path=root / "gold" / "gold_manifest.csv",
            target_gold_filings=target_gold,
            max_issuers_to_scan=max_issuers,
        )
        typer.echo(json.dumps(report, indent=2, sort_keys=True))
    finally:
        client.close()


@app.command("survivorship-dry-run")
def survivorship_dry_run(
    user_agent: str = typer.Option(
        "",
        envvar="SEC_USER_AGENT",
        help="SEC fair-access User-Agent ('Name email@domain').",
    ),
) -> None:
    """Run $0 price-coverage & survivorship dry-run across all 600 frozen 2022-12-31 issuers."""
    import json

    from pit_alpha.config import load_universe_config
    from pit_alpha.edgar.client import EdgarClient
    from pit_alpha.edgar.ingest import run_survivorship_coverage_600

    _check_local_locks()
    root = repo_root()
    data_dir = root / "data"
    client = EdgarClient(user_agent=user_agent, cache_dir=data_dir / "edgar_cache")
    try:
        report = run_survivorship_coverage_600(
            client=client,
            universe_cfg=load_universe_config(),
            data_dir=data_dir,
        )
        typer.echo(json.dumps(report, indent=2, sort_keys=True))
    finally:
        client.close()


@app.command("dry-run-cost")
def dry_run_cost() -> None:
    """Print the saved dry-run Gemini cost estimate computed from real ingested token counts."""
    import json

    _check_local_locks()
    report_path = repo_root() / "data" / "dry_run_report.json"
    if not report_path.exists():
        typer.echo("No data/dry_run_report.json found. Run `pit ingest-prep` first.", err=True)
        raise typer.Exit(code=1)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    typer.echo(json.dumps(report.get("dry_run_cost", {}), indent=2, sort_keys=True))


@app.command("worker-run")
def worker_run() -> None:
    """Run Stages B-D remotely inside the GCP Spot worker container."""
    from pit_alpha.worker_main import run_remote_worker

    run_remote_worker()


@app.command("worker-expand")
def worker_expand() -> None:
    """Run Part 1 multi-model discovery, Batch expansion, and v2.0 stats on GCP Spot VM."""
    from pit_alpha.worker_expand import run_remote_expansion

    run_remote_expansion()


@app.command("pbo-prep")
def pbo_prep() -> None:
    """Build aligned 8-panel signal/price matrices & 4-way C++ benchmark on Cloud Run."""
    from pit_alpha.pbo_runner import run_pbo_prep

    run_pbo_prep()


@app.command("pbo-shard")
def pbo_shard() -> None:
    """Run one parallel C++20 walk-forward sweep shard on Cloud Run Jobs."""
    from pit_alpha.pbo_runner import run_pbo_shard

    run_pbo_shard()


@app.command("pbo-agg")
def pbo_agg() -> None:
    """Merge 128k shards, compute 1.65B CPCV/PBO paths + 20k CBB, and load BigQuery."""
    from pit_alpha.pbo_runner import run_pbo_agg

    run_pbo_agg()


def main() -> None:
    app()
