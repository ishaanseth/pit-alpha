"""Phase 3 Cloud Run Jobs PBO / CPCV / C++20 distributed walk-forward sweep runner."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pit_alpha.backtest.bench import benchmark_backends
from pit_alpha.backtest.engine import BacktestConfig, run_backtest
from pit_alpha.config import load_budget_config, repo_root
from pit_alpha.extract.parse import parse_extraction_json
from pit_alpha.prices.fetch import fetch_daily_bars
from pit_alpha.prices.returns import first_entry_trade_date
from pit_alpha.worker_main import GcsCheckpointer, _load_bq_free_jobs, _log

# 8 signal panels x 16,000 configs/panel = 128,000 walk-forward strategy configurations
PANELS: tuple[tuple[str, str, str, str], ...] = (
    ("gemini-3.1-flash-lite", "L0", "results_31_l0l4.jsonl", "audit31"),
    ("gemini-3.1-flash-lite", "L4", "results_31_l0l4.jsonl", "audit31"),
    ("gemini-3.5-flash-lite", "L0", "results_35_l0l4.jsonl", "audit35"),
    ("gemini-3.5-flash-lite", "L4", "results_35_l0l4.jsonl", "audit35"),
    ("gemini-3.7-flash", "L0", "results_gemini_3_7_flash_audit.jsonl", "audit_gemini_3_7_flash"),
    ("gemini-3.7-flash", "L4", "results_gemini_3_7_flash_audit.jsonl", "audit_gemini_3_7_flash"),
    ("gemini-3.8-flash", "L0", "results_gemini_3_8_flash_audit.jsonl", "audit_gemini_3_8_flash"),
    ("gemini-3.8-flash", "L4", "results_gemini_3_8_flash_audit.jsonl", "audit_gemini_3_8_flash"),
)

HOLDING_GRID = (5, 10, 15, 21, 30, 42, 63, 90)
QUANTILE_GRID = (0.05, 0.10, 0.20, 0.25, 0.35)
DELAY_GRID = (0, 1)
WMODE_GRID = (0, 1, 2, 3, 4, 5, 6, 7)
DECAY_GRID = (0.0, 5.0, 10.0, 21.0, 42.0)
COST_GRID = (0.0, 5.0, 10.0, 20.0, 50.0)

WMODE_NAMES = {
    0: "equal_ls",
    1: "signal_prop",
    2: "inv_vol_ls",
    3: "long_only",
    4: "short_only",
    5: "vol_filtered_ls",
    6: "mom_52w_overlay",
    7: "sector_demean_ls",
}


def build_config_grid() -> np.ndarray:
    """Return deterministic (16000, 6) float64 grid per panel."""
    rows: list[list[float]] = []
    for h in HOLDING_GRID:
        for q in QUANTILE_GRID:
            for d in DELAY_GRID:
                for wm in WMODE_GRID:
                    for hl in DECAY_GRID:
                        for c in COST_GRID:
                            rows.append([float(h), float(q), float(d), float(wm), float(hl), c])
    return np.asarray(rows, dtype=np.float64)


def run_pbo_prep() -> None:
    """Step 1 (1 task x 4 vCPU): build 8 aligned signal+price matrices & 4-way C++ benchmark."""
    root = repo_root()
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_budget_config()
    ckpt = GcsCheckpointer(cfg, data_dir)
    ckpt.check_locks()

    _log("Downloading cached audit pool and 4-model Batch JSONLs from GCS...")
    needed = [
        "audit/audit_pool.json",
        "batches/results_31_l0l4.jsonl",
        "batches/results_35_l0l4.jsonl",
        "batches/results_gemini_3_7_flash_audit.jsonl",
        "batches/results_gemini_3_8_flash_audit.jsonl",
        "results/site_summary.json",
    ]
    for rel in needed:
        ckpt.download_file(rel, data_dir / rel)

    audit_pool: list[dict[str, Any]] = json.loads(
        (data_dir / "audit" / "audit_pool.json").read_text(encoding="utf-8")
    )
    by_accn = {str(f["accession_number"]): f for f in audit_pool}
    tickers = sorted({str(f["ticker"]) for f in audit_pool if f.get("ticker")})

    prices_dir = data_dir / "prices"
    bars_by_ticker: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {
            pool.submit(
                fetch_daily_bars, t, cache_dir=prices_dir, skip_stooq=True, throttle_sec=0.02
            ): t
            for t in tickers
        }
        for fut in as_completed(futs):
            bars_by_ticker[futs[fut]] = fut.result().bars

    all_dates = sorted({b.trade_date for bars in bars_by_ticker.values() for b in bars})
    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    bt_tickers = sorted([t for t in tickers if bars_by_ticker.get(t)])
    tick_to_idx = {t: j for j, t in enumerate(bt_tickers)}
    n_days, n_assets = len(all_dates), len(bt_tickers)

    ret_mat = np.zeros((n_days, n_assets), dtype=np.float64)
    vol20_mat = np.full((n_days, n_assets), np.nan, dtype=np.float64)
    mom52_mat = np.full((n_days, n_assets), np.nan, dtype=np.float64)
    sec_by_tick: dict[str, str] = {}
    for f in audit_pool:
        if f.get("ticker"):
            sec_by_tick[str(f["ticker"])] = str(f.get("sector", "other"))
    uniq_secs = sorted(set(sec_by_tick.values()))
    sec_to_id = {s: i for i, s in enumerate(uniq_secs)}
    sector_arr = np.array(
        [sec_to_id.get(sec_by_tick.get(t, "other"), 0) for t in bt_tickers], dtype=np.int32
    )
    years = sorted({d.year for d in all_dates})
    yr_to_id = {y: i for i, y in enumerate(years)}
    year_idx = np.array([yr_to_id[d.year] for d in all_dates], dtype=np.int32)

    for tick, j in tick_to_idx.items():
        bars = bars_by_ticker.get(tick, [])
        opens = np.full(n_days, np.nan, dtype=np.float64)
        for k, b in enumerate(bars):
            di = date_to_idx.get(b.trade_date)
            if di is not None and b.adjusted_open > 0:
                opens[di] = b.adjusted_open
                if k + 1 < len(bars) and bars[k + 1].adjusted_open > 0:
                    ret_mat[di, j] = (bars[k + 1].adjusted_open - b.adjusted_open) / b.adjusted_open
        # Strictly point-in-time trailing 20d realized vol & 52-week-high ratio (up to day t)
        for t in range(20, n_days):
            win_r = ret_mat[t - 20 : t, j]
            if np.any(win_r != 0.0):
                vol20_mat[t, j] = float(np.std(win_r, ddof=1))
        for t in range(60, n_days):
            if np.isfinite(opens[t]):
                w_lo = max(0, t - 252)
                w_op = opens[w_lo : t + 1]
                fin = w_op[np.isfinite(w_op)]
                if fin.size >= 20:
                    hi52 = float(np.max(fin))
                    if hi52 > 0:
                        # Normalized distance to 52w high in [-1, 1] (tickforge Round 66)
                        mom52_mat[t, j] = 2.0 * (opens[t] / hi52) - 1.0

    # Precompute entry dates per accession
    entry_by_accn: dict[str, int] = {}
    for accn, f in by_accn.items():
        tick = str(f.get("ticker", ""))
        bars = bars_by_ticker.get(tick, [])
        if not bars:
            continue
        acc_utc = datetime.fromisoformat(str(f["acceptance_utc"]))
        ed = first_entry_trade_date(acc_utc, [b.trade_date for b in bars])
        if ed is not None and ed in date_to_idx:
            entry_by_accn[accn] = date_to_idx[ed]

    # Build 8 aligned signal matrices (8 x T x N)
    sig_stack = np.full((len(PANELS), n_days, n_assets), np.nan, dtype=np.float64)
    cache_parsed: dict[str, list[dict[str, Any]]] = {}
    for p_idx, (_m, cond, fname, prefix) in enumerate(PANELS):
        if fname not in cache_parsed:
            p = data_dir / "batches" / fname
            cache_parsed[fname] = [
                json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()
            ]
        for r in cache_parsed[fname]:
            if r.get("error"):
                continue
            parts = str(r.get("key", "")).split("::")
            if len(parts) != 3 or parts[0] != prefix or parts[2] != cond:
                continue
            accn = parts[1]
            di = entry_by_accn.get(accn)
            f = by_accn.get(accn)
            if di is None or f is None:
                continue
            ji = tick_to_idx.get(str(f.get("ticker", "")))
            if ji is None:
                continue
            try:
                ext = parse_extraction_json(str(r.get("text", "")))
                sig_stack[p_idx, di, ji] = float(ext.forward_tone)
            except Exception:
                continue

    # Verify exact C++20 vs NumPy/Polars/pandas 4-way parity & benchmark
    sig_ref = sig_stack[1]  # gemini-3.1-flash-lite L4
    cfg_21_10 = BacktestConfig(holding_days=21, cost_bps=10.0, quantile=0.20, n_trials=12)
    r_np = run_backtest(sig_ref, ret_mat, cfg_21_10, backend="numpy")
    r_cpp = run_backtest(sig_ref, ret_mat, cfg_21_10, backend="cpp")
    r_pd = run_backtest(sig_ref, ret_mat, cfg_21_10, backend="pandas")
    r_pl = run_backtest(sig_ref, ret_mat, cfg_21_10, backend="polars")
    max_err_cpp = float(np.max(np.abs(r_np.net_returns - r_cpp.net_returns)))
    max_err_all = float(
        max(
            max_err_cpp,
            np.max(np.abs(r_np.net_returns - r_pd.net_returns)),
            np.max(np.abs(r_np.net_returns - r_pl.net_returns)),
        )
    )
    if max_err_all > 1e-9:
        raise RuntimeError(f"4-way backend parity FAILED: max_err={max_err_all}")

    bench_rows = benchmark_backends(sig_ref, ret_mat, backends=("cpp", "numpy", "polars", "pandas"))
    cpp_bench = {
        "max_parity_err_cpp_vs_numpy": max_err_cpp,
        "max_parity_err_4way": max_err_all,
        "benchmarks": [asdict(b) for b in bench_rows],
    }
    _log(f"4-way parity OK (err={max_err_all:.2e}); benchmarks={cpp_bench['benchmarks']}")

    pbo_dir = data_dir / "pbo"
    pbo_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        pbo_dir / "sweep_inputs.npz",
        sig_stack=sig_stack,
        ret_mat=ret_mat,
        vol20_mat=vol20_mat,
        mom52_mat=mom52_mat,
        sector_arr=sector_arr,
        year_idx=year_idx,
    )
    (pbo_dir / "cpp_benchmark.json").write_text(
        json.dumps(cpp_bench, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    ckpt.sync_up_paths(["pbo/sweep_inputs.npz", "pbo/cpp_benchmark.json"])
    _log(f"pbo-prep DONE: shape=({len(PANELS)}, {n_days}, {n_assets})")


def run_pbo_shard() -> None:
    """Step 2 (50 parallel Cloud Run Job tasks x 4 vCPU = 200 vCPUs): run C++20 sweep shard."""
    import pit_alpha_core  # type: ignore[import-not-found]

    task_idx = int(os.environ.get("CLOUD_RUN_TASK_INDEX", "0"))
    task_cnt = int(os.environ.get("CLOUD_RUN_TASK_COUNT", "50"))

    root = repo_root()
    data_dir = root / "data"
    pbo_dir = data_dir / "pbo"
    pbo_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_budget_config()
    ckpt = GcsCheckpointer(cfg, data_dir)
    ckpt.check_locks()

    ckpt.download_file("pbo/sweep_inputs.npz", pbo_dir / "sweep_inputs.npz")
    npz = np.load(pbo_dir / "sweep_inputs.npz")
    sig_stack = npz["sig_stack"]
    ret_mat = npz["ret_mat"]
    vol20_mat = npz["vol20_mat"]
    mom52_mat = npz["mom52_mat"]
    sector_arr = npz["sector_arr"]
    year_idx = npz["year_idx"]

    grid_16k = build_config_grid()
    n_per_panel = grid_16k.shape[0]
    total_configs = len(PANELS) * n_per_panel

    # Contiguous shard slice of [0, total_configs)
    start = (task_idx * total_configs) // task_cnt
    end = ((task_idx + 1) * total_configs) // task_cnt
    t0 = time.perf_counter()
    _log(f"Shard {task_idx}/{task_cnt}: evaluating configs [{start}, {end}) ({end - start} rows)")

    out_cols: dict[str, list[Any]] = {
        "panel_id": [],
        "model": [],
        "condition": [],
        "config_idx": [],
        "holding_days": [],
        "quantile": [],
        "delay_days": [],
        "weight_mode": [],
        "decay_hl": [],
        "cost_bps": [],
        "gross_sharpe": [],
        "net_sharpe": [],
        "net_sharpe_1_5x": [],
        "net_sharpe_2x": [],
        "ann_return": [],
        "ann_vol": [],
        "max_drawdown": [],
        "ann_turnover": [],
        "calmar": [],
        "nw_tstat": [],
        "nw_pvalue": [],
        "pct_pos_years": [],
        "half1_sharpe": [],
        "half2_sharpe": [],
    }
    for b in range(16):
        out_cols[f"blk_{b:02d}"] = []

    for p_idx, (model, cond, _fn, _pref) in enumerate(PANELS):
        p_start = p_idx * n_per_panel
        p_end = p_start + n_per_panel
        lo = max(start, p_start)
        hi = min(end, p_end)
        if lo >= hi:
            continue
        local_lo = lo - p_start
        local_hi = hi - p_start
        sub_cfgs = np.ascontiguousarray(grid_16k[local_lo:local_hi], dtype=np.float64)
        metrics_2d, blocks_2d = pit_alpha_core.run_sweep_shard_cpp(
            np.ascontiguousarray(sig_stack[p_idx], dtype=np.float64),
            np.ascontiguousarray(ret_mat, dtype=np.float64),
            np.ascontiguousarray(vol20_mat, dtype=np.float64),
            np.ascontiguousarray(mom52_mat, dtype=np.float64),
            np.ascontiguousarray(sector_arr, dtype=np.int32),
            np.ascontiguousarray(year_idx, dtype=np.int32),
            sub_cfgs,
            16,
        )
        k_rows = hi - lo
        out_cols["panel_id"].extend([p_idx] * k_rows)
        out_cols["model"].extend([model] * k_rows)
        out_cols["condition"].extend([cond] * k_rows)
        out_cols["config_idx"].extend(range(local_lo, local_hi))
        out_cols["holding_days"].extend(sub_cfgs[:, 0].astype(np.int32).tolist())
        out_cols["quantile"].extend(sub_cfgs[:, 1].tolist())
        out_cols["delay_days"].extend(sub_cfgs[:, 2].astype(np.int32).tolist())
        out_cols["weight_mode"].extend(
            [WMODE_NAMES[int(w)] for w in sub_cfgs[:, 3].astype(np.int32)]
        )
        out_cols["decay_hl"].extend(sub_cfgs[:, 4].tolist())
        out_cols["cost_bps"].extend(sub_cfgs[:, 5].tolist())

        m_names = (
            "gross_sharpe",
            "net_sharpe",
            "net_sharpe_1_5x",
            "net_sharpe_2x",
            "ann_return",
            "ann_vol",
            "max_drawdown",
            "ann_turnover",
            "calmar",
            "nw_tstat",
            "nw_pvalue",
            "pct_pos_years",
            "half1_sharpe",
            "half2_sharpe",
        )
        for ci_m, col_name in enumerate(m_names):
            out_cols[col_name].extend(metrics_2d[:, ci_m].tolist())
        for b in range(16):
            out_cols[f"blk_{b:02d}"].extend(blocks_2d[:, b].tolist())

    shard_dir = pbo_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_path = shard_dir / f"shard_{task_idx:03d}.parquet"
    pq.write_table(pa.Table.from_pydict(out_cols), shard_path, compression="snappy")
    ckpt.upload_file(shard_path, f"pbo/shards/shard_{task_idx:03d}.parquet")
    elapsed = time.perf_counter() - t0
    _log(
        f"Shard {task_idx:03d} DONE in {elapsed:.2f}s "
        f"({(end - start) / max(1e-6, elapsed):.1f} configs/s)"
    )


def run_pbo_agg() -> None:
    """Step 3 (1 task x 8 vCPU): merge 128k shards, run 1.65B CPCV paths + 20k CBB + BQ load."""
    import pit_alpha_core  # type: ignore[import-not-found]

    root = repo_root()
    data_dir = root / "data"
    pbo_dir = data_dir / "pbo"
    shard_dir = pbo_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_budget_config()
    ckpt = GcsCheckpointer(cfg, data_dir)
    ckpt.check_locks()

    ckpt.download_file("pbo/sweep_inputs.npz", pbo_dir / "sweep_inputs.npz")
    ckpt.download_file("pbo/cpp_benchmark.json", pbo_dir / "cpp_benchmark.json")
    ckpt.download_file("results/site_summary.json", data_dir / "results" / "site_summary.json")

    # Download all shards from GCS
    prefix = f"{ckpt.state_prefix}/pbo/shards/"
    tables: list[pa.Table] = []
    for blob in ckpt.client.list_blobs(ckpt.bucket_name, prefix=prefix):
        if not blob.name.endswith(".parquet"):
            continue
        dest = shard_dir / Path(blob.name).name
        blob.download_to_filename(str(dest))
        tables.append(pq.read_table(dest))
    if not tables:
        raise RuntimeError("No PBO shards found in GCS!")

    full_tbl = pa.concat_tables(tables)
    total_configs = full_tbl.num_rows
    _log(f"Merged {len(tables)} shards -> {total_configs:,} walk-forward configurations.")

    npz = np.load(pbo_dir / "sweep_inputs.npz")
    sig_stack = npz["sig_stack"]
    ret_mat = npz["ret_mat"]
    cpp_bench = json.loads((pbo_dir / "cpp_benchmark.json").read_text(encoding="utf-8"))

    # Write full 128k surface (without raw blk_* columns to keep BQ lean) + load to BigQuery
    bq_cols = [c for c in full_tbl.column_names if not c.startswith("blk_")]
    pq_dir = data_dir / "pbo_bq"
    pq_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(full_tbl.select(bq_cols), pq_dir / "pbo_sweep_surface.parquet")

    df_dict = full_tbl.to_pydict()
    panel_ids = np.asarray(df_dict["panel_id"], dtype=np.int32)
    net_sh = np.asarray(df_dict["net_sharpe"], dtype=np.float64)
    net_sh15 = np.asarray(df_dict["net_sharpe_1_5x"], dtype=np.float64)
    net_sh20 = np.asarray(df_dict["net_sharpe_2x"], dtype=np.float64)
    nw_p = np.asarray(df_dict["nw_pvalue"], dtype=np.float64)
    pct_pos = np.asarray(df_dict["pct_pos_years"], dtype=np.float64)
    h_arr = np.asarray(df_dict["holding_days"], dtype=np.int32)
    q_arr = np.asarray(df_dict["quantile"], dtype=np.float64)
    c_arr = np.asarray(df_dict["cost_bps"], dtype=np.float64)
    d_arr = np.asarray(df_dict["delay_days"], dtype=np.int32)
    wm_list = df_dict["weight_mode"]

    blk_mat = np.column_stack(
        [np.asarray(df_dict[f"blk_{b:02d}"], dtype=np.float64) for b in range(16)]
    )

    bonf_bar = 0.05 / float(max(1, total_configs))
    panel_summaries: list[dict[str, Any]] = []
    heatmaps: dict[str, Any] = {}
    total_cpcv_evals = 0

    for p_idx, (model, cond, _fn, _pref) in enumerate(PANELS):
        mask = panel_ids == p_idx
        sub_blk = np.ascontiguousarray(blk_mat[mask], dtype=np.float64)
        sub_ns = net_sh[mask]
        sub_ns15 = net_sh15[mask]
        sub_ns20 = net_sh20[mask]
        sub_nwp = nw_p[mask]
        sub_pos = pct_pos[mask]
        sub_h = h_arr[mask]
        sub_q = q_arr[mask]
        sub_c = c_arr[mask]
        sub_d = d_arr[mask]
        sub_wm = [wm_list[i] for i in np.flatnonzero(mask)]

        t0 = time.perf_counter()
        cpcv = pit_alpha_core.compute_cpcv_pbo_cpp(sub_blk)
        cpcv_sec = time.perf_counter() - t0
        total_cpcv_evals += int(cpcv["total_evaluations"])

        # Top IS configuration -> run 20,000-draw 6-month Circular Block Bootstrap (tickforge bar)
        best_local = int(np.argmax(sub_ns))
        best_h = int(sub_h[best_local])
        best_q = float(sub_q[best_local])
        best_c = float(sub_c[best_local])
        _, best_net_ret, _ = pit_alpha_core.run_backtest_cpp(
            np.ascontiguousarray(sig_stack[p_idx], dtype=np.float64),
            np.ascontiguousarray(ret_mat, dtype=np.float64),
            best_h,
            best_c,
            best_q,
        )
        cbb = pit_alpha_core.circular_block_bootstrap_cpp(
            np.ascontiguousarray(best_net_ret, dtype=np.float64), 126, 20000, 42 + p_idx
        )

        # tickforge METHOD.md Section 4 pass count (Bonferroni + 1.5x cost survival + >50% yrs)
        tf_pass_mask = (sub_ns > 0.0) & (sub_pos > 0.5) & (sub_nwp < bonf_bar) & (sub_ns15 > 0.0)
        cost15_surv = float(np.mean(sub_ns15 > 0.0))
        cost20_surv = float(np.mean(sub_ns20 > 0.0))

        # 2D (holding_days x quantile) mean Net Sharpe heatmap at 10 bps, delay=0
        hm_grid: list[list[float]] = []
        for hv in HOLDING_GRID:
            row_vals: list[float] = []
            for qv in QUANTILE_GRID:
                cell = (sub_h == hv) & (np.abs(sub_q - qv) < 1e-6) & (sub_c == 10.0) & (sub_d == 0)
                val = float(np.mean(sub_ns[cell])) if np.any(cell) else 0.0
                row_vals.append(round(val, 4))
            hm_grid.append(row_vals)
        panel_key = f"{model}::{cond}"
        heatmaps[panel_key] = {
            "holding_days": list(HOLDING_GRID),
            "quantiles": list(QUANTILE_GRID),
            "mean_net_sharpe_10bps": hm_grid,
        }

        panel_summaries.append(
            {
                "panel_key": panel_key,
                "model": model,
                "condition": cond,
                "n_configs": int(sub_blk.shape[0]),
                "n_cpcv_splits": int(cpcv["n_splits"]),
                "cpcv_evaluations": int(cpcv["total_evaluations"]),
                "cpcv_elapsed_sec": round(cpcv_sec, 3),
                "pbo": round(float(cpcv["pbo"]), 4),
                "prob_loss_oos": round(float(cpcv["prob_loss_oos"]), 4),
                "mean_is_sharpe": round(float(cpcv["mean_is_sharpe"]), 4),
                "mean_oos_sharpe": round(float(cpcv["mean_oos_sharpe"]), 4),
                "sharpe_degradation": round(float(cpcv["sharpe_degradation"]), 4),
                "logit_hist_bins": [int(x) for x in cpcv["logit_hist_bins"]],
                "best_is_sharpe": round(float(sub_ns[best_local]), 4),
                "best_is_config": {
                    "holding_days": best_h,
                    "quantile": best_q,
                    "delay_days": int(sub_d[best_local]),
                    "weight_mode": sub_wm[best_local],
                    "cost_bps": best_c,
                },
                "best_cbb_pvalue_20k": round(float(cbb["p_value_one_sided"]), 5),
                "tickforge_bonf_pass_count": int(np.sum(tf_pass_mask)),
                "cost_1_5x_survival_rate": round(cost15_surv, 4),
                "cost_2_0x_survival_rate": round(cost20_surv, 4),
            }
        )
        _log(
            f"CPCV {panel_key}: PBO={cpcv['pbo']:.1%} "
            f"IS={cpcv['mean_is_sharpe']:.2f} -> OOS={cpcv['mean_oos_sharpe']:.2f} "
            f"CBB_p={cbb['p_value_one_sided']:.4f} ({cpcv_sec:.2f}s)"
        )

    # Save panel summary Parquet & load both tables to BigQuery via FREE Load Jobs
    pq.write_table(
        pa.Table.from_pylist(
            [
                {k: v for k, v in row.items() if k not in ("logit_hist_bins", "best_is_config")}
                for row in panel_summaries
            ]
        ),
        pq_dir / "pbo_panel_summary.parquet",
    )
    bq_loaded = _load_bq_free_jobs(
        project_id=cfg.gcp.project_id,
        dataset_id=cfg.gcp.bq_dataset,
        bucket_name=cfg.gcp.bucket,
        gcs_prefix=cfg.gcp.gcs_prefix,
        parquet_dir=pq_dir,
    )

    pbo_payload: dict[str, Any] = {
        "completed_utc": datetime.now(UTC).isoformat(),
        "total_configs": total_configs,
        "total_cpcv_evaluations": total_cpcv_evals,
        "cpcv_blocks": 16,
        "cpcv_splits_per_panel": 12870,
        "bonferroni_bar": bonf_bar,
        "cbb_draws": 20000,
        "cbb_block_days": 126,
        "cpp_benchmark": cpp_bench,
        "panels": panel_summaries,
        "heatmaps": heatmaps,
        "bigquery_tables_loaded": bq_loaded,
    }

    # Merge into site/data/summary.json (schema v2.1)
    summary_path = data_dir / "results" / "site_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["schema_version"] = "2.1"
    summary["pbo_cpcv_v3"] = pbo_payload
    summary["backtest_21d_10bps_l4"]["benchmarks"] = cpp_bench["benchmarks"]
    summary["backtest_21d_10bps_l4"]["max_parity_err"] = cpp_bench["max_parity_err_4way"]
    summary["bigquery_tables_loaded"] = sorted(
        set(summary.get("bigquery_tables_loaded", [])) | set(bq_loaded)
    )

    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (pbo_dir / "pbo_results.json").write_text(
        json.dumps(pbo_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    ckpt.sync_up_paths(["results/site_summary.json", "pbo/pbo_results.json"])
    ckpt.write_terminal("DONE_PBO.json", pbo_payload)
    _log(
        f"pbo-agg COMPLETE: {total_configs:,} configs, "
        f"{total_cpcv_evals:,} CPCV evals, BQ={bq_loaded}"
    )
