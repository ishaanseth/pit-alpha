# PIT-Alpha

Point-in-time SEC EDGAR 10-K/10-Q extraction benchmark, four-tier identity-blinding audit (`L0` -> `L4`), multi-model temporal Difference-in-Differences leakage evaluation, and vectorized backtest suite across **nine Gemini 3.x and Gemini 4 models**.

> **Live Dashboard:** https://ishaanseth.github.io/pit-alpha/ · **Raw Data:** [site/data/summary.json](site/data/summary.json) · **Design & Budget:** [ARCHITECTURE.md](ARCHITECTURE.md), [COST_GUARDRAILS.md](COST_GUARDRAILS.md)

## Empirical Headline Results (v2.0, 9 Models)

### 1. Multi-Model Leaderboard (`n=42` Identical Gold Filings + `n=200` L4 Re-ID Probe)

All models were discovered live via `models.list()` on `2026-12-26` (`gemini-3.1-flash-lite`, `gemini-3.5-flash-lite`, `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-3.8-flash`, `gemini-helium`, `gemini-4-hydrogen`, `gemini-4-neon`, `gemini-4-carbon`; `gemini-4-helium` also exposed as an alias, `gemini-4-argon` kept on retired/denylist policy). Every model's Gold F1 is evaluated strictly on the identical `n=42` filings with `2,000`-resample firm-clustered 95% bootstrap CIs: `L0 F1` measures raw as-filed XBRL dollar extraction, while `L4 F1` measures per-model blinded signal extraction fidelity (the shared upstream L4 anonymizer ratio ceiling `0.5043` — `0.5692` 10-K / `0.4200` 10-Q — is reported separately).

| Model | Think | Batch $/100 L0 | L0 XBRL F1 (10-K / 10-Q) | L4 Signal F1 (10-K / 10-Q) | Tone $r$ | L4 Re-ID (`n=200`) | Pareto |
|---|---|---:|---:|---:|---:|---:|---|
| **`gemini-4-hydrogen`** | `low` | `$0.94` | **`0.5566`** (`0.452 / 0.680`) | `0.9643` (`0.969 / 0.958`) | `0.599` | `64.8%` | **L0** |
| `gemini-helium` | `low` | `$0.94` | `0.5556` (`0.466 / 0.660`) | `0.9583` (`0.958 / 0.958`) | `0.627` | `57.0%` | — |
| `gemini-4-neon` | `low` | `$1.88` | `0.5514` (`0.452 / 0.667`) | `0.9583` (`0.948 / 0.972`) | `0.657` | `49.0%` | — |
| `gemini-4-carbon` | `low` | `$2.50` | `0.5507` (`0.446 / 0.674`) | `0.9701` (`0.979 / 0.958`) | `0.608` | **`71.5%`** | — |
| **`gemini-3.8-flash`** | `low` | `$0.47` | `0.5403` (`0.456 / 0.639`) | **`0.9940`** (`1.000 / 0.986`) | `0.585` | `46.0%` | **L0 + L4** |
| `gemini-3.7-flash` | `low` | `$0.47` | `0.5377` (`0.452 / 0.639`) | `0.9940` (`1.000 / 0.986`) | `0.596` | `44.5%` | — |
| `gemini-3.6-flash` | `low` | `$0.75` | `0.5352` (`0.435 / 0.653`) | `0.9821` (`0.979 / 0.986`) | `0.467` | `31.5%` | — |
| **`gemini-3.5-flash-lite`** | `minimal` | `$0.23` | `0.4977` (`0.444 / 0.560`) | `0.9762` (`0.979 / 0.972`) | `0.556` | **`15.5%`** | **L0 + L4** |
| **`gemini-3.1-flash-lite`** | `low` | `$0.17` | `0.4464` (`0.417 / 0.481`) | `0.9464` (`0.938 / 0.958`) | `0.439` | `16.0%` *(14.2% n=1k)* | **L0 + L4** |

### 2. Four-Tier Masking Ladder & Capability Asymmetry

- **Pilot Ladder (`gemini-3.1-flash-lite`, `n=96`):** `L0` raw (`100.0%` re-ID, F1 `0.5177`) -> `L1+L2` regex (`83.3%`, F1 `0.4806`) -> `L3` log-uniform `$` scaling (`82.3%`, bare-table F1 crash `0.1694`) -> `L4` abstractive scale-invariant dossiers (`Pass 0`: `39.5%`, `Pass 1`: `31.6%`, **`Pass 2`: `16.0%`**; full Batch `n=1,000`: **`14.2%`**).
- **Capability Scaling Law:** On the exact same dollar-free L4 dossiers (`n=200`), top-1 re-identification rises monotonically by **4.6×** with model capability: `15.5%` (`3.5-flash-lite`) -> `31.5%` (`3.6-flash`) -> `44.5%–46.0%` (`3.7/3.8-flash`) -> `49.0%–57.0%–64.8%` (`4-neon` / `gemini-helium` / `4-hydrogen`) -> **`71.5%`** (`gemini-4-carbon`).

### 3. Temporal DiD ($\Delta\text{IC}$, 4 Models) & Exploratory Masking-Gap (7 Models)

Temporal DiD aligns `PRE`/`POST` windows strictly to each model's documented cutoff (`3.1-flash-lite`: `2025-01-31`; `3.5-flash-lite`, `3.7-flash`, `3.8-flash`: `2026-03-31`) over `1,510` active audit filings (`455` firms, `2,000` firm-clustered bootstrap resamples). *(Reproducibility note: `gemini-3.1-flash-lite` is scheduled to shut down **May 7, 2027**; replacement: `gemini-3.5-flash-lite`.)*

| Metric Type | Model | Scope | Estimate | 95% Firm-Clustered CI | p-value |
|---|---|---|---:|---:|---:|
| `temporal_did` | `gemini-3.1-flash-lite` | `455` firms / `1,510` | `-0.0992` | `[-0.3085, +0.1240]` | `0.534` |
| `temporal_did` | `gemini-3.5-flash-lite` | `455` firms / `1,510` | `-0.1450` | `[-0.3688, +0.0354]` | `0.136` |
| `temporal_did` | `gemini-3.8-flash` | `455` firms / `1,510` | `-0.0246` | `[-0.2378, +0.1409]` | `0.740` |
| `temporal_did` | `gemini-3.7-flash` | `455` firms / `1,510` | `-0.0457` | `[-0.2484, +0.1212]` | `0.548` |
| `identity_memorization_gap` | `gemini-4-hydrogen` | `36` firms / `102` | `+0.0124` | `[-0.2783, +0.2045]` | `0.990` |
| `identity_memorization_gap` | `gemini-helium` | `36` firms / `102` | `-0.0709` | `[-0.3584, +0.1711]` | `0.559` |
| `identity_memorization_gap` | `gemini-4-carbon` | `36` firms / `101` | `-0.1105` | `[-0.4076, +0.1222]` | `0.320` |
| `identity_memorization_gap` | `gemini-4-neon` | `31` firms / `42` | `-0.2493` | `[-0.8405, +0.1230]` | `0.225` |
| `identity_memorization_gap` | `gemini-3.8-flash` | `36` firms / `102` | `-0.0440` | `[-0.3413, +0.1831]` | `0.668` |
| `identity_memorization_gap` | `gemini-3.7-flash` | `36` firms / `102` | `-0.1216` | `[-0.3853, +0.0939]` | `0.262` |
| `identity_memorization_gap` | `gemini-3.6-flash` | `36` firms / `102` | `+0.0892` | `[-0.2796, +0.3457]` | `0.684` |

### 4. Phase 3 C++20 Engine, 128k Walk-Forward Sweep & 1.65B CPCV/PBO Audit

- **C++20 (`pybind11` + OpenMP) Backend (`cpp/src/pit_alpha_core.cpp`):** Exact 4-way parity (`max error = 6.94e-18 <= 1e-9`) vs. NumPy, Polars, and pandas on Cloud Run (`196.6 configs/s` vs. NumPy `30.0`, Polars `18.0`, pandas `16.6` — **6.5× faster than NumPy**, **10.9× faster than Polars**, **11.9× faster than pandas**).
- **128,000 Configs & 1.65 Billion CPCV Paths (200 Cloud Run vCPUs, `$0` Gemini):** Evaluated `8` cached signal panels (`3.1/3.5/3.7/3.8` × `L0/L4`) × `16,000` strategy variations (`8` horizons × `5` quantiles × `t+1/t+2` open delays × `8` weighting/overlay modes including 52-week-high momentum & inverse-vol scaling × `5` exponential decay half-lives × `5` cost tiers + `1.5×/2.0×` cost stress) and exact `C(16,8) = 12,870` Combinatorial Purged Cross-Validation splits per panel:
  - **Strict [`tickforge`](https://github.com/ishaanseth/tickforge) Bonferroni pass bar (`p < 3.91e-7` + 20,000-draw 6-month circular block bootstrap + `1.5×` cost survival):** **`0 / 128,000`** strategies pass (`best CBB p = 0.0429–0.2882`), with `0.67–0.99` IS→OOS Sharpe degradation across every panel.
  - **L0 vs. L4 Overfitting:** On `3.8-flash` and `3.7-flash`, L4 blinding cut PBO sharply (`18.0% -> 4.2%` and `16.8% -> 6.1%`) and doubled OOS Sharpe (`0.25 -> 0.51`, `0.27 -> 0.60`). Full 128k surface archived in BigQuery (`pit_alpha.pbo_sweep_surface`, `pit_alpha.pbo_panel_summary`, `$0.00` free Load Jobs).
- **Survivorship Hygiene:** `586` public-equity issuers (`14` private debt-only/subsidiary filers excluded from `600`; `54` true 2023–2026 delistings; missing-price rates `10.07%` PRE / `9.56%` POST). On the `1,510` active audit filings, `1,508` had 21d returns (`0.13%` missing; `+1.20%` survivors vs. `+1.16%` with `-30%` delisting imputation).
- **Cumulative Spend & Idle Proof:** Gemini API SQLite ledger = **`$29.8667`** total (`$0.00` Phase 3 spend; `$10.13` under `$40.00` cap); cumulative GCP estimate = **`$5.30`** (`$1.80` Spot + `$3.50` 200-vCPU Cloud Run Jobs; `$0.00` BigQuery Load Jobs); post-cleanup verified **`$0.00/hr` idle** (`instances=[]`, `disks=[]`, `run_jobs=[]`).

## Local Quickstart (`$0` Spend)

```powershell
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest -v -m "not live_llm and not gcp"
uv run pit vertical-slice
```

## License

Apache-2.0
