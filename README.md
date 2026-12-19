# PIT-Alpha

Point-in-time SEC EDGAR 10-K/10-Q extraction benchmark, 4-tier identity-blinding audit (`L0` -> `L4`), per-cutoff temporal DiD leakage evaluation, exploratory Gemini 4 Masking-Gap, and vectorized backtest suite.

> **Status:** Complete end-to-end empirical run executed remotely on GCP (`1 × c2d-highcpu-8` Spot VM, verified `$0.00/hr` idle post-teardown). See [ARCHITECTURE.md](ARCHITECTURE.md), [COST_GUARDRAILS.md](COST_GUARDRAILS.md), and [site/index.html](site/index.html) for full design, guardrails, and interactive summary tables.

## Empirical Headline Results

### 1. Four-Tier Masking Ladder (`L0 -> L1+L2 -> L3 -> L4`)

Regex entity/date redaction (`L1+L2`) and log-uniform currency scaling (`L3`, $s_i \in [0.2, 5.0]$) left top-1 re-identification above `82%` and degraded bare `(in millions)` table XBRL extraction (`F1: 0.5177 -> 0.1694`). Switching to **L4 abstractive scale-invariant economic dossiers** (`masking/l4_abstract.py`, zero raw dollar magnitudes, Revenue = 100.0 common-size ratios/margins/bps) cut `gemini-3.1-flash-lite` top-1 re-ID to **`16.0%`** on the pilot and **`14.2%`** across `1,000` Batch filings — while stronger `gemini-4-hydrogen` still re-identified **`63.5%`** (`n=200`) from pure scale-invariant ratios alone.

| Tier | Scope / Model | Top-1 Re-ID | Overall F1 | 10-K F1 | 10-Q F1 | Parse Rate |
|---|---|---:|---:|---:|---:|---:|
| **L0 (Raw)** | `3.1-flash-lite` (96 pilot) | `100.0%` | `0.5177` | `0.5785` | `0.5011` | `100.0%` |
| **L1+L2 (Regex Entity+Date)** | `3.1-flash-lite` (96 pilot) | `83.3%` | `0.4806` | `0.5528` | `0.4605` | `100.0%` |
| **L3 (+ Log-Uniform `$` Scale)** | `3.1-flash-lite` (96 pilot) | `82.3%` *(90.6% tightened)* | `0.1694` | `0.1653` | `0.1705` | `95.8%` |
| **L4 Pass 0 (Abstractive)** | `3.1-flash-lite` (81 pilot) | `39.5%` | `0.4334` | `0.4848` | `0.4186` | `100.0%` |
| **L4 Pass 1 (Tightened)** | `3.1-flash-lite` (76 pilot) | `31.6%` | `0.3964` | `0.3696` | `0.4034` | `100.0%` |
| **L4 Pass 2 (Winning)** | `3.1-flash-lite` (75 pilot) | **`16.0%`** | `0.3810` | `0.2857` | `0.4034` | `100.0%` |
| **L4 Full Batch Probe** | `3.1-flash-lite` (`n=1,000`) | **`14.2%`** | `0.4368` | `0.5107` | `0.4324` | — |
| **L4 Full Batch Probe** | `gemini-4-hydrogen` (`n=200`) | **`63.5%`** | — | — | — | — |

### 2. Temporal DiD ($\Delta\text{IC}$, L0 vs. L4) & Exploratory Gemini 4 Masking-Gap

Temporal DiD aligns `PRE`/`POST` windows strictly to each model's documented cutoff (`gemini-3.1-flash-lite`: `2025-01-31`; `gemini-3.5-flash-lite`: `2026-03-31`) over `1,502` active audit filings (`455` firms, `755 PRE / 747 POST`, `91 10-K / 1,411 10-Q`) with `2,000` firm-clustered bootstrap resamples. Gemini 4 (`2026-03-31` cutoff, Nov 2026 GA) is excluded from full temporal DiD due to budget cap + short post-cutoff window and evaluated separately as an exploratory `identity_memorization_gap` diagnostic. *(Reproducibility note: `gemini-3.1-flash-lite` is scheduled to shut down **May 7, 2027**; replacement: `gemini-3.5-flash-lite`.)*

| Metric Type | Model | Firms / N | IC Visible (Pre / Post) | IC Blinded L4 (Pre / Post) | Estimate | 95% Firm-Clustered CI | p-value |
|---|---|---:|---:|---:|---:|---:|---:|
| `temporal_did` | `gemini-3.1-flash-lite` | `455 / 1,502` | `+0.0401 / +0.0803` | `+0.0588 / -0.0002` | **`-0.0992`** | `[-0.3085, +0.1240]` | `0.534` |
| `temporal_did` | `gemini-3.5-flash-lite` | `455 / 1,502` | `+0.0330 / +0.0875` | `+0.1046 / +0.0142` | **`-0.1450`** | `[-0.3688, +0.0354]` | `0.136` |
| `identity_memorization_gap` | `gemini-4-hydrogen` *(exploratory)* | `36 / 102` | `L0: +0.1739` | `L4: +0.1615` | **`+0.0124`** | `[-0.2783, +0.2045]` | `0.990` |

### 3. Gold-Set Extraction Fidelity (`n=42`, Unified 8k L0 vs. L4)

| Model | L0 Overall F1 | L0 10-K | L0 10-Q | L4 Overall F1 | L4 10-K | L4 10-Q |
|---|---:|---:|---:|---:|---:|---:|
| `gemini-3.1-flash-lite` | `0.4464` | `0.4167` | `0.4808` | `0.5043` | `0.5692` | `0.4200` |
| `gemini-3.5-flash-lite` | `0.4977` | `0.4444` | `0.5600` | `0.5043` | `0.5692` | `0.4200` |
| **`gemini-4-hydrogen`** | **`0.6549`** | `0.4628` | **`0.7069`** | **`0.5122`** | `0.5652` | `0.4968` |
| `gemini-4-neon` | `0.5514` | `0.4522` | `0.6667` | `0.5043` | `0.5692` | `0.4200` |

### 4. Survivorship, Truncation Robustness & Backtest Parity

- **Price Data & Universe Hygiene:** Due to Stooq's April 2026 API-key requirement on CSV endpoints, daily OHLC bars fall back cleanly to Yahoo Finance v8 chart JSON (`events=div,split`) with split- and dividend-adjusted open-to-open returns (`open * adjclose / close`); raw bars are never redistributed. Excluding `14` private debt-only / pre-2022 wholly-owned subsidiary 10-K filers from the frozen `600`-issuer CY2022 universe yields **`586` public-equity issuers** (`54` true 2023–2026 delistings/acquisitions; cleaned missing-return rates: **Overall `10.07%` PRE / `9.56%` POST**; Large `6.12% / 6.12%`, Mid `11.28% / 10.26%`, Small `12.82% / 12.31%`). Across the `1,502` active audit filings, `1,500` had 21d returns (`0.13%` missing; mean 21d return `+1.22%` survivors vs. `+1.18%` with `-30%` delisting imputation).
- **Truncation Robustness (Unified 8,000-Token Cap):** High-retention filings (`n=1,101`) showed mean `|tone_L0 - tone_L4| = 0.2415` vs. `0.2251` on low-retention filings (`n=390`), confirming no truncation-induced bias.
- **Vectorized Backtest Engine (21d, 10 bps, L4 blinded, `995` days, `12` configs):** Max parity error across NumPy / pandas / Polars = **`8.67e-18`** (well below `1e-9`). Gross Sharpe `0.1253`, Net Sharpe (10 bps) `0.0395`, Deflated Sharpe Ratio (12 trials) `0.0197`, annualized turnover `3.86x`, break-even cost `14.61 bps`. Throughput on `c2d-highcpu-8`: **NumPy `135.94 configs/s`**, **Polars `43.90 configs/s`**, **pandas `40.39 configs/s`**. *(C++ `pybind11` backend deferred to Phase 3.)*
- **Actual Spend & Idle Verification:** Gemini API SQLite ledger = **`$12.4902`** total (`$2.5862` live + `$9.9040` Batch across `10,938` calls; `$22.51` under `$35.00` cap); GCP Spot ledger estimate = **`$1.20`** (`$0.00` BigQuery free Load Jobs into `pit_alpha.{audit_filings,l4_dossiers,llm_ledger}`); post-teardown verified **`$0.00/hr` idle** (`instances=[]`, `disks=[]`). Full Parquet & HF staging artifacts are persisted in GCS (`gs://mutantbench-ishaanseth-mb-artifacts/pit-alpha/state/`).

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
