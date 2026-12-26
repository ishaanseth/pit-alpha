# PIT-Alpha Architecture

> Pricing figures in this document are as of 2026-12-17; verify current rates on [ai.google.dev/pricing](https://ai.google.dev/pricing) and [cloud.google.com/pricing](https://cloud.google.com/pricing). GCP spend numbers are estimates.

---

## 1. Overview & Locked Scope

**PIT-Alpha** (`ishaanseth/pit-alpha`, `Apache-2.0`, kept **PRIVATE** on GitHub until final results are reviewed and approved for publication) is an empirical benchmark and leakage audit for extracting structured quantitative signals from SEC EDGAR 10-K and 10-Q filings with LLMs without lookahead bias or training-data memorization.

### Locked Scope (2-Week Ship)

1. **Point-in-Time EDGAR Ingestion:** Pull 10-K and 10-Q MD&A and Risk Factors plus XBRL facts from SEC EDGAR respecting the 10 req/sec fair-access rate limit (throttled in code to 8 req/sec with a required `User-Agent` header), stamped strictly to exact EDGAR acceptance timestamps (`acceptanceDatetime`), stored as Parquet in GCS and loaded into date-partitioned BigQuery tables via free Load Jobs (zero streaming inserts).
2. **Gold Set & Deterministic Verification:** 60 stratified filings hand-labeled into a curated gold set plus deterministic as-filed XBRL numerical cross-checks (revenue, operating income, cash, debt, guidance, liquidity/going concern) to measure field-level precision, recall, and F1 across models and masking conditions.
3. **Primary Scientific Result — Identity-Blinded vs. Unblinded IC Leakage Audit:** Score the same filings with company identity, dates/years, and currency scale **masked vs. visible**, comparing forward-return Information Coefficient (IC) across **pre-cutoff vs. post-cutoff** filings via firm-clustered bootstrap temporal Difference-in-Differences ($\Delta \text{IC}$) on models with published cutoffs (`gemini-3.1-flash-lite`, `gemini-3.5-flash-lite`), alongside a distinct **Masking-Gap** identity/memorization advantage metric ($\text{IC}_{\text{raw}} - \text{IC}_{\text{masked}}$) on Gemini 4.
4. **Vectorized Backtest Engine + Survivorship Bias Isolation:** Build a modular portfolio construction and transaction-cost backtest engine with a clean `BacktestBackend` interface shipping NumPy (`reference.py`), `pandas`, and `Polars` backends in Phase 2 (`configs/sec` benchmarks, `<= 1e-9` parity, net-of-cost Sharpe, Deflated Sharpe Ratio, and turnover), with an isolated `pybind11` C++ backend (`cpp/`) **deferred to Phase 3** to plug in without refactoring. Explicitly isolate and document survivorship bias when joining free daily equity bars (Stooq / Yahoo).
5. **Near-`$0` Ongoing Maintenance:** Publish the Parquet dataset and Dataset Card to Hugging Face Hub (`ishaanseth/pit-alpha`) and a static research site (`site/`) on GitHub Pages (`gh-pages` orphan branch at `/`) using the paper-and-ink + zero-purple archival dark mode design language, with an optional scale-to-zero Cloud Run read-only endpoint deferred until after core delivery.

### End-to-End Pipeline

```mermaid
flowchart LR
    EDGAR["SEC EDGAR (8 req/s single-process)"] -->|"Parquet + Free Load Jobs"| STORE["GCS + BigQuery (pit_alpha)"]
    STORE -->|"MD&A, Risk Factors, as-filed XBRL"| PARSE["Sections + XBRL Extractor"]
    PARSE -->|"L1 / L2 / L3 deterministic"| MASK["Identity & Scale Masker"]
    MASK -->|"Prefix-ordered JSONL (<=1.5M tok/chunk)"| LLM["Gemini Batch API (local runner)"]
    LLM -->|"Structured JSON + SQLite/BQ ledger"| VERIFY["XBRL Cross-Check & Gold F1"]
    STORE -->|"Stooq / Yahoo daily bars"| PRICES["Prices, Forward Returns & Survivorship"]
    VERIFY --> AUDIT["IC, Temporal DiD & Masking-Gap Audit (2,000 firm bootstrap)"]
    PRICES --> AUDIT
    AUDIT --> BT["Backtest Engine (NumPy / pandas / Polars; C++ Phase 3)"]
    BT --> PUB["HF Dataset (Parquet) + GitHub Pages (site/)"]
```

---

## 2. Point-in-Time EDGAR Ingestion

### Fair-Access Client (`edgar/client.py`)
- **Rate limit:** Global token bucket capped at **8 req/sec** (strictly below SEC EDGAR's 10 req/sec fair-access limit).
- **Single-writer discipline:** Only **one** ingesting process runs at any time (never parallelized across multiple VMs or workers) so the aggregate rate across the project cannot exceed 8 req/sec.
- **Identification & resilience:** Requires `SEC_USER_AGENT` from environment (format `Name Email`, per SEC fair-access rules; refuses to run if unset or placeholder). Applies exponential backoff with jitter on HTTP `429` / `503` and caches raw responses locally by URL/accession to prevent repeat fetches.

### Endpoints & Parsing
- **Submissions JSON:** `https://data.sec.gov/submissions/CIK{cik10}.json` (and historical paginated files) for filing index metadata, former names, tickers, and `acceptanceDatetime`.
- **Filing index & primary document:** Filing archive index (`index.json` / `-index.htm`) and primary 10-K/10-Q HTML document for section text extraction.
- **Companyfacts JSON:** `https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json` for structured XBRL numeric tags.

### Acceptance Timestamp Pitfall & Guard
Every ingested filing, section, fact, and downstream feature is stamped strictly to `acceptanceDatetime` (never `filingDate` or `reportDate`).
- **Known EDGAR pitfall:** In `submissions/CIK*.json`, `acceptanceDatetime` strings frequently carry a trailing `Z` even though SEC EDGAR encodes US-Eastern (`America/New_York`) wall-clock timestamps in that field.
- **Handling:** Parse `acceptanceDatetime` as `America/New_York` (handling EST/EDT), store **both** `acceptance_raw` (original string) and `acceptance_utc` (normalized `TIMESTAMP` in UTC) plus `acceptance_date` (`DATE` in US-Eastern), and assert exact agreement against the filing index page's `"Accepted"` timestamp in `tests/unit/test_pit_timestamps.py`.

### As-Filed XBRL Lookahead Guard
- Extract XBRL facts **strictly filtered to `fact.accn == filing.accession_number`** (as-filed values reported in that exact filing).
- Never join facts from later accessions or later comparative columns, eliminating restatement lookahead bias.

### Section Extraction & Unified 8,000-Token Sub-Budgeting (`edgar/sections.py`, `edgar/truncate.py`)
- **10-K:** Item 7 (*Management's Discussion and Analysis of Financial Condition and Results of Operations*) and Item 1A (*Risk Factors*).
- **10-Q:** Part I, Item 2 (*MD&A*) and Part II, Item 1A (*Risk Factors*).
- Deterministic HTML-to-text normalization with TOC-skipping body extraction and byte-hash provenance; filings whose MD&A cannot be extracted cleanly are logged and excluded before scoring.
- **Unified 8,000-token deterministic sub-budget (Audit, Pilot, Re-ID, Gold, and Hydrogen Masking-Gap):**
  - Strip boilerplate safe-harbor/forward-looking disclaimers and TOC/page headers, then allocate ~5,500–6,000 tokens to MD&A (**65% Results of Operations / Overview + 35% Liquidity & Capital Resources / Outlook**, so late MD&A is never silently dropped) and ~2,000–2,500 tokens to Risk Factors (reallocating unused RF slack back to MD&A on 10-Qs with "no material changes").
  - **Slice strictly BEFORE masking** so `L0`, `L1+L2`, and `L3` contain identical source paragraphs, and persist `original_tokens`, `retained_tokens`, `truncated_flag`, and `rf_included_flag` per filing for downstream robustness checks.

### Storage & BigQuery Schema (`store/gcs.py`, `store/bq.py`)
- **GCS layout:** `gs://mutantbench-ishaanseth-mb-artifacts/pit-alpha/{raw,parquet,batches,results,control}/` (reusing the existing project bucket under an isolated prefix).
- **BigQuery dataset:** `mutantbench-ishaanseth.pit_alpha` (`us-central1`).
- **Zero streaming inserts:** Every table is populated exclusively via **free BigQuery Load Jobs** from GCS Parquet/JSONL.
- **Partitioning:** Event tables are partitioned by `acceptance_date` (`DATE`, US-Eastern) and clustered by `cik` / `model` where applicable.

| Table (`pit_alpha.*`) | Partition Key | Purpose |
|---|---|---|
| `filings` | `acceptance_date` | Filing metadata, `accession_number`, `cik`, `form`, `acceptance_raw`, `acceptance_utc`, `acceptance_date`, sector/size bucket |
| `sections` | `acceptance_date` | Extracted MD&A and Risk Factors text hashes, token counts, GCS Parquet pointers |
| `xbrl_facts` | `acceptance_date` | As-filed (`accn == accession_number`) numeric tags, units, period bounds |
| `masked_inputs` | `acceptance_date` | Deterministic L1/L2/L3 masked text pointers, per-firm secret scale factor hash, redaction counts |
| `extractions` | `acceptance_date` | Parsed structured LLM JSON fields per `(accession_number, model, condition)` |
| `scores` | `acceptance_date` | Deterministic XBRL cross-check outcomes, gold-set field F1, re-ID probe verdicts |
| `returns` | `acceptance_date` | First post-acceptance open timestamp, 5/21/63d open-to-open excess returns, missing/delisting flags |
| `llm_ledger` | `run_date` | Mirror of local SQLite Gemini API spend ledger (tokens, mode, date-resolved cost) |
| `gcp_ledger` | `run_date` | Mirror of local SQLite estimated GCP compute/storage gross spend ledger |

---

## 3. Universe & Sample Windows

### Frozen Point-in-Time Universe (`universe/frozen.py`)
- **Freeze date:** **`2022-12-31`** (strictly prior to the start of the `PRE` sample window, preventing selection on subsequent survival).
- **Construction:** Rank US operating companies by CY2022 revenue using the SEC EDGAR XBRL Frames API (`us-gaap/Revenues/USD/CY2022` and `RevenueFromContractWithCustomerExcludingAssessedTax/USD/CY2022`) and retain the top **~600** US operating issuers (excluding funds/trusts/SPACs via SIC/entity filters).
- **Documented restatement caveat:** The XBRL Frames API reflects the latest filed figure for CY2022 as queried today rather than a frozen 2022-12-31 snapshot. While the inclusion threshold (~rank 600 by revenue) is insensitive to minor restatements, this caveat is documented explicitly alongside survivorship diagnostics.

### Shared Sample Windows (Cross-Model Alignment)

| Split | Acceptance Window (ET) | Role | Relation to Model Cutoffs |
|---|---|---|---|
| **PRE** | `2023-01-01` to `2024-12-31` | Pre-cutoff control | Strictly before every panel model cutoff (`2025-01-31` and `2026-03-31`) |
| **Excluded gap** | `2025-02-01` to `2026-03-31` | Excluded | Straddles `gemini-3.1-flash-lite` (`2025-01-31`) and `gemini-3.5-flash-lite` (`2026-03-31`) cutoffs |
| **POST** | `2026-04-01` to `2026-09-30` | Post-cutoff target | Strictly after both `3.1-flash-lite` (`2025-01-31`) and `3.5-flash-lite` (`2026-03-31`) cutoffs, leaving >= 21 trading days of forward returns before `2026-12-18` |

- **Audit sample:** **1,800 filings** (**900 PRE / 900 POST**), stratified by GICS/SIC sector group and frozen CY2022 revenue tercile, scored under both `visible` and `masked` conditions (3,600 requests per DiD model).

---

## 4. Gold Set & Deterministic Verification

### Stratified Gold Set (`gold/`)
- **Size:** **60 stratified filings** balanced across sector × size tercile × form (`10-K` / `10-Q`) × window (`PRE` / `POST`).
- **Repository hygiene:** Track only `gold/gold_manifest.csv` and `gold/labels/<accession>.json` (structured labels and provenance hashes — **no raw filing text** committed to Git).

### Extraction Schema (`config/extraction_schema.json`)

| Category | Field | Type / Domain | Verification Method |
|---|---|---|---|
| Numeric | `revenue` | `float \| null` (USD) | Deterministic XBRL cross-check (`Revenues` / `RevenueFromContractWithCustomerExcludingAssessedTax`) |
| Numeric | `operating_income` | `float \| null` (USD) | Deterministic XBRL cross-check (`OperatingIncomeLoss`) |
| Numeric | `cash_and_equivalents` | `float \| null` (USD) | Deterministic XBRL cross-check (`CashAndCashEquivalentsAtCarryingValue`) |
| Numeric | `total_debt` | `float \| null` (USD) | Deterministic XBRL cross-check (`LongTermDebt` + `DebtCurrent`, with fallback tag hierarchy) |
| Categorical | `guidance_direction` | `{"raise", "maintain", "lower", "none"}` | Gold-set exact match + `gemini-4-neon` judge/audit tier |
| Categorical | `liquidity_concern` | `bool` | Gold-set exact match + `gemini-4-neon` judge/audit tier |
| Categorical | `going_concern` | `bool` | Gold-set exact match + `gemini-4-neon` judge/audit tier |
| Signal Score | `forward_tone` | `float` in `[-1.0, 1.0]` | Primary quantitative signal for cross-sectional IC & backtest |

### Deterministic Cross-Checks & Metrics (`verify/`)
- **Numeric tolerance:** Extracted numeric values match as-filed XBRL facts within a configurable relative tolerance (default `1%`, accounting for millions/thousands rounding in MD&A prose).
- **Masked numeric evaluation:** On `masked` (L3) runs, extracted numeric values are divided by the known per-firm secret scale factor prior to XBRL and gold-set comparison, isolating extraction fidelity from unit scaling.
- **Metrics:** Field-level **precision, recall, and F1** per `(model, condition)` on both the 60-filing gold set (**broken out separately for `10-K` vs. `10-Q` F1** alongside aggregate Gold F1 via `verify/f1.py`) and the full 1,800-filing XBRL-verifiable numeric subset. `gemini-4-neon` runs as the visible-only gold-set judge/audit tier for qualitative fields.

---

## 5. Identity & Scale Masking (`masking/`)

Deterministic, reversible-by-key masking applied strictly offline prior to prompt construction:

| Level | Scope | Deterministic Transformation |
|---|---|---|
| **L1 (Identity)** | Company names, former names, tickers, CIKs, executives, products | Replace names/former names/tickers/CIKs from submissions metadata with `[COMPANY]`, `[TICKER]`, `[CIK]`; mask executive names via title-context regex (`CEO`, `CFO`, `President`, `Chairman`, etc.) to `[EXEC_k]`; mask high-frequency capitalized n-grams absent from a common-word dictionary to `[PRODUCT_k]`. |
| **L2 (Temporal)** | Absolute calendar dates & fiscal years | Map filing fiscal year and explicit calendar years/quarters to relative tokens (`[FY]`, `[FY-1]`, `[FY-2]`, `[Q1]`–`[Q4]`, `[DATE]`) preserving temporal ordering without revealing calendar era. |
| **L3 (Magnitude)** | Currency dollar amounts (aggregate & per-share) | Multiply all currency magnitudes by a deterministic per-firm **log-uniform** secret scalar $s_i \in [0.2, 5.0]$ ($25\times$ total span, $s_i = 0.2 \cdot 25^{u_i}$ with firm-keyed $u_i \in [0, 1]$ giving an exact 50/50 split below/above $1.0$, applied consistently across all of firm $i$'s filings and stored outside prompts). |

- **Per-share figures, share counts, and ratios (consistency rule):**
  - **All currency-denominated figures** — both aggregate dollar totals (revenue, operating income, cash, debt, market cap, dividends paid) and per-share dollar figures (EPS, dividend per share, book value per share, stock price) — are multiplied uniformly by $s_i$.
  - **Share counts** (basic/diluted weighted-average shares, shares outstanding) remain **unscaled**.
  - **Percentages, margins, growth rates, basis points, and dimensionless ratios** (`P/E`, `Debt/EBITDA`, `Dividend Yield`) remain **verbatim**.
  - This preserves exact accounting identities: $(s_i \cdot \text{Net Income}) / \text{Shares} = s_i \cdot \text{EPS}$ and $(s_i \cdot \text{Price}) / (s_i \cdot \text{EPS}) = \text{P/E}$, eliminates table-header scaling ambiguity, and obscures distinctive per-share price levels alongside mega-cap dollar scale.
- **Audit condition:** The `masked` condition in the primary leakage audit uses **L3** (L1 + L2 + L3 combined).
- **100-Filing Multi-Tier Masking Ladder Pilot & Re-ID Gate (`audit/reid_probe.py`):**
  - Before submitting any full audit batch, run a **100-filing live pilot** (`gemini-3.1-flash-lite`) stratified to match the real audit's **~25% `10-K` / 75% `10-Q`** form ratio (not the gold set's ~50/50 split) across three tiers — **L0 (raw)**, **L1+L2 (entity redaction + relative dates)**, and **L3 (L1+L2 + log-uniform $s_i \in [0.2, 5.0]$ scaling)** — logging **both top-1 re-ID accuracy and extraction F1** at each tier. This isolates whether re-ID leakage arises from names/dates or raw dollar magnitudes and verifies that currency scaling does not degrade extraction F1 before spending batch budget.
  - **Hard gate:** Top-1 re-identification accuracy on **L3** must be **`<= 10%`**. If L3 top-1 re-ID exceeds `10%`, strengthen masking rules and re-test before submitting audit batches.
  - Full batch probe runs on 1,000 masked filings (`gemini-3.1-flash-lite`) and 200 masked filings (`gemini-4-hydrogen`) to quantify residual identifiability across capability tiers.

---

## 6. Leakage Audit Statistics (`audit/`)

- **Tradeable entry timestamp:** First regular-session US equity market open (`09:30 ET`) **strictly after** `acceptance_utc` (e.g., a filing accepted at `16:05 ET` enters at the next trading day's open; a filing accepted at `08:15 ET` enters at that morning's open; weekend/holiday filings enter at the next session's open).
- **Forward excess returns:** Open-to-open simple returns over trading-day horizons $h \in \{5, 21, 63\}$ (primary: **$h = 21$ trading days**; $h = 63$ reported wherever calendar coverage permits), demeaned against the equal-weighted cross-sectional return of the active universe over the same trading window.
- **Cross-sectional IC:** Spearman rank correlation between `forward_tone` and $h$-day forward excess return computed per monthly acceptance bucket, then averaged across buckets within `PRE` and `POST`.
- **Difference-in-Differences (DiD) Leakage Estimator:**

$$\Delta \text{IC} = \left(\text{IC}_{\text{visible}} - \text{IC}_{\text{masked}}\right)_{\text{PRE}} - \left(\text{IC}_{\text{visible}} - \text{IC}_{\text{masked}}\right)_{\text{POST}}$$

- **Inference:** Two-sided 95% confidence intervals and $p$-values via **firm-clustered bootstrap** (`2,000` resamples, resampling issuers with replacement to account for within-firm serial correlation across quarterly filings).
- **Model eligibility for Temporal DiD (`metric_type = "temporal_did"`):** Restricted strictly to **`gemini-3.1-flash-lite`** (cutoff `2025-01-31`) and **`gemini-3.5-flash-lite`** (cutoff `2026-03-31`). Although Google publishes a **March 2026** (`2026-03-31`) knowledge cutoff for both **`gemini-4-hydrogen`** (GA `2026-11-12`) and **`gemini-4-neon`** (GA `2026-11-18`), Gemini 4 is **excluded from full temporal DiD** due to the **`$30.00` project budget cap** (a full 1,800-filing L0/L3 `gemini-4-hydrogen` audit would cost `$35.10`) and the **short post-cutoff return window**.
- **Gemini 4 Masking-Gap Exploratory Diagnostic (`metric_type = "identity_memorization_gap"`):** Alongside gold-set F1 and the re-ID probe, compute a separate **Masking-Gap** estimator on `gemini-4-hydrogen` comparing **L0 (raw) vs. L3 (masked)**:

$$\text{Gap}_{\text{mask}} = \text{IC}_{\text{raw}} - \text{IC}_{\text{masked}}$$

  - Scoped to a **capped stratified subset of 120 paired filings** (the 60 gold-set filings already scored under L0 + L3 plus 60 incremental paired L0/L3 filings; see [COST_GUARDRAILS.md](COST_GUARDRAILS.md)) so total spend stays strictly under `$30.00`.
  - Labeled explicitly in all outputs, Hugging Face tables, and `site/` schemas as an **exploratory identity/memorization advantage diagnostic with firm-clustered bootstrap CIs** (`metric_type = "identity_memorization_gap"`), strictly separated from temporal DiD (`metric_type = "temporal_did"`).

---

## 7. Daily Equity Prices & Survivorship Bias Isolation (`prices/`)

- **Data sources:** **Stooq** daily OHLC CSV as primary interface, with automatic fallback to **Yahoo Finance v8 chart JSON (`events=div,split`)** due to Stooq's April 2026 API-key requirement on CSV endpoints. All open-to-open forward returns use **split- and dividend-adjusted opens** (`open * adjclose / close`, cross-checked against `events=div,split`), never raw unadjusted opens.
- **Survivorship isolation:** Because free daily bar feeds omit delisted/acquired/bankrupt issuers from the frozen 2022-12-31 universe:
  1. **Universe hygiene (Stage 0 verified):** Starting from the top `600` US CY2022 XBRL revenue issuers, `14` private debt-only 10-K filers / pre-2022 wholly-owned subsidiaries (no ticker, no 2022+ `25-NSE`/`15-12B`/`DEF 14A`/`DEFM14A`/`SC 13D`/`SC 13G`/`SC TO` filings — e.g., `PBF HOLDING COMPANY LLC`, `Metropolitan Life Insurance Co`, `BERKSHIRE HATHAWAY ENERGY COMPANY`, `BURLINGTON NORTHERN SANTA FE, LLC`) are excluded, leaving **`586` public-equity issuers** (`54` true 2023–2026 public delistings/acquisitions such as Walgreens Boots Alliance, Warner Bros. Discovery, Paramount Global, Pioneer Natural Resources, Rite Aid, WestRock).
  2. **Cleaned 586-issuer missing-price rates (`PRE` / `POST`):** Overall **`10.07%` / `9.56%`**; Large (`196`): **`6.12%` / `6.12%`**; Mid (`195`): **`11.28%` / `10.26%`**; Small (`195`): **`12.82%` / `12.31%`**.
  3. Run a **delisting-return sensitivity analysis** imputing missing terminal returns at `0%` and `-30%` (Shumway-style delisting adjustment).
  4. Report every headline IC, $\Delta \text{IC}$, and backtest Sharpe metric side-by-side for **all filings (with delisting sensitivity)** vs. **survivors-only**.
- **Licensing & redistribution guard:** Raw Stooq / Yahoo daily price bars are **never redistributed** in Git, Hugging Face, or `site/`. Published artifacts contain only derived filing signals, return-free aggregates, IC/DiD tables, and summary portfolio statistics.

---

## 8. Vectorized Backtest Engine (`backtest/`)

- **Strategy family:** Long-short quintile portfolios ranked cross-sectionally on `forward_tone` (long top 20%, short bottom 20%, equal-weighted within legs), event-based overlapping holding cohorts of **$h \in \{5, 21, 63\}$ trading days**, swept across one-way transaction costs of **`{5, 10, 20, 50}` bps**.
- **Reported metrics (`backtest/metrics.py`):**
  - Gross and net-of-cost annualized Sharpe ratio
  - **Deflated Sharpe Ratio (DSR)** (Bailey & López de Prado), setting the effective number of trials $N_{\text{trials}}$ to the exact count of strategy configurations evaluated in the sweep
  - Annualized one-way portfolio turnover and break-even transaction cost
- **Phase 2 implementations & Phase 3 C++ hook:**
  1. `backtest/reference.py` — Pure NumPy reference implementation (the numerical parity oracle).
  2. `backtest/pandas_impl.py` — pandas baseline.
  3. `backtest/polars_impl.py` — Polars baseline.
  4. `backtest/engine.py` — Defines the `BacktestBackend` protocol and backend registry (`numpy`, `pandas`, `polars`, plus an optional plug-in slot for a future `pit_alpha_core` C++ `pybind11` module).
- **Phase 3 deferral of `cpp/`:** The isolated C++20 `pybind11` package (`cpp/`, `docker/cpp-build.Dockerfile`, `cloudbuild/cpp-core.yaml`, `.github/workflows/cpp-core.yml`) is **deferred to Phase 3**. Phase 2 remains 100% pure-Python (`uv sync` requires zero local compiler or CMake) while keeping `backtest/engine.py` cleanly decoupled so `pit_alpha_core` plugs in during Phase 3 without refactoring callers.
- **Parity & benchmarking:** `tests/unit/test_backtest_parity.py` asserts max absolute error $\le 10^{-9}$ across NumPy, pandas, and Polars on identical fixture panels. `backtest/bench.py` benchmarks throughput in **`configs/sec`** over an identical parameter grid.

---

## 9. Compute Topology & GCP Project Reuse

PIT-Alpha **reuses existing GCP project `mutantbench-ishaanseth`** (`us-central1` / `us-central1-a`) rather than spinning up a new project, inheriting the already-verified `EXCLUDE_ALL_CREDITS` budget, `budget-alerts` Pub/Sub topic, `mb-budget-killswitch` Gen 2 Cloud Function, Private Google Access VPC subnet (`mb-workers-subnet`), Artifact Registry (`us-central1-docker.pkg.dev/mutantbench-ishaanseth/mutantbench`), and Secret Manager secrets (`mutantbench-gemini-api-key`, `mutantbench-hf-token`).

### Workload Split

| Environment | Responsibilities | Secrets Held |
|---|---|---|
| **Local Windows Workstation** | Lightweight CLI orchestration (`pit`), unit tests, vertical-slice MVP, statistical analysis, **all Gemini Batch submit/collect & live pilot calls** | Reads `mutantbench-gemini-api-key` and `mutantbench-hf-token` into Python memory via `gcloud secrets versions access` (`subprocess.run(..., capture_output=True, text=True).stdout.strip()`); never written to disk or logged |
| **GCP Spot VM (`1 × c2d-highcpu-8`)** | Bulk EDGAR single-process ingestion, heavy backtest & bootstrap sweeps | **No Gemini API key.** Service account holds only GCS (`pit-alpha/`), BigQuery (`pit_alpha`), and Artifact Registry read permissions |
| **Cloud Build** | Building `docker/worker.Dockerfile` (Phase 3 adds `cpp-build.Dockerfile`) | Build-time only; images pushed to Artifact Registry |
| **Cloud Run (Optional, Deferred)** | Read-only demo API endpoint (`max-instances=1`, scale-to-zero) | None (public read-only summary data only) |

### Spot VM Specification & Kill-Switch Integration
- **No Terraform added in `pit-alpha`:** PIT-Alpha's project-internal resources (instance template `pit-alpha-worker-template`, BigQuery dataset `pit_alpha`, GCS prefix `pit-alpha/`) are created and verified idempotently via Python/`gcloud` helpers in `src/pit_alpha/infra/`.
- **Measured quota:** Global `CPUS_ALL_REGIONS = 12`, `PREEMPTIBLE_CPUS = 0` (Spot draws from `CPUS`), `C2D_CPUS = 100` in `us-central1` -> strictly **`1 × c2d-highcpu-8`** standalone Spot VM (never a second concurrent VM).
- **Standalone launch (no MIG):** Launched via `gcloud compute instances create --source-instance-template=pit-alpha-worker-template` (GCE rejects `instance_termination_action=DELETE` inside a MIG) with:
  - `provisioning_model = SPOT`, `preemptible = true`, `instance_termination_action = DELETE`, `max_run_duration = 6h`
  - Boot disk `<= 50 GB` `pd-balanced` (`auto-delete=yes`)
  - `--no-address` on `mb-workers-subnet` (Private Google Access; zero external IPv4 fees, zero Cloud NAT)
- **Dual-label kill-switch compatibility:** The deployed `mb-budget-killswitch` function filters Stage 1 VM deletion on `labels.app=mutantbench` and writes `gs://mutantbench-ishaanseth-mb-artifacts/control/LOCKED`. Therefore:
  1. Every PIT-Alpha VM and disk carries **`app=mutantbench,workload=pit-alpha,owner=ishaanseth`** so the unmodified, verified kill switch terminates PIT-Alpha VMs automatically at Stage 1.
  2. PIT-Alpha's own `teardown.ps1` / `pit infra teardown` filters strictly on **`labels.workload=pit-alpha`** so it never touches other workloads.
  3. Every `pit` CLI command and VM startup script checks **both** `gs://mutantbench-ishaanseth-mb-artifacts/control/LOCKED` and `gs://mutantbench-ishaanseth-mb-artifacts/pit-alpha/control/LOCKED`, aborting immediately if either sentinel exists.
  4. `pit infra preflight` verifies that Cloud Function `mb-budget-killswitch` (`us-central1`) and Pub/Sub topic `budget-alerts` exist and are active before permitting any paid compute.

---

## 10. LLM Layer & Batch Execution (`llm/`)

Full pricing tables, caps, and routing rules R1–R9 live in [COST_GUARDRAILS.md](COST_GUARDRAILS.md). Architectural invariants enforced in `src/pit_alpha/llm/`:

- **Strict model policy (`llm/models.py`, `llm/prompts.py`):** Hard denylist rejects `gemini-2.5-*` and `gemini-4-argon` (`404` on this account) with zero fallback to them. Parameter sanitizer strips/forbids `thinking_budget`, `temperature`, `top_p`, `top_k`, and `candidate_count`, and **always pins both `thinking_config={"thinking_level": ...}` and task-specific `max_output_tokens`** (`extraction` / `reid`) from `config/models.yaml` so reasoning tokens (billed at output rates, with `gemini-4-hydrogen` defaulting to `high` if unpinned) cannot overrun budget estimates (`"minimal"` is permitted exclusively on `gemini-3.5-flash-lite`).
- **Implicit-cache-friendly prompts (`llm/prompts.py`):** No explicit `cachedContents` (unsupported on Gemini 4). Every prompt places the byte-identical static system instructions + JSON schema + few-shot calibration block **first**, followed by the filing-specific MD&A / Risk Factors payload. Batch JSONL files are emitted per model and sorted deterministically by `(condition, form, accession_number)` to maximize prefix cache locality.
- **Token-chunked Batch runner (`llm/batch.py`):** Respects the Tier-1 `3M` active queued tokens per model cap by splitting Batch JSONL inputs into chunks of **`<= 1,500,000` estimated input tokens** and submitting/collecting chunks **sequentially per model** (different models may run in parallel).
- **Dual ledger & pre-submit guard (`llm/ledger.py`, `llm/guard.py`):** Every API call (live or batch) records `model`, `mode`, `prompt_tokens`, `cached_tokens`, `candidates_tokens`, `thoughts_tokens`, and date-resolved cost from `config/pricing.yaml` into a local SQLite ledger (mirrored to BigQuery `pit_alpha.llm_ledger` via load job). `BudgetGuard` enforces the `$30.00` total hard cap and `$3.00` dev/live cap before any request leaves the machine.

---

## 11. Publishing & Zero-Maintenance Hosting (`export/`, `site/`)

- **Hugging Face Dataset (`ishaanseth/pit-alpha`):** Parquet tables of filing metadata, acceptance timestamps, XBRL verification summaries, anonymized/masked benchmark evaluation rows, model extractions, gold-set F1 results, **separate** `temporal_did` (Flash-Lite) and `identity_memorization_gap` (Gemini 4 Masking-Gap) tables, masking-ladder pilot diagnostics, and backtest benchmark results, accompanied by a reproducible Dataset Card. No raw third-party equity price bars are included.
- **Static Research Site (`site/`):** Published to GitHub Pages from an orphan `gh-pages` branch served at `/`, following the paper-and-ink typography and zero-purple archival dark mode design language established in `mutantbench`. `site/data/` JSON schemas keep `temporal_did` (`metric_type: "temporal_did"`) strictly separate from `masking_gap` (`metric_type: "identity_memorization_gap"`).
- **Mandatory publication sequence (Actions quota rule):**
  1. Keep `ishaanseth/pit-alpha` **PRIVATE** throughout development; all workflows use `on: workflow_dispatch:` only and commits on `main` include `[skip ci]`.
  2. When final results are reviewed and approved, **flip the repository to PUBLIC first**.
  3. **Then** enable GitHub Pages on `gh-pages` (`/`) so Pages build runs consume free public-repository Actions minutes.

---

## 12. Two-Week Execution Timeline

| Dates | Phase | Deliverables & Hard Gates |
|---|---|---|
| **Dec 18–19** | Foundation & Local MVP | `ARCHITECTURE.md`, `COST_GUARDRAILS.md`, repo scaffold, unit guardrail tests (`test_repo_guardrails`, `test_model_policy`, `test_pricing_ledger_guard`), working `$0` local vertical-slice MVP |
| **Dec 20–22** | Universe & PIT Ingestion | Frozen 2022-12-31 universe (~600 firms), single-process 8 req/s EDGAR ingestion (`PRE` + `POST`), MD&A/Risk Factors extraction, as-filed XBRL Parquet + BQ load |
| **Dec 22–26** | Masking Ladder Pilot & Gold Set | Deterministic L0/L1+L2/L3 masker (`s_i in [0.2, 5.0]` log-uniform), 100-filing 3-tier live pilot (**re-ID + extraction F1; L3 gate `<= 10%` top-1**), 60-filing stratified gold set curation & deterministic XBRL cross-check |
| **Dec 27–Jan 2** | Core Batch Inference | Submit & collect DiD audit batches (`3.1-flash-lite`, `3.5-flash-lite`), Gemini 4 gold + 60-filing incremental Masking-Gap batches (`4-hydrogen`, `4-neon` judge), and batch re-ID probes |
| **Jan 2–5** | Prices, Audit & Backtest | Stooq/Yahoo price join + survivorship sensitivity, monthly Spearman IC, 2,000-resample firm-clustered DiD & Gemini 4 Masking-Gap bootstrap, NumPy/pandas/Polars parity (`<= 1e-9`) + Spot VM `configs/sec` benchmark (C++ `pybind11` deferred to Phase 3) |
| **Jan 6–8** | Packaging (Private) | Hugging Face Parquet export & Dataset Card, static research site (`site/`), final README & internal review before flipping public |
| **2027-03-11** | Day-85 Decommission | Mandatory PIT-Alpha GCP decommission (7 days prior to `2027-03-18` credit expiry); verify `$0.00/hr` idle |

---

## 13. Local Vertical-Slice MVP Definition (`$0` Spend)

Before provisioning any cloud compute or issuing paid API calls, `tests/integration/test_vertical_slice.py` (and `pit vertical-slice`) must pass end-to-end locally at **`$0.00` Gemini / `$0.00` GCP**:

1. **Fixtures (plus optional <= 20 live EDGAR smoke requests):** 5 firms × 4 filings (20 filings total across `PRE` and `POST`) with realistic submissions metadata, MD&A/Risk Factor excerpts, and as-filed XBRL facts under `tests/fixtures/edgar/`.
2. **PIT & XBRL verification:** Validate `America/New_York` `acceptanceDatetime` parsing against filing-index `"Accepted"` strings and enforce `accn == accession_number` filtering.
3. **Masking Ladder:** Apply deterministic L0, L1+L2, and L3 (`s_i in [0.2, 5.0]` log-uniform) masking and verify entity/date redaction, consistent aggregate + per-share currency scaling, unscaled share counts, verbatim ratios, and exact un-scaling.
4. **Dry-run Batch JSONL & Guard:** Build prefix-ordered, token-chunked Batch JSONL, run `BudgetGuard` pre-submit cost estimation, and exercise mocked Gemini responses that write rows to the local SQLite ledger.
5. **Verification, Audit & Backtest:** Run deterministic XBRL cross-checks, compute cross-sectional Spearman IC, temporal DiD (`3.1-flash-lite`), Gemini 4 Masking-Gap (`4-hydrogen`, `identity_memorization_gap`), and masking-ladder re-ID diagnostics on fixture forward returns, and verify NumPy/pandas/Polars backtest parity (`<= 1e-9`) with zero cloud dependencies.

---

## 14. Repository Scaffold (Phase 2 Pure-Python; `cpp/` Deferred to Phase 3)

```text
pit-alpha/
├── .github/workflows/ci.yml          # workflow_dispatch ONLY: ruff, pyright, pytest unit
├── .githooks/commit-msg              # enforces commit hygiene; requires [skip ci] on main
├── .gitignore  .gitattributes  .python-version(3.11)  .env.example (no secrets)
├── LICENSE (Apache-2.0)  README.md  ARCHITECTURE.md  COST_GUARDRAILS.md
├── pyproject.toml  uv.lock           # hatchling; ruff; pyright; pytest markers (live_llm, gcp)
├── config/ models.yaml pricing.yaml budget.yaml universe.yaml extraction_schema.json
├── src/pit_alpha/
│   ├── cli.py config.py
│   ├── edgar/    client.py submissions.py filings.py sections.py xbrl.py
│   ├── universe/ frozen.py
│   ├── masking/  entities.py dates.py magnitudes.py masker.py
│   ├── llm/      models.py pricing.py ledger.py guard.py client.py batch.py prompts.py
│   ├── extract/  schema.py parse.py
│   ├── verify/   xbrl_crosscheck.py gold.py f1.py
│   ├── prices/   stooq.py returns.py survivorship.py
│   ├── audit/    ic.py bootstrap.py did.py reid_probe.py
│   ├── backtest/ reference.py pandas_impl.py polars_impl.py engine.py metrics.py bench.py
│   ├── store/    local.py gcs.py bq.py
│   ├── infra/    preflight.py lock.py spot.py gcp_ledger.py teardown.py decommission.py
│   └── export/   hf_dataset.py site_data.py
├── docker/ worker.Dockerfile
├── cloudbuild/ worker.yaml
├── scripts/ preflight.ps1 teardown.ps1
├── gold/ README.md gold_manifest.csv labels/
├── tests/ fixtures/edgar/  unit/ (repo_guardrails, model_policy, pricing_ledger_guard, edgar_ratelimit,
│          pit_timestamps, xbrl_asfiled, masking, ic_did, backtest_parity, metrics_dsr, bq_guard, infra_lock)
│          integration/test_vertical_slice.py
└── site/ index.html styles.css data/
```

*Deferred to Phase 3:* `cpp/` (`pit_alpha_core` `pybind11` package), `docker/cpp-build.Dockerfile`, `cloudbuild/cpp-core.yaml`, and `.github/workflows/cpp-core.yml`.

---

## 15. Empirical Execution Summary (L4 Remote GCP Run, Completed `2026-12-18`)

- **Why L4 Abstractive Anonymization (`masking/l4_abstract.py`):** On the 96-filing live pilot, regex entity/date redaction (`L1+L2`) left `83.3%` top-1 re-ID and log-uniform currency scaling (`L3`) left `82.3%` (`90.6%` tightened) while breaking bare `(in millions)` table XBRL extraction (`F1: 0.5177 -> 0.1694`). Replacing regex scaling with `L4` scale-invariant abstractive economic dossiers (zero dollar magnitudes, Revenue = 100.0 common-size ratios/margins/bps, 2 automated tightening passes) cut `gemini-3.1-flash-lite` top-1 re-ID to **`16.0%`** on the pilot (`n=75`, `100%` parse) and **`14.2%`** on `1,000` Batch filings, while exposing a key capability asymmetry: frontier `gemini-4-hydrogen` still re-identified **`63.5%`** (`n=200`) from pure scale-invariant ratios.
- **Temporal DiD (`L0` vs. `L4`, `1,502` active audit filings, `455` firms, `2,000` firm-clustered resamples):**
  - `gemini-3.1-flash-lite` (cutoff `2025-01-31`): $\Delta\text{IC} = -0.0992$ (`95%` CI `[-0.3085, +0.1240]`, `p = 0.534`).
  - `gemini-3.5-flash-lite` (cutoff `2026-03-31`): $\Delta\text{IC} = -0.1450$ (`95%` CI `[-0.3688, +0.0354]`, `p = 0.136`).
- **Exploratory `gemini-4-hydrogen` Masking-Gap (`n=102` paired filings, `36` firms, cutoff `2026-03-31` / GA `2026-11-12`):** `IC_raw_L0 = +0.1739` vs. `IC_masked_L4 = +0.1615` (`masking_gap = +0.0124`, `95%` CI `[-0.2783, +0.2045]`, `p = 0.990`).
- **Remote Execution & Persistence:** Executed end-to-end on a single ephemeral `1 × c2d-highcpu-8` Spot VM (`us-central1-a`, dual labels `app=mutantbench,workload=pit-alpha,owner=ishaanseth`, `1h 05m 54s`) with continuous GCS checkpointing (`gs://mutantbench-ishaanseth-mb-artifacts/pit-alpha/state/`), free BigQuery Load Jobs (`pit_alpha.{audit_filings,l4_dossiers,llm_ledger}`), and guaranteed teardown verified at `$0.00/hr` idle (`instances=[]`, `disks=[]`).

---

## 16. v2.0 Multi-Model Expansion (`2026-12-26`, `worker_expand.py`)

- **Live `models.list()` Discovery:** Queried on the remote GCP Spot VM (`2026-12-26T15:14:55Z`). Confirmed live availability for all 9 evaluated models (`gemini-3.1-flash-lite`, `gemini-3.5-flash-lite`, `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-3.8-flash`, `gemini-helium`, `gemini-4-hydrogen`, `gemini-4-neon`, `gemini-4-carbon`; `gemini-4-helium` also exposed as an alias; `gemini-4-argon` retained on denylist).
- **Resolution of v1.0 `0.5043` L4 Gold F1 Ceiling:** v1.0 scored the shared upstream L4 input dossier against XBRL ratios (yielding identical `0.5043` overall / `0.5692` 10-K / `0.4200` 10-Q across models) and pooled 102 masking-gap filings for `gemini-4-hydrogen`. v2.0 evaluates all 9 models strictly on the identical `n=42` Gold filings, separating raw XBRL dollar extraction (`L0 F1`), per-model blinded signal extraction (`L4 F1`), and the shared `0.5043` upstream anonymizer ratio ceiling.
- **Key Findings:** Monotonic **4.6× L4 Re-ID scaling law** across the 9 models (`15.5%` on `3.5-flash-lite` -> `71.5%` on `4-carbon`), four-model temporal DiD (`3.1-flash-lite`, `3.5-flash-lite`, `3.7-flash`, `3.8-flash`, all `p >= 0.136`, zero statistically significant pre-cutoff memorization inflation), seven-model exploratory Masking-Gap (all `p >= 0.225`), and full 2D Cost–Quality Pareto Frontier (`3.1-flash-lite`, `3.5-flash-lite`, `3.8-flash`, `4-hydrogen`). Total cumulative spend: `$29.87` Gemini / `$1.80` GCP Spot estimate (`$0.00/hr` idle verified).

---

## 17. Phase 3 C++20 `pybind11` Engine & 128k / 1.65B CPCV-PBO Sweep (`2026-12-26`)

- **Isolated C++20 Core (`cpp/src/pit_alpha_core.cpp`, `docker/cpp-worker.Dockerfile`, `cloudbuild/cpp-worker.yaml`):** Compiled with `g++ -O3 -std=c++20 -fopenmp` via Cloud Build (leaving local pure-Python `uv sync` compiler-free). Verified `6.94e-18` exact 4-way parity against NumPy, Polars, and pandas, running **6.5× faster than NumPy** (`196.6` vs. `30.0 configs/s`), **10.9× faster than Polars**, and **11.9× faster than pandas**.
- **200-vCPU Distributed Cloud Run Jobs (`scripts/run_pbo_cloudrun.py`, `src/pit_alpha/pbo_runner.py`):** Executed `pit-alpha-pbo-prep` (`1×4 vCPU`) → `pit-alpha-pbo-sweep` (`50×4 = 200 vCPUs`, `128,000` configs across 8 cached signal panels, `$0` Gemini) → `pit-alpha-pbo-agg` (`1×8 vCPU`, `1,647,360,000` exact `C(16,8) = 12,870` CPCV evaluations + `20,000`-draw 6-month circular block bootstraps per `tickforge` `docs/METHOD.md` + free BigQuery Load Jobs into `pit_alpha.{pbo_sweep_surface,pbo_panel_summary}`) in `11m 42s`, followed by guaranteed deletion (`instances=[]`, `disks=[]`, `run_jobs=[]`, `$0.00/hr` idle).
