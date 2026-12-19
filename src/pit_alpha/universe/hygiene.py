"""Stage 0 Universe Hygiene: separate equity delistings from private debt-only 10-K filers."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from pit_alpha.config import UniverseConfig
from pit_alpha.edgar.client import EdgarClient
from pit_alpha.store.local import read_parquet_records, write_parquet_records

PUBLIC_EQUITY_FORMS: frozenset[str] = frozenset(
    {
        "25-NSE",
        "15-12B",
        "DEF 14A",
        "DEFA14A",
        "DEFM14A",
        "SC 13D",
        "SC 13D/A",
        "SC 13G",
        "SC 13G/A",
        "SC TO-T",
        "SC TO-I",
        "SC 14D9",
    }
)


def classify_absent_issuer(sub_json: dict[str, Any], *, min_filing_date: str = "2022-01-01") -> str:
    """Classify an issuer absent from current exchange list.

    Returns:
      - 'public_equity_delisted_or_acquired' if it had public equity in 2022-2026 (historical
        tickers/exchange listing OR 2022+ public-equity SEC forms such as 25-NSE / 15-12B /
        DEF 14A / DEFM14A / SC 13D / SC 13G / SC TO).
      - 'non_equity_debt_or_subsidiary' if it had no public equity in 2022 (private debt-only
        10-K filer or pre-2022 wholly-owned subsidiary).
    """
    tickers = [str(t).strip() for t in (sub_json.get("tickers") or []) if t]
    exchanges = [str(e).strip() for e in (sub_json.get("exchanges") or []) if e]
    if tickers or exchanges:
        return "public_equity_delisted_or_acquired"
    recent = sub_json.get("filings", {}).get("recent", {})
    forms = recent.get("form", []) or []
    dates = recent.get("filingDate", []) or []
    for form, fdate in zip(forms, dates, strict=False):
        if str(fdate) >= min_filing_date and str(form) in PUBLIC_EQUITY_FORMS:
            return "public_equity_delisted_or_acquired"
    return "non_equity_debt_or_subsidiary"


def run_universe_hygiene(
    *,
    client: EdgarClient,
    universe_cfg: UniverseConfig,
    data_dir: Path,
) -> dict[str, Any]:
    """Exclude private debt/subsidiary 10-K filers and recompute clean equity survivorship."""
    raw_rows = read_parquet_records(data_dir / "universe_frozen_2022.parquet")
    prices_dir = data_dir / "prices"
    pre_start, pre_end = universe_cfg.windows.pre_start, universe_cfg.windows.pre_end
    post_start, post_end = universe_cfg.windows.post_start, universe_cfg.windows.post_end

    clean_rows: list[dict[str, Any]] = []
    excluded_non_equity: list[dict[str, Any]] = []
    true_delistings: list[dict[str, Any]] = []

    for row in raw_rows:
        cik = str(row["cik"]).zfill(10)
        in_current = bool(row.get("in_current_exchange_list", bool(row.get("ticker"))))
        ticker = str(row.get("ticker") or "").upper().strip()

        if in_current and ticker:
            row["issuer_class"] = "active_public_equity"
            clean_rows.append(row)
            continue

        # Absent from current exchange list -> inspect cached/live submissions JSON
        try:
            sub_json = json.loads(
                client.get_text(f"https://data.sec.gov/submissions/CIK{cik}.json")
            )
            cls = classify_absent_issuer(sub_json)
            hist_tickers = [str(t).upper().strip() for t in (sub_json.get("tickers") or []) if t]
            if not ticker and hist_tickers:
                ticker = hist_tickers[0]
        except Exception:
            cls = "non_equity_debt_or_subsidiary"

        row_copy = {**row, "ticker": ticker, "issuer_class": cls}
        if cls == "non_equity_debt_or_subsidiary":
            excluded_non_equity.append(row_copy)
        else:
            true_delistings.append(row_copy)
            clean_rows.append(row_copy)

    # Re-assign size terciles cleanly on the public-equity universe
    clean_rows.sort(key=lambda r: (-float(r["cy2022_revenue"]), str(r["cik"])))
    n_clean = len(clean_rows)
    for idx, r in enumerate(clean_rows):
        if idx < n_clean / 3:
            r["size_tercile"] = "Large"
        elif idx < (2 * n_clean) / 3:
            r["size_tercile"] = "Mid"
        else:
            r["size_tercile"] = "Small"

    write_parquet_records(clean_rows, data_dir / "universe_public_equity_2022.parquet")

    # Compute cleaned PRE/POST survivorship across public-equity universe using cached prices
    by_tercile: dict[str, dict[str, int]] = {
        t: {
            "total": 0,
            "true_delistings": 0,
            "pre_available": 0,
            "pre_missing": 0,
            "post_available": 0,
            "post_missing": 0,
        }
        for t in ("Large", "Mid", "Small")
    }

    for r in clean_rows:
        t = str(r["size_tercile"])
        b = by_tercile[t]
        b["total"] += 1
        if r["issuer_class"] == "public_equity_delisted_or_acquired":
            b["true_delistings"] += 1
        tick = str(r.get("ticker") or "").upper().strip()
        dates: list[date] = []
        if tick:
            pfile = prices_dir / f"{tick.replace('/', '_')}.json"
            if pfile.exists():
                pdata = json.loads(pfile.read_text(encoding="utf-8"))
                dates = [date.fromisoformat(x["d"]) for x in pdata.get("bars", [])]
        has_pre = any(pre_start <= d <= pre_end for d in dates)
        has_post = any(post_start <= d <= post_end for d in dates)
        b["pre_available" if has_pre else "pre_missing"] += 1
        b["post_available" if has_post else "post_missing"] += 1

    totals = {
        k: sum(by_tercile[t][k] for t in ("Large", "Mid", "Small"))
        for k in (
            "total",
            "true_delistings",
            "pre_available",
            "pre_missing",
            "post_available",
            "post_missing",
        )
    }

    report = {
        "raw_frozen_universe": len(raw_rows),
        "excluded_non_equity_debt_or_subsidiaries": len(excluded_non_equity),
        "excluded_examples": [str(r["entity_name"]) for r in excluded_non_equity[:10]],
        "cleaned_public_equity_universe": n_clean,
        "true_2023_2026_public_delistings_or_acquisitions": len(true_delistings),
        "delisted_examples": [str(r["entity_name"]) for r in true_delistings[:10]],
        "overall": {
            **totals,
            "pre_missing_share": round(totals["pre_missing"] / max(1, totals["total"]), 4),
            "post_missing_share": round(totals["post_missing"] / max(1, totals["total"]), 4),
        },
        "by_tercile": {
            t: {
                **vals,
                "pre_missing_share": round(vals["pre_missing"] / max(1, vals["total"]), 4),
                "post_missing_share": round(vals["post_missing"] / max(1, vals["total"]), 4),
            }
            for t, vals in by_tercile.items()
        },
    }
    (data_dir / "survivorship_clean_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return report
