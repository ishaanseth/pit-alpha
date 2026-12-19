"""Frozen 2022-12-31 CY2022 revenue universe and PRE/POST window classification."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

from pit_alpha.config import UniverseConfig


@dataclass(frozen=True)
class UniverseIssuer:
    cik: str
    entity_name: str
    sic: str
    cy2022_revenue: float
    size_tercile: str


def rank_frozen_universe(
    frame_rows: list[dict[str, Any]],
    cfg: UniverseConfig,
    *,
    top_n: int | None = None,
) -> list[UniverseIssuer]:
    """Rank US operating companies by CY2022 revenue and assign size terciles."""
    limit = top_n if top_n is not None else cfg.target_firms
    by_cik: dict[str, dict[str, Any]] = {}
    for row in frame_rows:
        sic = str(row.get("sic", "")).strip()
        if any(sic.startswith(prefix) for prefix in cfg.excluded_sic_prefixes):
            continue
        val = row.get("val")
        if not isinstance(val, (int, float)) or float(val) <= 0:
            continue
        cik = str(row.get("cik", "")).zfill(10)
        prev = by_cik.get(cik)
        if prev is None or float(val) > float(prev["val"]):
            by_cik[cik] = {
                "cik": cik,
                "entity_name": str(row.get("entityName", "")).strip(),
                "sic": sic,
                "val": float(val),
            }

    ranked = sorted(by_cik.values(), key=lambda r: (-float(r["val"]), str(r["cik"])))[:limit]
    n = len(ranked)
    issuers: list[UniverseIssuer] = []
    for idx, item in enumerate(ranked):
        if n == 0:
            tercile = "Mid"
        elif idx < n / 3:
            tercile = "Large"
        elif idx < (2 * n) / 3:
            tercile = "Mid"
        else:
            tercile = "Small"
        issuers.append(
            UniverseIssuer(
                cik=str(item["cik"]),
                entity_name=str(item["entity_name"]),
                sic=str(item["sic"]),
                cy2022_revenue=float(item["val"]),
                size_tercile=tercile,
            )
        )
    return issuers


def classify_window(acceptance_date: date, cfg: UniverseConfig) -> str:
    """Classify an acceptance date (ET) into PRE, POST, EXCLUDED_GAP, or OUT_OF_RANGE."""
    w = cfg.windows
    if w.pre_start <= acceptance_date <= w.pre_end:
        return "PRE"
    if w.post_start <= acceptance_date <= w.post_end:
        return "POST"
    if w.excluded_gap_start <= acceptance_date <= w.excluded_gap_end:
        return "EXCLUDED_GAP"
    return "OUT_OF_RANGE"
