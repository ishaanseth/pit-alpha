"""Hugging Face Parquet exporter enforcing zero raw equity price redistribution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pit_alpha.store.local import write_parquet_records

FORBIDDEN_RAW_PRICE_COLUMNS: frozenset[str] = frozenset(
    {
        "open_price",
        "high_price",
        "low_price",
        "close_price",
        "adj_close",
        "stooq_open",
        "stooq_close",
        "yahoo_open",
        "yahoo_close",
    }
)


def assert_no_raw_price_columns(records: list[dict[str, Any]]) -> None:
    """Refuse to export any dataset containing raw third-party OHLC equity bars."""
    for row in records:
        bad = FORBIDDEN_RAW_PRICE_COLUMNS.intersection(row.keys())
        if bad:
            raise ValueError(f"Refusing to redistribute raw equity price columns: {sorted(bad)}")


def export_hf_parquet_bundle(
    *,
    out_dir: Path,
    temporal_did_rows: list[dict[str, Any]],
    masking_gap_rows: list[dict[str, Any]],
    ladder_rows: list[dict[str, Any]],
) -> dict[str, Path]:
    """Write separate Parquet tables for temporal DiD, Gemini 4 Masking-Gap, and masking ladder."""
    for rows in (temporal_did_rows, masking_gap_rows, ladder_rows):
        assert_no_raw_price_columns(rows)

    paths: dict[str, Path] = {}
    if temporal_did_rows:
        paths["temporal_did"] = write_parquet_records(
            temporal_did_rows, out_dir / "temporal_did.parquet"
        )
    if masking_gap_rows:
        paths["identity_memorization_gap"] = write_parquet_records(
            masking_gap_rows, out_dir / "identity_memorization_gap.parquet"
        )
    if ladder_rows:
        paths["masking_ladder_pilot"] = write_parquet_records(
            ladder_rows, out_dir / "masking_ladder_pilot.parquet"
        )
    return paths
