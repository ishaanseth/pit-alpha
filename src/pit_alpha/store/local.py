"""Local PyArrow Parquet read/write helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


def write_parquet_records(records: list[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(records)
    pq.write_table(table, path)
    return path


def read_parquet_records(path: Path) -> list[dict[str, Any]]:
    table = pq.read_table(path)
    return table.to_pylist()
