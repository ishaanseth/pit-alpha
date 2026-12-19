"""BigQuery Load-Job-only writer and dry-run + maximum_bytes_billed query guard."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

DEFAULT_MAX_BYTES_BILLED = 10 * 1024**3  # 10 GB


class BigQueryGuardError(RuntimeError):
    """Raised when a BigQuery query exceeds maximum_bytes_billed or uses forbidden APIs."""


class DryRunClient(Protocol):
    def estimate_query_bytes(self, sql: str) -> int: ...


@dataclass(frozen=True)
class LoadJobSpec:
    project_id: str
    dataset_id: str
    table_id: str
    source_uri: str
    source_format: str
    partition_field: str
    write_disposition: str = "WRITE_APPEND"


def build_free_load_job_spec(
    *,
    project_id: str,
    dataset_id: str,
    table_id: str,
    source_uri: str,
    source_format: str = "PARQUET",
    partition_field: str = "acceptance_date",
    write_disposition: str = "WRITE_APPEND",
) -> LoadJobSpec:
    """Build a free BigQuery Load Job spec (zero streaming inserts)."""
    if not source_uri.startswith("gs://"):
        raise BigQueryGuardError(f"Load job source_uri must be a gs:// URI, got {source_uri!r}")
    if source_format not in ("PARQUET", "NEWLINE_DELIMITED_JSON"):
        raise BigQueryGuardError(f"Unsupported load format: {source_format!r}")
    return LoadJobSpec(
        project_id=project_id,
        dataset_id=dataset_id,
        table_id=table_id,
        source_uri=source_uri,
        source_format=source_format,
        partition_field=partition_field,
        write_disposition=write_disposition,
    )


def validate_query_dry_run(
    sql: str,
    client: DryRunClient,
    *,
    max_bytes_billed: int = DEFAULT_MAX_BYTES_BILLED,
) -> int:
    """Run mandatory dry-run byte check and refuse queries above max_bytes_billed."""
    estimated = int(client.estimate_query_bytes(sql))
    if estimated > max_bytes_billed:
        raise BigQueryGuardError(
            f"Query dry-run estimated {estimated:,} bytes, exceeding "
            f"maximum_bytes_billed={max_bytes_billed:,} bytes."
        )
    return estimated


def insert_rows_json(*_args: Any, **_kwargs: Any) -> None:
    """Explicitly blocked: BigQuery streaming inserts are forbidden by COST_GUARDRAILS.md."""
    raise BigQueryGuardError(
        "BigQuery streaming inserts are strictly forbidden; write Parquet/JSONL to GCS "
        "and use free Load Jobs."
    )
