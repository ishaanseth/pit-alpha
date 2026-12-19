"""Unit tests for BigQuery dry-run byte guard, free Load Jobs, and streaming-insert ban."""

from __future__ import annotations

import pytest

from pit_alpha.store.bq import (
    DEFAULT_MAX_BYTES_BILLED,
    BigQueryGuardError,
    build_free_load_job_spec,
    insert_rows_json,
    validate_query_dry_run,
)


class _StubDryRunClient:
    def __init__(self, byte_estimate: int) -> None:
        self._bytes = byte_estimate

    def estimate_query_bytes(self, sql: str) -> int:
        assert sql
        return self._bytes


def test_bq_dry_run_enforces_10gb_cap() -> None:
    ok = validate_query_dry_run(
        "SELECT * FROM pit_alpha.filings",
        _StubDryRunClient(512 * 1024**2),
        max_bytes_billed=DEFAULT_MAX_BYTES_BILLED,
    )
    assert ok == 512 * 1024**2

    with pytest.raises(BigQueryGuardError, match="exceeding maximum_bytes_billed"):
        validate_query_dry_run(
            "SELECT * FROM pit_alpha.filings",
            _StubDryRunClient(DEFAULT_MAX_BYTES_BILLED + 1),
            max_bytes_billed=DEFAULT_MAX_BYTES_BILLED,
        )


def test_free_load_job_only_and_streaming_forbidden() -> None:
    spec = build_free_load_job_spec(
        project_id="mutantbench-ishaanseth",
        dataset_id="pit_alpha",
        table_id="filings",
        source_uri="gs://mutantbench-ishaanseth-mb-artifacts/pit-alpha/parquet/filings.parquet",
    )
    assert spec.partition_field == "acceptance_date"
    assert spec.source_format == "PARQUET"

    with pytest.raises(BigQueryGuardError, match="streaming inserts are strictly forbidden"):
        insert_rows_json("pit_alpha.filings", [{"a": 1}])
