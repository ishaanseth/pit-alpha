"""End-to-end $0 local vertical-slice integration test over 5-firm x 4-filing fixtures."""

from __future__ import annotations

from pathlib import Path

from pit_alpha.config import repo_root
from pit_alpha.vertical_slice import run_local_vertical_slice


def test_local_vertical_slice_zero_cost_end_to_end(tmp_path: Path) -> None:
    fixtures_dir = repo_root() / "tests" / "fixtures" / "edgar"
    summary = run_local_vertical_slice(fixtures_dir, work_dir=tmp_path)

    assert summary["n_filings"] == 20
    assert summary["batch_chunks_written"] >= 1
    assert summary["gemini_live_spend_usd"] == 0.0
    assert summary["projected_batch_usd"] > 0.0
    assert summary["xbrl_match_rate"] == 1.0
    assert summary["missing_return_share"] == 0.0
    assert summary["l3_top1_reid"] <= 0.10
    assert summary["reid_source"] == "synthetic_fixture_only"
    assert summary["l3_gate_passed"] is True
    assert summary["max_backend_parity_err"] <= 1e-9
    assert summary["site_json_exists"] is True
