"""Static site JSON exporter keeping temporal_did separate from identity_memorization_gap."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from pit_alpha.audit.did import MaskingGapResult, TemporalDiDResult
from pit_alpha.audit.reid_probe import MaskingLadderReport
from pit_alpha.backtest.bench import BenchmarkRow


def export_site_payload(
    *,
    out_path: Path,
    temporal_did: list[TemporalDiDResult],
    masking_gap: list[MaskingGapResult],
    masking_ladder: MaskingLadderReport | None = None,
    backtest_bench: list[BenchmarkRow] | None = None,
) -> Path:
    """Write site/data/summary.json with explicit metric_type separation."""
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "temporal_did": [asdict(item) for item in temporal_did],
        "identity_memorization_gap": [asdict(item) for item in masking_gap],
        "masking_ladder_pilot": asdict(masking_ladder) if masking_ladder is not None else None,
        "backtest_benchmarks": [asdict(row) for row in (backtest_bench or [])],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path
