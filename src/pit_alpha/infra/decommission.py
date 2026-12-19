"""Mandatory Day-85 decommission deadline (2027-03-11) and checklist."""

from __future__ import annotations

from datetime import UTC, datetime

from pit_alpha.config import parse_utc

DECOMMISSION_DEADLINE_UTC = "2027-03-11T00:00:00Z"
CREDIT_EXPIRY_UTC = "2027-03-18T00:00:00Z"

DECOMMISSION_CHECKLIST: tuple[str, ...] = (
    "Delete all Compute Engine instances matching labels.workload=pit-alpha (instances list == [])",
    "Delete all persistent disks matching labels.workload=pit-alpha (disks list == [])",
    "Delete instance template pit-alpha-worker-template",
    "Prune PIT-Alpha container images in Artifact Registry (<= 0.5 GB total)",
    "Verify GCS pit-alpha/ + total bucket size <= 5 GB in us-central1",
    "Verify BigQuery pit_alpha + total project storage <= 10 GB",
    "Confirm Hugging Face dataset and GitHub Pages serve at $0.00/mo",
    "Verify project-wide idle burn rate is $0.00/hr",
)


def days_until_decommission(at_utc: datetime | None = None) -> float:
    ts = parse_utc(at_utc) if at_utc is not None else datetime.now(UTC)
    deadline = parse_utc(DECOMMISSION_DEADLINE_UTC)
    return (deadline - ts).total_seconds() / 86400.0
