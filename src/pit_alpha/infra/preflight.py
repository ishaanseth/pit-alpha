"""GCP quota preflight, kill-switch presence check, and compute freeze enforcement."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from pit_alpha.config import BudgetConfig, parse_utc


class PreflightError(RuntimeError):
    """Raised when GCP quota, kill switch, concurrency, or freeze-date checks fail."""


@dataclass(frozen=True)
class QuotaSnapshot:
    cpus_all_regions: int
    c2d_cpus: int
    preemptible_cpus: int
    cpus: int


@dataclass(frozen=True)
class PreflightReport:
    usable_vcpus: int
    killswitch_active: bool
    budget_topic_exists: bool
    active_pit_alpha_vms: int
    machine_type: str
    approved: bool


def compute_usable_vcpus(quotas: QuotaSnapshot) -> int:
    """Compute usable Spot vCPUs: Spot draws from PREEMPTIBLE_CPUS when > 0, else CPUS."""
    spot_pool = quotas.preemptible_cpus if quotas.preemptible_cpus > 0 else quotas.cpus
    return min(quotas.cpus_all_regions, quotas.c2d_cpus, spot_pool)


def evaluate_preflight(
    *,
    quotas: QuotaSnapshot,
    killswitch_active: bool,
    budget_topic_exists: bool,
    active_pit_alpha_vms: int,
    budget_cfg: BudgetConfig,
    at_utc: datetime | None = None,
) -> PreflightReport:
    """Enforce kill switch, compute freeze date, quota >= 8 vCPUs, and single-VM concurrency."""
    ts = parse_utc(at_utc) if at_utc is not None else datetime.now(UTC)
    freeze_dt = parse_utc(budget_cfg.deadlines.gcp_compute_freeze_utc)
    if ts >= freeze_dt:
        raise PreflightError(
            f"New paid GCP compute is frozen from {budget_cfg.deadlines.gcp_compute_freeze_utc}."
        )
    if not killswitch_active:
        raise PreflightError(
            f"Kill-switch function {budget_cfg.gcp.killswitch_function!r} is not ACTIVE."
        )
    if not budget_topic_exists:
        raise PreflightError(
            f"Budget Pub/Sub topic {budget_cfg.gcp.budget_alerts_topic!r} does not exist."
        )
    if active_pit_alpha_vms > 0:
        raise PreflightError(
            f"Found {active_pit_alpha_vms} active PIT-Alpha VM(s); global CPUS_ALL_REGIONS=12 "
            "allows strictly 1 concurrent c2d-highcpu-8 VM."
        )
    usable = compute_usable_vcpus(quotas)
    if usable < budget_cfg.gcp.worker_vcpus:
        raise PreflightError(
            f"Insufficient usable vCPUs ({usable} < {budget_cfg.gcp.worker_vcpus}) "
            f"for {budget_cfg.gcp.worker_machine_type}."
        )
    return PreflightReport(
        usable_vcpus=usable,
        killswitch_active=killswitch_active,
        budget_topic_exists=budget_topic_exists,
        active_pit_alpha_vms=active_pit_alpha_vms,
        machine_type=budget_cfg.gcp.worker_machine_type,
        approved=True,
    )
