"""Unit tests for dual lock sentinels, quota preflight, dual VM labels, teardown, and GCP ledger."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from pit_alpha.config import load_budget_config
from pit_alpha.infra.decommission import DECOMMISSION_DEADLINE_UTC, days_until_decommission
from pit_alpha.infra.gcp_ledger import GcpBudgetError, GcpSpendLedger
from pit_alpha.infra.lock import KillSwitchLockedError, assert_not_locked
from pit_alpha.infra.preflight import (
    PreflightError,
    QuotaSnapshot,
    compute_usable_vcpus,
    evaluate_preflight,
)
from pit_alpha.infra.spot import build_spot_launch_command
from pit_alpha.infra.teardown import build_teardown_list_commands, verify_zero_idle_burn


def test_dual_lock_sentinels_block_execution(tmp_path: Path) -> None:
    cfg = load_budget_config()
    assert_not_locked(cfg.gcp.lock_sentinels, local_root=tmp_path)

    # Project-level kill-switch sentinel blocks
    (tmp_path / "control").mkdir(parents=True)
    (tmp_path / "control" / "LOCKED").write_text("locked", encoding="utf-8")
    with pytest.raises(KillSwitchLockedError):
        assert_not_locked(cfg.gcp.lock_sentinels, local_root=tmp_path)
    (tmp_path / "control" / "LOCKED").unlink()

    # PIT-Alpha-level sentinel also blocks
    (tmp_path / "pit-alpha" / "control").mkdir(parents=True)
    (tmp_path / "pit-alpha" / "control" / "LOCKED").write_text("locked", encoding="utf-8")
    with pytest.raises(KillSwitchLockedError):
        assert_not_locked(cfg.gcp.lock_sentinels, local_root=tmp_path)


def test_quota_preflight_freeze_and_concurrency() -> None:
    cfg = load_budget_config()
    measured = QuotaSnapshot(cpus_all_regions=12, c2d_cpus=100, preemptible_cpus=0, cpus=24)
    assert compute_usable_vcpus(measured) == 12

    report = evaluate_preflight(
        quotas=measured,
        killswitch_active=True,
        budget_topic_exists=True,
        active_pit_alpha_vms=0,
        budget_cfg=cfg,
        at_utc=datetime(2026, 12, 20, 0, 0, tzinfo=UTC),
    )
    assert report.approved is True
    assert report.machine_type == "c2d-highcpu-8"

    # Second concurrent VM blocked
    with pytest.raises(PreflightError, match="strictly 1 concurrent"):
        evaluate_preflight(
            quotas=measured,
            killswitch_active=True,
            budget_topic_exists=True,
            active_pit_alpha_vms=1,
            budget_cfg=cfg,
            at_utc=datetime(2026, 12, 20, 0, 0, tzinfo=UTC),
        )

    # Compute freeze date (2027-03-04) blocks
    with pytest.raises(PreflightError, match="frozen"):
        evaluate_preflight(
            quotas=measured,
            killswitch_active=True,
            budget_topic_exists=True,
            active_pit_alpha_vms=0,
            budget_cfg=cfg,
            at_utc=datetime(2027, 3, 4, 0, 0, tzinfo=UTC),
        )


def test_dual_vm_labels_teardown_filter_and_gcp_ledger(tmp_path: Path) -> None:
    cfg = load_budget_config()
    cmd = build_spot_launch_command("pit-alpha-w1", cfg.gcp)
    assert "--source-instance-template=pit-alpha-worker-template" in cmd
    assert "--provisioning-model=SPOT" in cmd
    assert "--instance-termination-action=DELETE" in cmd
    assert "--no-address" in cmd
    assert "--labels=app=mutantbench,owner=ishaanseth,workload=pit-alpha" in cmd

    td_cmds = build_teardown_list_commands(cfg.gcp)
    assert "--filter=labels.workload=pit-alpha" in td_cmds["instances"]
    assert "--filter=labels.workload=pit-alpha" in td_cmds["disks"]
    assert verify_zero_idle_burn([], []) is True
    assert verify_zero_idle_burn([{"name": "vm"}], []) is False

    ledger = GcpSpendLedger(
        tmp_path / "gcp.sqlite", cumulative_cap_usd=150.0, single_launch_cap_usd=10.0
    )
    with pytest.raises(GcpBudgetError, match="single-launch cap"):
        ledger.check_and_record_launch(workload="backtest", estimated_gross_usd=10.50)

    total = ledger.check_and_record_launch(workload="edgar", estimated_gross_usd=2.50)
    assert total == pytest.approx(2.50)

    assert DECOMMISSION_DEADLINE_UTC == "2027-03-11T00:00:00Z"
    assert days_until_decommission(datetime(2027, 3, 10, 0, 0, tzinfo=UTC)) == pytest.approx(1.0)
