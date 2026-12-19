"""PIT-Alpha scoped teardown command builder (labels.workload=pit-alpha) & idle verifier."""

from __future__ import annotations

from pit_alpha.config import GcpBudgetConfig


def build_teardown_list_commands(cfg: GcpBudgetConfig) -> dict[str, list[str]]:
    """Return gcloud commands filtered strictly on labels.workload=pit-alpha."""
    if cfg.teardown_label_filter != "labels.workload=pit-alpha":
        raise ValueError(
            f"Teardown filter must be 'labels.workload=pit-alpha', "
            f"got {cfg.teardown_label_filter!r}"
        )
    return {
        "instances": [
            "gcloud",
            "compute",
            "instances",
            "list",
            f"--project={cfg.project_id}",
            f"--filter={cfg.teardown_label_filter}",
            "--format=json",
        ],
        "disks": [
            "gcloud",
            "compute",
            "disks",
            "list",
            f"--project={cfg.project_id}",
            f"--filter={cfg.teardown_label_filter}",
            "--format=json",
        ],
    }


def verify_zero_idle_burn(
    instances: list[dict[str, object]], disks: list[dict[str, object]]
) -> bool:
    """Confirm $0.00/hr idle state: zero running VMs and zero persistent disks."""
    return len(instances) == 0 and len(disks) == 0
