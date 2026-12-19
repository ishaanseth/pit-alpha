"""Standalone Spot VM command builder (no MIG, dual labels, DELETE termination, PGA)."""

from __future__ import annotations

from pit_alpha.config import GcpBudgetConfig


def build_spot_launch_command(
    instance_name: str,
    cfg: GcpBudgetConfig,
) -> list[str]:
    """Build gcloud command for 1 x c2d-highcpu-8 standalone Spot VM (never a MIG)."""
    if cfg.worker_disk_gb > 50:
        raise ValueError(f"Boot disk size must be <= 50 GB, got {cfg.worker_disk_gb}")
    if cfg.worker_disk_type not in ("pd-balanced", "pd-standard"):
        raise ValueError(f"Unsupported disk type: {cfg.worker_disk_type}")
    required_labels = {"app": "mutantbench", "workload": "pit-alpha", "owner": "ishaanseth"}
    for key, expected in required_labels.items():
        if cfg.vm_labels.get(key) != expected:
            raise ValueError(
                f"Dual-label guardrail violated: expected {key}={expected}, "
                f"got {cfg.vm_labels.get(key)!r}"
            )
    labels_arg = ",".join(f"{k}={v}" for k, v in sorted(cfg.vm_labels.items()))
    return [
        "gcloud",
        "compute",
        "instances",
        "create",
        instance_name,
        f"--project={cfg.project_id}",
        f"--zone={cfg.zone}",
        f"--source-instance-template={cfg.instance_template}",
        "--provisioning-model=SPOT",
        "--instance-termination-action=DELETE",
        f"--max-run-duration={cfg.max_run_duration_hours}h",
        "--no-address",
        f"--subnet={cfg.subnet}",
        f"--labels={labels_arg}",
    ]
