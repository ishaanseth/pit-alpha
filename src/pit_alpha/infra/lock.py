"""Dual kill-switch LOCKED sentinel verification (control/LOCKED & pit-alpha/control/LOCKED)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path


class KillSwitchLockedError(RuntimeError):
    """Raised when either project-level or PIT-Alpha-level LOCKED sentinel is present."""


def assert_not_locked(
    sentinel_paths: list[str],
    *,
    local_root: Path | None = None,
    gcs_exists_fn: Callable[[str], bool] | None = None,
    bucket: str | None = None,
) -> None:
    """Abort execution if any configured LOCKED sentinel exists locally or in GCS."""
    for rel_path in sentinel_paths:
        clean_rel = rel_path.strip("/")
        if local_root is not None:
            candidate = local_root / clean_rel
            if candidate.exists():
                raise KillSwitchLockedError(
                    f"Kill-switch sentinel detected at {candidate}; refusing to run."
                )
        if gcs_exists_fn is not None and bucket is not None:
            uri = f"gs://{bucket}/{clean_rel}"
            if gcs_exists_fn(uri):
                raise KillSwitchLockedError(
                    f"Kill-switch sentinel detected at {uri}; refusing to run."
                )
