"""GCS URI builder for isolated pit-alpha/ prefix inside the reused project bucket."""

from __future__ import annotations

from pit_alpha.config import GcpBudgetConfig


def gcs_uri(cfg: GcpBudgetConfig, *parts: str) -> str:
    clean_parts = [p.strip("/") for p in parts if p and p.strip("/")]
    suffix = "/".join([cfg.gcs_prefix.strip("/"), *clean_parts])
    return f"gs://{cfg.bucket}/{suffix}"
