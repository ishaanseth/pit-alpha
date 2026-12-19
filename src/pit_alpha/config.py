"""Typed configuration loaders for PIT-Alpha YAML and JSON config files."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


def repo_root() -> Path:
    """Return the repository root containing the config/ directory."""
    here = Path(__file__).resolve()
    for parent in (here.parent, *here.parents):
        if (parent / "config").is_dir() and (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd()


def parse_utc(value: str | datetime) -> datetime:
    """Parse an ISO-8601 timestamp string or datetime into an aware UTC datetime."""
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo is not None else value.replace(tzinfo=UTC)
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


class PricingWindow(BaseModel):
    effective_from: str
    effective_until: str | None = None
    input_per_million: float
    output_per_million: float


class ModelPricingSpec(BaseModel):
    family: str
    live_cutoff_utc: str | None = None
    min_headroom_usd: float | None = None
    windows: list[PricingWindow]


class PricingConfig(BaseModel):
    as_of: str
    pricing_source: str
    batch_discount: float = 0.50
    cached_input_multiplier: float = 0.25
    models: dict[str, ModelPricingSpec]


class ModelPolicySpec(BaseModel):
    family: str
    published_cutoff: str | None = None
    ga_date: str | None = None
    shutdown_date: str | None = None
    shutdown_replacement: str | None = None
    thinking_level: str
    allowed_thinking_levels: list[str]
    extraction_max_output_tokens: int
    reid_max_output_tokens: int
    did_eligible: bool = False
    masking_gap_eligible: bool = False
    roles: list[str] = Field(default_factory=list)


class ModelsConfig(BaseModel):
    as_of: str
    forbidden_parameters: list[str]
    denylist_patterns: list[str]
    fallbacks: dict[str, str]
    allowlist: dict[str, ModelPolicySpec]


class GeminiBudgetConfig(BaseModel):
    total_cap_usd: float = 35.00
    dev_live_cap_usd: float = 4.00
    pilot_output_safety_factor: float = 1.2
    max_batch_chunk_input_tokens: int = 1_500_000
    ladder_pilot_max_calls_31_flash_lite: int = 1600
    smoke_max_calls_per_model: int = 20
    gemini4_masking_gap_max_filings: int = 120
    reid_top1_max_gate: float = 0.10
    reid_top1_hard_stop: float = 0.30


class GcpBudgetConfig(BaseModel):
    project_id: str
    region: str
    zone: str
    bucket: str
    gcs_prefix: str
    bq_dataset: str
    subnet: str
    instance_template: str
    killswitch_function: str
    budget_alerts_topic: str
    cumulative_cap_usd: float = 150.00
    single_launch_cap_usd: float = 10.00
    bq_max_bytes_billed: int = 10 * 1024**3
    worker_machine_type: str = "c2d-highcpu-8"
    worker_vcpus: int = 8
    worker_disk_gb: int = 30
    worker_disk_type: str = "pd-balanced"
    max_run_duration_hours: int = 6
    vm_labels: dict[str, str]
    teardown_label_filter: str
    lock_sentinels: list[str]


class DeadlinesConfig(BaseModel):
    gemini4_live_cutoff_utc: str
    gcp_compute_freeze_utc: str
    gcp_decommission_utc: str
    gcp_credit_expiry_utc: str


class BudgetConfig(BaseModel):
    gemini: GeminiBudgetConfig
    gcp: GcpBudgetConfig
    deadlines: DeadlinesConfig


class WindowConfig(BaseModel):
    pre_start: date
    pre_end: date
    excluded_gap_start: date
    excluded_gap_end: date
    post_start: date
    post_end: date


class SamplesConfig(BaseModel):
    audit_filings_total: int
    audit_filings_pre: int
    audit_filings_post: int
    gold_filings: int
    gemini4_masking_gap_filings: int
    pilot_ladder_filings: int
    pilot_target_10k_share: float = 0.25
    pilot_target_10q_share: float = 0.75
    unified_prompt_token_cap: int = 8000


class MaskingConfig(BaseModel):
    l3_scale_min: float = 0.2
    l3_scale_max: float = 5.0
    l3_scale_distribution: str = "log_uniform"
    reid_top1_max_gate: float = 0.10
    scale_per_share_currency: bool = True
    scale_share_counts: bool = False
    preserve_ratios_verbatim: bool = True


class UniverseConfig(BaseModel):
    freeze_date: date
    target_firms: int
    excluded_sic_prefixes: list[str]
    windows: WindowConfig
    samples: SamplesConfig
    masking: MaskingConfig


def _load_yaml(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return raw


def load_pricing_config(config_dir: Path | None = None) -> PricingConfig:
    base = config_dir or (repo_root() / "config")
    return PricingConfig.model_validate(_load_yaml(base / "pricing.yaml"))


def load_models_config(config_dir: Path | None = None) -> ModelsConfig:
    base = config_dir or (repo_root() / "config")
    return ModelsConfig.model_validate(_load_yaml(base / "models.yaml"))


def load_budget_config(config_dir: Path | None = None) -> BudgetConfig:
    base = config_dir or (repo_root() / "config")
    return BudgetConfig.model_validate(_load_yaml(base / "budget.yaml"))


def load_universe_config(config_dir: Path | None = None) -> UniverseConfig:
    base = config_dir or (repo_root() / "config")
    return UniverseConfig.model_validate(_load_yaml(base / "universe.yaml"))


def load_extraction_schema(config_dir: Path | None = None) -> dict[str, Any]:
    base = config_dir or (repo_root() / "config")
    data = json.loads((base / "extraction_schema.json").read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("extraction_schema.json must contain a JSON object")
    return data
