"""Temporal DiD (Flash-Lite only) and distinct Gemini 4 Masking-Gap estimator."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

from pit_alpha.audit.bootstrap import BootstrapResult, firm_clustered_bootstrap
from pit_alpha.audit.ic import SignalObservation, monthly_mean_ic
from pit_alpha.config import ModelsConfig
from pit_alpha.llm.models import assert_did_eligible, validate_model_allowed


@dataclass(frozen=True)
class TemporalDiDResult:
    model: str
    metric_type: Literal["temporal_did"]
    ic_visible_pre: float
    ic_masked_pre: float
    ic_visible_post: float
    ic_masked_post: float
    delta_ic: float
    bootstrap: BootstrapResult


@dataclass(frozen=True)
class MaskingGapResult:
    model: str
    metric_type: Literal["identity_memorization_gap"]
    label: str
    n_paired_filings: int
    ic_raw_l0: float
    ic_masked_l3: float
    masking_gap: float
    bootstrap: BootstrapResult


def _did_stat(
    obs: list[SignalObservation],
    *,
    visible_cond: str = "L0",
    masked_cond: str = "L3",
    min_bucket_size: int = 3,
) -> float:
    vis_pre, _ = monthly_mean_ic(
        [o for o in obs if o.window == "PRE" and o.condition == visible_cond],
        min_bucket_size=min_bucket_size,
    )
    msk_pre, _ = monthly_mean_ic(
        [o for o in obs if o.window == "PRE" and o.condition == masked_cond],
        min_bucket_size=min_bucket_size,
    )
    vis_post, _ = monthly_mean_ic(
        [o for o in obs if o.window == "POST" and o.condition == visible_cond],
        min_bucket_size=min_bucket_size,
    )
    msk_post, _ = monthly_mean_ic(
        [o for o in obs if o.window == "POST" and o.condition == masked_cond],
        min_bucket_size=min_bucket_size,
    )
    return (vis_pre - msk_pre) - (vis_post - msk_post)


def _validate_model_cutoff_alignment(
    model: str,
    observations: list[SignalObservation],
    models_cfg: ModelsConfig,
) -> None:
    """Ensure every PRE/POST observation aligns strictly to the model's own documented cutoff."""
    spec = models_cfg.allowlist[model]
    if not spec.published_cutoff:
        raise ValueError(f"Model {model!r} has no published_cutoff configured for temporal DiD.")
    cutoff = date.fromisoformat(spec.published_cutoff)
    for obs in observations:
        if obs.acceptance_date is None:
            continue
        if obs.window == "PRE" and obs.acceptance_date >= cutoff:
            raise ValueError(
                f"Cutoff violation for {model} (cutoff={cutoff}): PRE filing accepted "
                f"on {obs.acceptance_date} is not strictly before cutoff."
            )
        if obs.window == "POST" and obs.acceptance_date <= cutoff:
            raise ValueError(
                f"Cutoff violation for {model} (cutoff={cutoff}): POST filing accepted "
                f"on {obs.acceptance_date} is not strictly after cutoff."
            )


def compute_temporal_did(
    model: str,
    observations: list[SignalObservation],
    models_cfg: ModelsConfig,
    *,
    visible_cond: str = "L0",
    masked_cond: str = "L3",
    min_bucket_size: int = 3,
    n_resamples: int = 2000,
    seed: int = 42,
) -> TemporalDiDResult:
    """Compute temporal DiD ΔIC strictly aligned to each model's own documented cutoff."""
    assert_did_eligible(model, models_cfg)
    _validate_model_cutoff_alignment(model, observations, models_cfg)

    vis_pre, _ = monthly_mean_ic(
        [o for o in observations if o.window == "PRE" and o.condition == visible_cond],
        min_bucket_size=min_bucket_size,
    )
    msk_pre, _ = monthly_mean_ic(
        [o for o in observations if o.window == "PRE" and o.condition == masked_cond],
        min_bucket_size=min_bucket_size,
    )
    vis_post, _ = monthly_mean_ic(
        [o for o in observations if o.window == "POST" and o.condition == visible_cond],
        min_bucket_size=min_bucket_size,
    )
    msk_post, _ = monthly_mean_ic(
        [o for o in observations if o.window == "POST" and o.condition == masked_cond],
        min_bucket_size=min_bucket_size,
    )
    delta = (vis_pre - msk_pre) - (vis_post - msk_post)
    boot = firm_clustered_bootstrap(
        observations,
        lambda subset: _did_stat(
            subset,
            visible_cond=visible_cond,
            masked_cond=masked_cond,
            min_bucket_size=min_bucket_size,
        ),
        n_resamples=n_resamples,
        seed=seed,
    )
    return TemporalDiDResult(
        model=model,
        metric_type="temporal_did",
        ic_visible_pre=vis_pre,
        ic_masked_pre=msk_pre,
        ic_visible_post=vis_post,
        ic_masked_post=msk_post,
        delta_ic=delta,
        bootstrap=boot,
    )


def compute_masking_gap(
    model: str,
    observations: list[SignalObservation],
    models_cfg: ModelsConfig,
    *,
    raw_cond: str = "L0",
    masked_cond: str = "L3",
    min_bucket_size: int = 3,
    n_resamples: int = 2000,
    seed: int = 42,
) -> MaskingGapResult:
    """Compute identity/memorization advantage gap (IC_raw - IC_masked) for Gemini 4.

    Explicitly labeled 'identity_memorization_gap' and kept distinct from temporal DiD.
    """
    validate_model_allowed(model, models_cfg)

    def _gap_stat(subset: list[SignalObservation]) -> float:
        ic_raw, _ = monthly_mean_ic(
            [o for o in subset if o.condition == raw_cond],
            min_bucket_size=min_bucket_size,
        )
        ic_msk, _ = monthly_mean_ic(
            [o for o in subset if o.condition == masked_cond],
            min_bucket_size=min_bucket_size,
        )
        return ic_raw - ic_msk

    ic_raw, _ = monthly_mean_ic(
        [o for o in observations if o.condition == raw_cond],
        min_bucket_size=min_bucket_size,
    )
    ic_msk, _ = monthly_mean_ic(
        [o for o in observations if o.condition == masked_cond],
        min_bucket_size=min_bucket_size,
    )
    boot = firm_clustered_bootstrap(
        observations,
        _gap_stat,
        n_resamples=n_resamples,
        seed=seed,
    )
    n_paired = min(
        sum(1 for o in observations if o.condition == raw_cond),
        sum(1 for o in observations if o.condition == masked_cond),
    )
    return MaskingGapResult(
        model=model,
        metric_type="identity_memorization_gap",
        label=(
            "Exploratory Identity/Memorization Advantage Diagnostic "
            "(L0 raw vs. L3 masked, firm-clustered bootstrap CIs; distinct from temporal DiD)"
        ),
        n_paired_filings=n_paired,
        ic_raw_l0=ic_raw,
        ic_masked_l3=ic_msk,
        masking_gap=ic_raw - ic_msk,
        bootstrap=boot,
    )
