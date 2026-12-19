"""Hard budget, calendar deadline, and routing guardrails (Rules R1-R9)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from pit_alpha.config import BudgetConfig, ModelsConfig, PricingConfig, parse_utc
from pit_alpha.infra.lock import assert_not_locked
from pit_alpha.llm.ledger import CallPurpose, SQLiteLedger
from pit_alpha.llm.models import ModelPolicyError, validate_model_allowed
from pit_alpha.llm.pricing import (
    CallMode,
    compute_cost_usd,
    resolve_model_spec,
)


class BudgetGuardError(RuntimeError):
    """Raised whenever a Gemini call or batch violates COST_GUARDRAILS.md rules."""

    def __init__(self, rule: str, message: str) -> None:
        self.rule = rule
        super().__init__(f"[{rule}] {message}")


@dataclass(frozen=True)
class BatchCostProjection:
    model: str
    n_requests: int
    mean_input_tokens: int
    effective_output_tokens_per_req: int
    projected_usd: float
    current_spent_usd: float
    current_in_flight_usd: float
    remaining_after_usd: float


class BudgetGuard:
    """Enforces R1-R9 routing, repricing deadlines, multi-tier pilot caps, and $30/$3 limits."""

    def __init__(
        self,
        pricing_cfg: PricingConfig,
        models_cfg: ModelsConfig,
        budget_cfg: BudgetConfig,
        ledger: SQLiteLedger,
        *,
        local_lock_root: Path | None = None,
    ) -> None:
        self.pricing_cfg = pricing_cfg
        self.models_cfg = models_cfg
        self.budget_cfg = budget_cfg
        self.ledger = ledger
        self.local_lock_root = local_lock_root

    def validate_request(
        self,
        *,
        model: str,
        mode: CallMode,
        purpose: CallPurpose,
        estimated_cost_usd: float,
        n_requests: int = 1,
        at_utc: datetime | None = None,
    ) -> None:
        """Validate a single or batch Gemini request against Rules R1-R9 and lock sentinels."""
        assert_not_locked(
            self.budget_cfg.gcp.lock_sentinels,
            local_root=self.local_lock_root,
        )
        ts = parse_utc(at_utc) if at_utc is not None else datetime.now(UTC)

        try:
            policy_spec = validate_model_allowed(model, self.models_cfg)
        except ModelPolicyError as exc:
            raise BudgetGuardError("POLICY", str(exc)) from exc

        pricing_spec = resolve_model_spec(self.pricing_cfg, model)
        summary = self.ledger.summary()
        g_cfg = self.budget_cfg.gemini

        # R2: No live Gemini 4 calls at or after 2027-01-12T00:00:00Z
        if mode == "live" and pricing_spec.live_cutoff_utc is not None:
            if ts >= parse_utc(pricing_spec.live_cutoff_utc):
                raise BudgetGuardError(
                    "R2",
                    f"Live calls to {model} are blocked from {pricing_spec.live_cutoff_utc} "
                    "(Batch only).",
                )

        # R1: Batch default; live restricted to flash-lite pilot_ladder / smoke / dev within $3.00
        if mode == "live":
            if purpose in ("bulk", "gold", "masking_gap", "reid_batch"):
                raise BudgetGuardError(
                    "R1",
                    f"Purpose {purpose!r} must use Batch API (mode='batch'), not live mode.",
                )
            if policy_spec.family != "flash-lite":
                raise BudgetGuardError(
                    "R1",
                    f"Live {purpose} calls are restricted to flash-lite models, got {model}.",
                )
            if purpose == "pilot_ladder":
                if model != "gemini-3.1-flash-lite":
                    raise BudgetGuardError(
                        "R1",
                        "Multi-tier masking ladder pilot runs on gemini-3.1-flash-lite only, "
                        f"got {model}.",
                    )
                existing = self.ledger.count_calls(model=model, mode="live", purpose="pilot_ladder")
                if existing + n_requests > g_cfg.ladder_pilot_max_calls_31_flash_lite:
                    raise BudgetGuardError(
                        "R1",
                        f"Masking ladder pilot cap exceeded: {existing} + {n_requests} > "
                        f"{g_cfg.ladder_pilot_max_calls_31_flash_lite}.",
                    )
            elif purpose in ("smoke", "dev"):
                existing = self.ledger.count_calls(model=model, mode="live", purpose=purpose)
                if existing + n_requests > g_cfg.smoke_max_calls_per_model:
                    raise BudgetGuardError(
                        "R1",
                        f"Live {purpose} cap exceeded for {model}: {existing} + {n_requests} > "
                        f"{g_cfg.smoke_max_calls_per_model}.",
                    )
            if summary.live_spent_usd + estimated_cost_usd > g_cfg.dev_live_cap_usd:
                raise BudgetGuardError(
                    "R7",
                    f"Live spend cap (${g_cfg.dev_live_cap_usd:.2f}) exceeded: "
                    f"${summary.live_spent_usd:.4f} + ${estimated_cost_usd:.4f}.",
                )

        # Masking-gap subset cap enforcement for Gemini 4
        if purpose == "masking_gap" and policy_spec.family == "gemini-4":
            max_reqs = g_cfg.gemini4_masking_gap_max_filings * 2
            if n_requests > max_reqs:
                raise BudgetGuardError(
                    "R7",
                    f"Gemini 4 Masking-Gap capped at {g_cfg.gemini4_masking_gap_max_filings} "
                    f"paired filings ({max_reqs} requests), got {n_requests}.",
                )

        # R7: $30.00 hard cap + optional gemini-4-carbon $3.00 headroom gate
        committed = summary.spent_usd + summary.in_flight_usd
        headroom_before = g_cfg.total_cap_usd - committed
        if (
            pricing_spec.min_headroom_usd is not None
            and headroom_before < pricing_spec.min_headroom_usd
        ):
            raise BudgetGuardError(
                "R7",
                f"{model} requires >= ${pricing_spec.min_headroom_usd:.2f} headroom; "
                f"current headroom is ${headroom_before:.2f}.",
            )
        if committed + estimated_cost_usd > g_cfg.total_cap_usd:
            raise BudgetGuardError(
                "R7",
                f"Projected spend ${committed + estimated_cost_usd:.4f} exceeds PIT-Alpha "
                f"hard cap ${g_cfg.total_cap_usd:.2f}.",
            )

    def estimate_and_check_batch(
        self,
        *,
        model: str,
        purpose: CallPurpose,
        n_requests: int,
        mean_input_tokens: int,
        pilot_p95_output_tokens: int,
        at_utc: datetime | None = None,
    ) -> BatchCostProjection:
        """Compute conservative R7 batch projection (0% cache, 1.2x p95 output) and validate."""
        safety = self.budget_cfg.gemini.pilot_output_safety_factor
        eff_out = int(round(pilot_p95_output_tokens * safety))
        per_req = compute_cost_usd(
            self.pricing_cfg,
            model=model,
            mode="batch",
            prompt_tokens=mean_input_tokens,
            candidates_tokens=eff_out,
            thoughts_tokens=0,
            cached_tokens=0,
            at_utc=at_utc,
            assume_zero_cache=True,
        )
        projected = per_req * n_requests
        self.validate_request(
            model=model,
            mode="batch",
            purpose=purpose,
            estimated_cost_usd=projected,
            n_requests=n_requests,
            at_utc=at_utc,
        )
        summary = self.ledger.summary()
        remaining = self.budget_cfg.gemini.total_cap_usd - (
            summary.spent_usd + summary.in_flight_usd + projected
        )
        return BatchCostProjection(
            model=model,
            n_requests=n_requests,
            mean_input_tokens=mean_input_tokens,
            effective_output_tokens_per_req=eff_out,
            projected_usd=projected,
            current_spent_usd=summary.spent_usd,
            current_in_flight_usd=summary.in_flight_usd,
            remaining_after_usd=remaining,
        )
