"""Model allowlist, hard denylist, R3/R4 parameter pinning, and fallback rules."""

from __future__ import annotations

import fnmatch
from typing import Any, Literal

from pit_alpha.config import ModelPolicySpec, ModelsConfig

PromptTask = Literal["extraction", "reid"]


class ModelPolicyError(ValueError):
    """Raised when a model name, parameter, thinking level, or fallback violates policy."""


def is_denylisted(model: str, cfg: ModelsConfig) -> bool:
    """Return True if model matches a retired/404 hard denylist pattern."""
    return any(fnmatch.fnmatchcase(model, pat) for pat in cfg.denylist_patterns)


def validate_model_allowed(model: str, cfg: ModelsConfig) -> ModelPolicySpec:
    """Ensure model is on the active allowlist and never on the hard denylist."""
    if is_denylisted(model, cfg):
        raise ModelPolicyError(
            f"Model {model!r} is on the hard denylist (retired/404 on this account)."
        )
    if model not in cfg.allowlist:
        raise ModelPolicyError(f"Model {model!r} is not on the PIT-Alpha allowlist.")
    return cfg.allowlist[model]


def pinned_max_output_tokens(spec: ModelPolicySpec, task: PromptTask = "extraction") -> int:
    if task == "extraction":
        return spec.extraction_max_output_tokens
    if task == "reid":
        return spec.reid_max_output_tokens
    raise ValueError(f"Unsupported task: {task!r}")


def validate_generation_params(
    model: str,
    params: dict[str, Any],
    cfg: ModelsConfig,
    *,
    task: PromptTask = "extraction",
) -> dict[str, Any]:
    """Enforce Rules R3/R4/R5: pin thinking_level & max_output_tokens, reject forbidden params."""
    spec = validate_model_allowed(model, cfg)
    forbidden_found = [k for k in cfg.forbidden_parameters if k in params and params[k] is not None]
    if forbidden_found:
        raise ModelPolicyError(
            f"Rule R4 violation for {model}: forbidden parameter(s) {forbidden_found}. "
            "Never pass thinking_budget, temperature, top_p, top_k, or candidate_count."
        )

    if "cached_content" in params or "cachedContents" in params:
        raise ModelPolicyError(
            f"Rule R5 violation for {model}: explicit cachedContents is disallowed; "
            "use implicit prefix caching only."
        )

    cap = pinned_max_output_tokens(spec, task)
    out = dict(params)

    # Rule R3: always pin thinking_level explicitly (prevents gemini-4-hydrogen defaulting to high)
    thinking_cfg = out.get("thinking_config")
    if thinking_cfg is None:
        out["thinking_config"] = {"thinking_level": spec.thinking_level}
    else:
        if not isinstance(thinking_cfg, dict) or "thinking_level" not in thinking_cfg:
            raise ModelPolicyError(
                f"Rule R4 violation for {model}: thinking_config must specify 'thinking_level'."
            )
        if "thinking_budget" in thinking_cfg:
            raise ModelPolicyError(
                f"Rule R4 violation for {model}: thinking_budget is forbidden "
                "inside thinking_config."
            )
        level = str(thinking_cfg["thinking_level"])
        if level not in spec.allowed_thinking_levels:
            raise ModelPolicyError(
                f"Rule R4 violation for {model}: thinking_level={level!r} not in "
                f"allowed {spec.allowed_thinking_levels}."
            )

    # Rule R3: always pin max_output_tokens <= configured task cap
    max_out = out.get("max_output_tokens")
    if max_out is None:
        out["max_output_tokens"] = cap
    else:
        if not isinstance(max_out, int) or max_out <= 0 or max_out > cap:
            raise ModelPolicyError(
                f"Rule R3 violation for {model} ({task}): max_output_tokens={max_out!r} "
                f"must be an int in [1, {cap}]."
            )

    return out


def resolve_fallback_model(model: str, status_code: int, cfg: ModelsConfig) -> str | None:
    """Return the approved fallback model on HTTP 403/404, or None if no fallback is allowed."""
    if status_code not in (403, 404):
        return None
    target = cfg.fallbacks.get(model)
    if target is None:
        return None
    target_spec = validate_model_allowed(target, cfg)
    if target_spec.family == "gemini-4":
        raise ModelPolicyError("Automatic fallback to Gemini 4 models is strictly prohibited.")
    return target


def assert_did_eligible(model: str, cfg: ModelsConfig) -> None:
    """Reject models excluded from full temporal DiD (e.g. Gemini 4: budget cap + short window)."""
    spec = validate_model_allowed(model, cfg)
    if not spec.did_eligible:
        raise ModelPolicyError(
            f"Model {model!r} is excluded from temporal DiD "
            "(budget cap + short post-cutoff window); "
            "use the exploratory Masking-Gap diagnostic (identity_memorization_gap) for Gemini 4."
        )
