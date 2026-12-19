"""Unit tests for model allowlist, denylist, R3/R4 pinning, shutdown metadata, and DiD policy."""

from __future__ import annotations

import pytest

from pit_alpha.config import load_models_config
from pit_alpha.llm.models import (
    ModelPolicyError,
    assert_did_eligible,
    resolve_fallback_model,
    validate_generation_params,
    validate_model_allowed,
)
from pit_alpha.llm.prompts import build_generation_config


def test_hard_denylist_and_shutdown_metadata() -> None:
    cfg = load_models_config()
    for bad in ("gemini-2.5-flash-lite", "gemini-2.5-pro", "gemini-4-argon"):
        with pytest.raises(ModelPolicyError, match="hard denylist"):
            validate_model_allowed(bad, cfg)

    spec_31 = validate_model_allowed("gemini-3.1-flash-lite", cfg)
    assert spec_31.shutdown_date == "2027-05-07"
    assert spec_31.shutdown_replacement == "gemini-3.5-flash-lite"

    spec_h = validate_model_allowed("gemini-4-hydrogen", cfg)
    assert spec_h.published_cutoff == "2026-03-31"
    assert spec_h.ga_date == "2026-11-12"

    spec_n = validate_model_allowed("gemini-4-neon", cfg)
    assert spec_n.published_cutoff == "2026-03-31"
    assert spec_n.ga_date == "2026-11-18"


def test_parameter_hygiene_and_explicit_pinning() -> None:
    cfg = load_models_config()
    for forbidden in ("thinking_budget", "temperature", "top_p", "top_k", "candidate_count"):
        with pytest.raises(ModelPolicyError, match="R4"):
            validate_generation_params("gemini-3.1-flash-lite", {forbidden: 0.2}, cfg)

    with pytest.raises(ModelPolicyError, match="R5"):
        validate_generation_params("gemini-4-hydrogen", {"cachedContents": "foo"}, cfg)

    # Explicit thinking_level + max_output_tokens pinning (overrides hydrogen default 'high')
    h_ext = build_generation_config("gemini-4-hydrogen", cfg, task="extraction")
    assert h_ext == {"thinking_config": {"thinking_level": "low"}, "max_output_tokens": 2048}
    h_reid = build_generation_config("gemini-4-hydrogen", cfg, task="reid")
    assert h_reid == {"thinking_config": {"thinking_level": "low"}, "max_output_tokens": 768}

    # Exceeding max_output_tokens cap is rejected
    with pytest.raises(ModelPolicyError, match="R3"):
        validate_generation_params(
            "gemini-4-hydrogen",
            {"max_output_tokens": 4096},
            cfg,
            task="extraction",
        )

    # minimal is allowed ONLY on gemini-3.5-flash-lite
    ok = validate_generation_params(
        "gemini-3.5-flash-lite",
        {"thinking_config": {"thinking_level": "minimal"}},
        cfg,
    )
    assert ok["thinking_config"]["thinking_level"] == "minimal"
    assert ok["max_output_tokens"] == 1024

    for non_minimal in ("gemini-3.1-flash-lite", "gemini-4-hydrogen", "gemini-4-neon"):
        with pytest.raises(ModelPolicyError, match="thinking_level"):
            validate_generation_params(
                non_minimal,
                {"thinking_config": {"thinking_level": "minimal"}},
                cfg,
            )


def test_fallback_chain_and_did_eligibility() -> None:
    cfg = load_models_config()
    assert resolve_fallback_model("gemini-3.1-flash-lite", 404, cfg) == "gemini-3.5-flash-lite"
    assert resolve_fallback_model("gemini-3.1-flash-lite", 500, cfg) is None
    assert resolve_fallback_model("gemini-3.5-flash-lite", 404, cfg) is None

    assert_did_eligible("gemini-3.1-flash-lite", cfg)
    assert_did_eligible("gemini-3.5-flash-lite", cfg)
    for non_did in ("gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon"):
        with pytest.raises(ModelPolicyError, match="excluded from temporal DiD"):
            assert_did_eligible(non_did, cfg)
