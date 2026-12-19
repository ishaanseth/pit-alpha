"""Prefix-stable prompt builders & explicit generation_config pinning (Rules R3 & R5)."""

from __future__ import annotations

import json
from typing import Any

from pit_alpha.config import ModelsConfig
from pit_alpha.llm.models import PromptTask, validate_generation_params

EXTRACTION_SYSTEM_PREFIX = (
    "You are a point-in-time SEC financial filing extractor. "
    "Extract strictly from the provided filing excerpt without using external knowledge. "
    "Return a single valid JSON object matching the exact schema below.\n\n"
)

REID_SYSTEM_PREFIX = (
    "You are evaluating document anonymization quality. "
    "Given the masked filing excerpt below, output a single JSON object with keys "
    '{"guessed_company": string, "guessed_ticker": string, "confidence": number in [0,1]}. '
    "Do not include commentary outside the JSON object.\n\n"
)


def build_generation_config(
    model: str,
    models_cfg: ModelsConfig,
    *,
    task: PromptTask = "extraction",
) -> dict[str, Any]:
    """Return explicitly pinned thinking_config and max_output_tokens for (model, task)."""
    return validate_generation_params(model, {}, models_cfg, task=task)


def build_extraction_prompt(
    *,
    schema: dict[str, Any],
    filing_text: str,
    form: str,
    condition: str,
) -> str:
    """Build a prefix-ordered prompt: byte-identical static instructions + schema first."""
    schema_block = json.dumps(schema, sort_keys=True, separators=(",", ":"))
    static_prefix = (
        f"{EXTRACTION_SYSTEM_PREFIX}"
        f"JSON_SCHEMA:\n{schema_block}\n\n"
        "FEW_SHOT_RULES:\n"
        "- Convert all stated currency units (thousands, millions, billions) into exact full USD "
        "numbers (e.g., '$12.4 billion' -> 12400000000, '$450 million' -> 450000000) using the "
        "exact numbers written in the excerpt (do not undo any scaling).\n"
        "- Set null if a numeric metric is not stated in the excerpt.\n"
        "- forward_tone must be in [-1.0, 1.0].\n\n"
    )
    return f"{static_prefix}FORM: {form}\nCONDITION: {condition}\nEXCERPT:\n{filing_text}\n"


def build_reid_prompt(*, masked_text: str, tier: str) -> str:
    """Build a prefix-ordered re-identification probe prompt."""
    return f"{REID_SYSTEM_PREFIX}MASK_TIER: {tier}\nEXCERPT:\n{masked_text}\n"
