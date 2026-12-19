"""Strict JSON extraction parser for LLM responses."""

from __future__ import annotations

import json
import re

from pit_alpha.extract.schema import FilingExtraction

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def parse_extraction_json(raw_text: str) -> FilingExtraction:
    """Parse and validate a FilingExtraction JSON object from raw model output."""
    text = raw_text.strip()
    fence_match = _FENCE_RE.search(text)
    if fence_match is not None:
        text = fence_match.group(1)
    payload = json.loads(text)
    return FilingExtraction.model_validate(payload)
