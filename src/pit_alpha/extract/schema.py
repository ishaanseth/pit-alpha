"""Pydantic schema matching config/extraction_schema.json."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

GuidanceDirection = Literal["raise", "maintain", "lower", "none"]


class FilingExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    revenue: float | None = None
    operating_income: float | None = None
    cash_and_equivalents: float | None = None
    total_debt: float | None = None
    guidance_direction: GuidanceDirection
    liquidity_concern: bool
    going_concern: bool
    forward_tone: float = Field(ge=-1.0, le=1.0)
