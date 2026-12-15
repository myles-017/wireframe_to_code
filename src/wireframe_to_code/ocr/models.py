"""Typed OCR detection models (P7, F-030)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from wireframe_to_code.ir.models import BBox


class OCRBox(BaseModel):
    """Single OCR-recognized text region with normalized bbox and confidence."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    bbox: BBox
    confidence: float = Field(ge=0.0, le=1.0)
