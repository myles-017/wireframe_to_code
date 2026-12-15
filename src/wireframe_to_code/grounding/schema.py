"""Draft-element Pydantic models and provider-compatible response schema (F-021, F-023, F-024)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from wireframe_to_code.ir.models import BBox
from wireframe_to_code.ir.vocabulary import ELEMENT_TYPES, ElementType


class DraftElement(BaseModel):
    """One grounded UI element returned by the Vision-LLM before OCR fusion."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    type: ElementType
    bbox: BBox
    parent_id: str | None = None
    label: str | None = None
    functional_tag: str | None = None


class DraftGroundingOutput(BaseModel):
    """Top-level JSON structure returned by the Vision-LLM grounding call."""

    model_config = ConfigDict(extra="forbid")

    elements: list[DraftElement] = Field(default_factory=list)


def grounding_response_schema() -> dict[str, Any]:
    """Return a flat, $ref-free JSON schema single-sourced from ElementType (F-020, F-021)."""
    return {
        "type": "object",
        "properties": {
            "elements": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "type": {
                            "type": "string",
                            "enum": list(ELEMENT_TYPES),
                        },
                        "bbox": {
                            "type": "object",
                            "properties": {
                                "x": {"type": "number"},
                                "y": {"type": "number"},
                                "w": {"type": "number"},
                                "h": {"type": "number"},
                            },
                            "required": ["x", "y", "w", "h"],
                        },
                        "parent_id": {"type": "string", "nullable": True},
                        "label": {"type": "string", "nullable": True},
                        "functional_tag": {"type": "string", "nullable": True},
                    },
                    "required": [
                        "id",
                        "type",
                        "bbox",
                        "parent_id",
                        "label",
                        "functional_tag",
                    ],
                },
            }
        },
        "required": ["elements"],
    }
