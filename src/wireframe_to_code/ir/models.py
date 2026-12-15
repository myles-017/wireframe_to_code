"""Pydantic IR models: flat element list linked by ``parent_id`` (F-042)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from wireframe_to_code.ir.vocabulary import ElementType

_EPS = 1e-9


class BBox(BaseModel):
    """Normalized bounding box: ``x, y, w, h`` in [0, 1], fully inside the page."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    w: float = Field(gt=0.0, le=1.0)
    h: float = Field(gt=0.0, le=1.0)

    @model_validator(mode="before")
    @classmethod
    def _accept_sequence(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            if len(value) != 4:
                raise ValueError("bbox sequence must have exactly 4 numbers [x, y, w, h]")
            return dict(zip(("x", "y", "w", "h"), value))
        return value

    @model_validator(mode="after")
    def _inside_page(self) -> "BBox":
        if self.x + self.w > 1.0 + _EPS:
            raise ValueError(f"x + w = {self.x + self.w:.6g} exceeds 1")
        if self.y + self.h > 1.0 + _EPS:
            raise ValueError(f"y + h = {self.y + self.h:.6g} exceeds 1")
        return self

    @property
    def x2(self) -> float:
        return self.x + self.w

    @property
    def y2(self) -> float:
        return self.y + self.h

    @property
    def area(self) -> float:
        return self.w * self.h

    def intersection_area(self, other: "BBox") -> float:
        iw = min(self.x2, other.x2) - max(self.x, other.x)
        ih = min(self.y2, other.y2) - max(self.y, other.y)
        return iw * ih if iw > 0 and ih > 0 else 0.0


class Element(BaseModel):
    """One UI element. ``parent_id`` is ``None`` only for the root."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    type: ElementType
    bbox: BBox
    parent_id: str | None = None
    label: str | None = None
    functional_tag: str | None = None
    uncertain: bool = False
    ocr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class IR(BaseModel):
    """Validated intermediate representation of one sketch."""

    model_config = ConfigDict(extra="forbid")

    aspect_ratio: float = Field(gt=0.0, description="Original width / height of the sketch.")
    elements: list[Element] = Field(default_factory=list)
