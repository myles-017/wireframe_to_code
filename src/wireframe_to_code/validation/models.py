"""Pydantic models for the P9 validation stage (F-080 – F-088)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from wireframe_to_code.pipeline.contracts import ValidationReport

# Alias matching ROADMAP F-087 and method.md §3.8 terminology.
DefectReport = ValidationReport


class CompileResult(BaseModel):
    """Result of strict TypeScript compilation in the isolated Vite sandbox (F-080)."""

    ok: bool
    diagnostics: list[str] = Field(default_factory=list)


class AxeViolation(BaseModel):
    """Single WCAG 2.1 A/AA violation reported by axe-core (F-082)."""

    id: str
    impact: str = "moderate"
    description: str = ""
    help: str = ""
    help_url: str = ""
    tags: list[str] = Field(default_factory=list)
    nodes: list[dict[str, Any]] = Field(default_factory=list)
    node_count: int = Field(default=1, ge=1)
    viewport: str = "desktop"


class RenderedBox(BaseModel):
    """Rendered element geometry in pixels and root-normalized [0, 1] coordinates."""

    ir_id: str | None = None
    tag: str
    x: float
    y: float
    w: float
    h: float
    norm_x: float
    norm_y: float
    norm_w: float
    norm_h: float
    role: str | None = None
    has_text: bool = False


class ViewportRender(BaseModel):
    """Headless browser snapshot, DOM geometry, and axe-core results for one viewport."""

    viewport_name: Literal["desktop", "mobile"]
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    root_width: float = Field(ge=0.0)
    root_height: float = Field(ge=0.0)
    dom_node_count: int = Field(ge=0)
    screenshot_png: bytes | None = Field(default=None, exclude=True)
    element_boxes: dict[str, RenderedBox] = Field(default_factory=dict)
    all_boxes: list[RenderedBox] = Field(default_factory=list)
    rendered_dom_xml: str = ""
    axe_violations: list[AxeViolation] = Field(default_factory=list)


class RenderBundle(BaseModel):
    """Desktop and mobile render artifacts collected by Playwright (F-081, F-082)."""

    desktop: ViewportRender
    mobile: ViewportRender
    runtime_errors: list[str] = Field(default_factory=list)
