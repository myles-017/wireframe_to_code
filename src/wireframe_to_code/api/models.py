"""Shared Pydantic API request, response, and error models (F-005)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from wireframe_to_code.config import AppConfig
from wireframe_to_code.ir.models import IR
from wireframe_to_code.pipeline.contracts import (
    IRValidationResult,
    ModelCallAttribution,
    PipelineResult,
    StageTrace,
    TokenUsage,
    ValidationReport,
    WCAGCoverage,
)


class HealthResponse(BaseModel):
    """Service health and warm-runtime status payload."""

    status: Literal["ok"] = "ok"
    warm_runtime: bool = False
    vite_starts: int = Field(default=0, ge=0)
    browser_launches: int = Field(default=0, ge=0)
    render_count: int = Field(default=0, ge=0)


class GenerateSketchRequest(BaseModel):
    """JSON request contract accepting a base64-encoded sketch and optional config overrides."""

    image_base64: str = Field(min_length=1)
    config_override: dict[str, Any] | AppConfig | None = None
    pinned_model: str | None = None


class ErrorDetail(BaseModel):
    """Structured error response returned by FastAPI exception handlers."""

    error: str
    detail: str
    model_id: str | None = None
    provider: str | None = None
    failure_kind: str | None = None
    retryable: bool = False
    error_report: dict[str, Any] | None = None


__all__ = [
    "AppConfig",
    "ErrorDetail",
    "GenerateSketchRequest",
    "HealthResponse",
    "IR",
    "IRValidationResult",
    "ModelCallAttribution",
    "PipelineResult",
    "StageTrace",
    "TokenUsage",
    "ValidationReport",
    "WCAGCoverage",
]
