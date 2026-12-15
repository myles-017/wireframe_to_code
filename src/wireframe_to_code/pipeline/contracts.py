"""Typed DTOs and stage protocols for the wireframe-to-code pipeline (F-001)."""

from __future__ import annotations

from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from wireframe_to_code.config import AppConfig
from wireframe_to_code.providers.chain import ChainCallResult, CallBudgetTracker


class PreprocessedImage(BaseModel):
    """Normalized sketch image plus original aspect-ratio metadata (P5)."""

    image_bytes: bytes
    mime_type: str = "image/jpeg"
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    original_aspect_ratio: float = Field(gt=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DraftElements(BaseModel):
    """Raw element detections returned by the Vision-LLM grounding stage (P6)."""

    elements: list[dict[str, Any]] = Field(default_factory=list)
    raw_text: str = ""
    aspect_ratio: float | None = None
    model_id: str | None = None
    provider: str | None = None
    call_result: ChainCallResult | None = None


class OCRResult(BaseModel):
    """Recognized text items with boxes and confidences from the OCR channel (P7)."""

    items: list[dict[str, Any]] = Field(default_factory=list)
    engine: str = "stub"


class CandidateIR(BaseModel):
    """Fused and post-processed candidate IR prior to schema validation (P7)."""

    data: dict[str, Any]


class IRValidationResult(BaseModel):
    """Result of Pydantic and geometric validation of a candidate IR (P1)."""

    valid: bool
    ir: dict[str, Any] | None = None
    error_report: dict[str, Any] | None = None


class LayoutDOM(BaseModel):
    """Intermediate DOM tree carrying layout tags and classes without text (P2)."""

    xml_tree: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class AccessibleDOM(BaseModel):
    """Semantic, accessible DOM tree ready for TSX emission (P3)."""

    xml_tree: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class EmittedComponent(BaseModel):
    """Generated React/TypeScript/Tailwind component output (P4)."""

    tsx_code: str
    component_name: str = "GeneratedWireframe"
    accessible_dom_xml: str | None = None


class ValidationReport(BaseModel):
    """Five-part validation defect report plus overall pass/fail verdict (P9)."""

    passed: bool
    compile_ok: bool = True
    compile_diagnostics: list[str] = Field(default_factory=list)
    axe_violations: list[dict[str, Any]] = Field(default_factory=list)
    axe_score: float | None = None
    dom_node_count: int | None = None
    iou_table: dict[str, float] = Field(default_factory=dict)
    mean_iou: float | None = None
    dom_similarity: float | None = None
    clip_score: float | None = None
    ssim_score: float | None = None
    check_results: dict[str, bool] = Field(default_factory=dict)
    residual_issues: list[str] = Field(default_factory=list)
    uncertain_labels: list[str] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)


class StageTrace(BaseModel):
    """Per-stage execution timing and metadata record."""

    stage: str
    duration_ms: float = Field(ge=0.0)
    status: Literal["ok", "failed", "repaired"] = "ok"
    details: dict[str, Any] = Field(default_factory=dict)


class RepairOutcome(BaseModel):
    """Result returned by the diagnosis and bounded IR-repair stage (P10)."""

    repaired: bool
    ir: dict[str, Any]
    call_result: ChainCallResult | None = None
    notes: list[str] = Field(default_factory=list)
    component: EmittedComponent | None = None
    validation_report: ValidationReport | None = None
    config_overrides: dict[str, Any] = Field(default_factory=dict)
    diagnosis: dict[str, Any] | None = None
    deterministic_applied: bool = False
    llm_patch_applied: bool = False
    gate_decisions: list[dict[str, Any]] = Field(default_factory=list)
    stage_traces: list[StageTrace] = Field(default_factory=list)


class PipelineResult(BaseModel):
    """Complete output returned by Pipeline.run(...) (F-001, F-004)."""

    tsx_code: str
    ir: dict[str, Any] | None = None
    validation_report: ValidationReport
    stage_traces: list[StageTrace] = Field(default_factory=list)
    call_records: list[ChainCallResult] = Field(default_factory=list)
    semantic_calls_used: int = Field(ge=0)
    config_used: AppConfig


@runtime_checkable
class PreprocessorStage(Protocol):
    def run(self, image_bytes: bytes, config: AppConfig) -> PreprocessedImage: ...


@runtime_checkable
class GrounderStage(Protocol):
    def run(
        self,
        image: PreprocessedImage,
        config: AppConfig,
        *,
        error_report: dict[str, Any] | None = None,
        call_budget: CallBudgetTracker | None = None,
    ) -> DraftElements: ...


@runtime_checkable
class OCRStage(Protocol):
    def run(self, image: PreprocessedImage, config: AppConfig) -> OCRResult: ...


@runtime_checkable
class IRBuilderStage(Protocol):
    def run(
        self,
        draft: DraftElements,
        ocr: OCRResult,
        config: AppConfig,
    ) -> CandidateIR: ...


@runtime_checkable
class IRValidatorStage(Protocol):
    def run(
        self,
        candidate: CandidateIR,
        config: AppConfig,
    ) -> IRValidationResult: ...


@runtime_checkable
class LayoutPlannerStage(Protocol):
    def run(self, ir: dict[str, Any], config: AppConfig) -> LayoutDOM: ...


@runtime_checkable
class A11yStage(Protocol):
    def run(self, dom: LayoutDOM, config: AppConfig) -> AccessibleDOM: ...


@runtime_checkable
class EmitterStage(Protocol):
    def run(
        self,
        dom: AccessibleDOM,
        ir: dict[str, Any],
        config: AppConfig,
    ) -> EmittedComponent: ...


@runtime_checkable
class ValidatorStage(Protocol):
    def run(
        self,
        component: EmittedComponent,
        ir: dict[str, Any],
        image: PreprocessedImage,
        config: AppConfig,
    ) -> ValidationReport: ...


@runtime_checkable
class RepairStage(Protocol):
    def run(
        self,
        ir: dict[str, Any],
        report: ValidationReport,
        image: PreprocessedImage,
        config: AppConfig,
        *,
        call_budget: CallBudgetTracker | None = None,
    ) -> RepairOutcome: ...
