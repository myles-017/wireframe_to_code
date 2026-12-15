"""Typed DTOs and stage protocols for the wireframe-to-code pipeline (F-001)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from wireframe_to_code.config import AppConfig
from wireframe_to_code.providers.chain import CallBudgetTracker, CallPurpose, ChainCallResult

DEFAULT_AXE_TAGS: tuple[str, ...] = ("wcag2a", "wcag2aa", "wcag21a", "wcag21aa")

WCAG_AUTOMATED_CRITERIA: tuple[str, ...] = (
    "1.1.1 Non-text Content (Level A): automated img alt attribute presence check (axe image-alt, P3 alt rule)",
    "1.3.1 Info and Relationships (Level A): automated landmark, sequential heading, list markup, and bound label[for]/htmlFor checks (axe + P3 rules)",
    "1.4.3 Contrast (Minimum) (Level AA): automated rendered text contrast >= 4.5:1 and AA-verified Tailwind palette check (axe color-contrast, P3 palette)",
    "2.4.1 Bypass Blocks (Level A): automated semantic landmark regions (header, nav, main, footer)",
    "2.4.2 Page Titled (Level A): automated document title check in validation host",
    "2.4.4 Link Purpose (In Context) (Level A): automated non-empty accessible name check on links (axe link-name)",
    "3.1.1 Language of Page (Level A): automated html[lang] attribute check",
    "3.3.2 Labels or Instructions (Level A): automated programmatic input label association (axe label, P3 htmlFor binding)",
    "4.1.1 Parsing (Level A): automated strict TypeScript/JSX compilation and DOM well-formedness check",
    "4.1.2 Name, Role, Value (Level A): automated accessible name and native button/a/input control semantics (axe button-name/aria-*, P3 controls)",
)

WCAG_MANUAL_REVIEW_CRITERIA: tuple[str, ...] = (
    '1.1.1 Non-text Content (Level A): manually verify alt text accurately describes image meaning and decorative alt="" matches intent',
    "1.2.1–1.2.5 Time-based Media (Level A/AA): manually verify captions, transcripts, and audio descriptions when media is added",
    "1.3.2 Meaningful Sequence (Level A): manually verify visual reading order matches logical DOM order",
    "1.3.3 Sensory Characteristics (Level A): manually verify instructions do not rely solely on shape, size, color, or location",
    "1.4.4 & 1.4.10 Resize Text & Reflow (Level AA): manually verify 200% text zoom and 320px viewport reflow without clipping",
    "1.4.11 Non-text Contrast (Level AA): manually verify >= 3:1 contrast for focus indicators, custom graphics, and input borders",
    "2.1.1 & 2.1.2 Keyboard & No Keyboard Trap (Level A): manually verify full keyboard operability without focus traps",
    "2.4.3 & 2.4.7 Focus Order & Focus Visible (Level A/AA): manually verify logical Tab order and visible keyboard focus indicators",
    "2.4.6 Headings and Labels (Level AA): manually verify headings and form labels clearly describe topic or purpose",
    "3.2.1–3.2.4 Predictable Navigation & Consistent Identification (Level A/AA): manually verify predictable behavior across interactive states",
    "3.3.1–3.3.4 Error Identification, Suggestions & Prevention (Level A/AA): manually verify runtime validation messages and error recovery",
)

WCAG_COVERAGE_NOTES = (
    "Automated verification covers axe-core (wcag2a, wcag2aa, wcag21a, wcag21aa) and P3 synthesis rules; "
    "semantic accuracy, keyboard/focus behavior, zoom/reflow, and interactive error handling require manual review."
)


class WCAGCoverage(BaseModel):
    """Explicit statement of WCAG 2.1 A/AA automated vs manual-review criteria (F-103)."""

    standard: str = "WCAG 2.1 A/AA"
    axe_rule_sets: list[str] = Field(default_factory=lambda: list(DEFAULT_AXE_TAGS))
    automated_criteria: list[str] = Field(default_factory=lambda: list(WCAG_AUTOMATED_CRITERIA))
    manual_review_criteria: list[str] = Field(
        default_factory=lambda: list(WCAG_MANUAL_REVIEW_CRITERIA)
    )
    notes: str = WCAG_COVERAGE_NOTES


def build_wcag_coverage(axe_tags: Sequence[str] | None = None) -> WCAGCoverage:
    """Construct the WCAG 2.1 A/AA coverage statement for a validation report (F-103)."""
    rule_sets = list(axe_tags) if axe_tags is not None else list(DEFAULT_AXE_TAGS)
    return WCAGCoverage(
        standard="WCAG 2.1 A/AA",
        axe_rule_sets=rule_sets,
        automated_criteria=list(WCAG_AUTOMATED_CRITERIA),
        manual_review_criteria=list(WCAG_MANUAL_REVIEW_CRITERIA),
        notes=WCAG_COVERAGE_NOTES,
    )


class TokenUsage(BaseModel):
    """Aggregated token counts across all LLM calls in a run (F-102)."""

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class ModelCallAttribution(BaseModel):
    """Per-call model attribution written into the validation report (F-115, Invariant #11)."""

    purpose: CallPurpose
    serving_model_id: str
    serving_provider: str
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    latency_ms: float = Field(ge=0.0)
    failover_count: int = Field(ge=0)
    pinned: bool = False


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


class StageTrace(BaseModel):
    """Per-stage execution timing, token usage, and metadata record (F-102)."""

    stage: str
    duration_ms: float = Field(ge=0.0)
    status: Literal["ok", "failed", "repaired"] = "ok"
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    details: dict[str, Any] = Field(default_factory=dict)


class ValidationReport(BaseModel):
    """Five-part validation defect report plus coverage, timings, tokens, and model attribution (F-004, F-102, F-103, F-115)."""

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
    wcag_coverage: WCAGCoverage = Field(default_factory=build_wcag_coverage)
    stage_timings: list[StageTrace] = Field(default_factory=list)
    total_duration_ms: float | None = Field(default=None, ge=0.0)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    model_calls: list[ModelCallAttribution] = Field(default_factory=list)
    pinned_model: str | None = None
    artifacts: dict[str, str] = Field(default_factory=dict)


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
    outcome: Literal["accepted", "fallback"] = "accepted"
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
