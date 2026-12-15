"""Validation stage package: tsc compile gate, Playwright, axe-core, IoU/DOM, wireframe, CLIP/SSIM (P9)."""

from wireframe_to_code.validation.axe import aggregate_axe_results, compute_axe_score
from wireframe_to_code.validation.models import (
    AxeViolation,
    CompileResult,
    DefectReport,
    RenderBundle,
    RenderedBox,
    ViewportRender,
)
from wireframe_to_code.validation.renderer import ComponentRenderer, PlaywrightRenderer
from wireframe_to_code.validation.runtime import RuntimeStats, WarmValidationRuntime
from wireframe_to_code.validation.sandbox import (
    ComponentCompiler,
    SandboxCompiler,
    ViteDevServer,
    compile_candidate,
)
from wireframe_to_code.validation.stage import ValidationStage, validate
from wireframe_to_code.validation.structure import (
    bbox_iou,
    compute_dom_similarity,
    compute_iou_table,
    resolve_reference_dom,
)
from wireframe_to_code.validation.visual import (
    OpenCLIPVisualScorer,
    VisualEmbeddingScorer,
    compute_ssim_score,
    render_wireframe_view,
)
from wireframe_to_code.validation.wcag import (
    WCAG_AUTOMATED_CRITERIA,
    WCAG_MANUAL_REVIEW_CRITERIA,
    WCAGCoverage,
    build_wcag_coverage,
)

__all__ = [
    "AxeViolation",
    "CompileResult",
    "ComponentCompiler",
    "ComponentRenderer",
    "DefectReport",
    "OpenCLIPVisualScorer",
    "PlaywrightRenderer",
    "RenderBundle",
    "RenderedBox",
    "RuntimeStats",
    "SandboxCompiler",
    "ValidationStage",
    "ViewportRender",
    "VisualEmbeddingScorer",
    "ViteDevServer",
    "WCAG_AUTOMATED_CRITERIA",
    "WCAG_MANUAL_REVIEW_CRITERIA",
    "WCAGCoverage",
    "WarmValidationRuntime",
    "aggregate_axe_results",
    "bbox_iou",
    "build_wcag_coverage",
    "compile_candidate",
    "compute_axe_score",
    "compute_dom_similarity",
    "compute_iou_table",
    "compute_ssim_score",
    "render_wireframe_view",
    "resolve_reference_dom",
    "validate",
]
