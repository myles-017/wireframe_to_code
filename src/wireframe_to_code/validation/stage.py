"""Validation stage entry point and Pipeline ValidatorStage adapter (F-080 – F-088)."""

from __future__ import annotations

import io
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from PIL import Image

from wireframe_to_code.config import AppConfig
from wireframe_to_code.fusion.fuse import extract_uncertain_labels
from wireframe_to_code.pipeline.contracts import (
    EmittedComponent,
    PreprocessedImage,
    build_wcag_coverage,
)
from wireframe_to_code.validation.axe import aggregate_axe_results
from wireframe_to_code.validation.models import DefectReport
from wireframe_to_code.validation.renderer import ComponentRenderer, PlaywrightRenderer
from wireframe_to_code.validation.runtime import RuntimeStats
from wireframe_to_code.validation.sandbox import ComponentCompiler, SandboxCompiler
from wireframe_to_code.validation.structure import (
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


def _decode_sketch(image: PreprocessedImage) -> Image.Image:
    with Image.open(io.BytesIO(image.image_bytes)) as raw:
        return raw.convert("RGB")


def _extract_uncertain(ir: Mapping[str, Any]) -> list[str]:
    if not isinstance(ir.get("elements"), list):
        return []
    return extract_uncertain_labels(ir)


def validate(
    component: EmittedComponent,
    ir: Mapping[str, Any],
    image: PreprocessedImage,
    config: AppConfig | None = None,
    *,
    compiler: ComponentCompiler | None = None,
    renderer: ComponentRenderer | None = None,
    clip_scorer: VisualEmbeddingScorer | None = None,
    artifact_dir: Path | None = None,
) -> DefectReport:
    """Validate a synthesized TSX component against compile, a11y, structure, and visual gates."""
    cfg = config or AppConfig()
    val_cfg = cfg.validation
    comp = compiler or SandboxCompiler()
    rend = renderer or PlaywrightRenderer()
    scorer = clip_scorer or OpenCLIPVisualScorer()

    uncertain_labels = _extract_uncertain(ir)

    wcag_coverage = build_wcag_coverage(val_cfg.axe_tags)

    # F-080: strict tsc compile gate; short-circuit immediately on failure with zero rendering.
    compile_res = comp.compile(component.tsx_code, cfg)
    if not compile_res.ok:
        report = DefectReport(
            passed=False,
            compile_ok=False,
            compile_diagnostics=compile_res.diagnostics,
            axe_violations=[],
            axe_score=None,
            dom_node_count=None,
            iou_table={},
            mean_iou=None,
            dom_similarity=None,
            clip_score=None,
            ssim_score=None,
            check_results={
                "compile": False,
                "accessibility": False,
                "structure": False,
                "visual": False,
            },
            residual_issues=[
                f"TypeScript compile failed ({len(compile_res.diagnostics)} diagnostic line(s))."
            ],
            uncertain_labels=uncertain_labels,
            wcag_coverage=wcag_coverage,
        )
        if artifact_dir is not None:
            artifact_dir.mkdir(parents=True, exist_ok=True)
            report_path = artifact_dir / "defect_report.json"
            report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
            report.artifacts["defect_report"] = str(report_path)
        return report

    # F-081 / F-082: headless render at desktop & mobile + axe-core WCAG 2.1 A/AA.
    bundle = rend.render(component.tsx_code, cfg)
    desktop = bundle.desktop
    mobile = bundle.mobile

    if bundle.runtime_errors and desktop.dom_node_count == 0:
        return DefectReport(
            passed=False,
            compile_ok=False,
            compile_diagnostics=bundle.runtime_errors,
            check_results={
                "compile": False,
                "accessibility": False,
                "structure": False,
                "visual": False,
            },
            residual_issues=["Runtime render failed with empty DOM."],
            uncertain_labels=uncertain_labels,
            wcag_coverage=wcag_coverage,
        )

    axe_violations, axe_score, dom_node_count = aggregate_axe_results(
        desktop, mobile, val_cfg.axe_severity_weights
    )
    a11y_ok = axe_score <= val_cfg.max_axe_score

    # F-083: structure alignment (per-element IoU vs IR + DOM similarity vs planner/a11y tree).
    iou_table, mean_iou = compute_iou_table(ir, desktop.element_boxes)
    ref_dom_xml = resolve_reference_dom(component, ir, cfg)
    if ref_dom_xml is not None:
        dom_similarity = compute_dom_similarity(desktop.rendered_dom_xml, ref_dom_xml)
    else:
        dom_similarity = 1.0 if desktop.dom_node_count > 0 else 0.0
    structure_ok = mean_iou >= val_cfg.min_iou and dom_similarity >= val_cfg.min_dom_similarity

    # F-084 – F-086: neutral wireframe view + CLIP ViT + SSIM against preprocessed sketch.
    sketch_img = _decode_sketch(image)
    wireframe_img = render_wireframe_view(desktop, sketch_img.size)
    clip_score = scorer.similarity(wireframe_img, sketch_img, cfg)
    ssim_score = compute_ssim_score(wireframe_img, sketch_img)
    visual_ok = clip_score >= val_cfg.min_clip and ssim_score >= val_cfg.min_ssim

    # F-088: overall acceptance requires all checks to pass simultaneously.
    overall_passed = bool(compile_res.ok and a11y_ok and structure_ok and visual_ok)

    residual_issues: list[str] = list(bundle.runtime_errors)
    if not a11y_ok:
        rule_ids = sorted({str(v.get("id", "unknown")) for v in axe_violations})
        residual_issues.append(
            f"Accessibility failed: axe_score={axe_score:.4f} > max_axe_score={val_cfg.max_axe_score:.4f} "
            f"(violations={len(axe_violations)}: {', '.join(rule_ids)})"
        )
    if mean_iou < val_cfg.min_iou:
        low_ids = [k for k, v in iou_table.items() if v < val_cfg.min_iou]
        residual_issues.append(
            f"Structure IoU failed: mean_iou={mean_iou:.4f} < min_iou={val_cfg.min_iou:.4f} "
            f"(low elements: {', '.join(low_ids)})"
        )
    if dom_similarity < val_cfg.min_dom_similarity:
        residual_issues.append(
            f"DOM similarity failed: dom_similarity={dom_similarity:.4f} "
            f"< min_dom_similarity={val_cfg.min_dom_similarity:.4f}"
        )
    if clip_score < val_cfg.min_clip:
        residual_issues.append(
            f"Visual CLIP failed: clip_score={clip_score:.4f} < min_clip={val_cfg.min_clip:.4f}"
        )
    if ssim_score < val_cfg.min_ssim:
        residual_issues.append(
            f"Visual SSIM failed: ssim_score={ssim_score:.4f} < min_ssim={val_cfg.min_ssim:.4f}"
        )

    artifacts: dict[str, str] = {}
    if artifact_dir is not None:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        if desktop.screenshot_png is not None:
            desktop_path = artifact_dir / "desktop.png"
            desktop_path.write_bytes(desktop.screenshot_png)
            artifacts["desktop_screenshot"] = str(desktop_path)
        if mobile.screenshot_png is not None:
            mobile_path = artifact_dir / "mobile.png"
            mobile_path.write_bytes(mobile.screenshot_png)
            artifacts["mobile_screenshot"] = str(mobile_path)
        wireframe_path = artifact_dir / "wireframe.png"
        wireframe_img.save(wireframe_path, format="PNG")
        artifacts["wireframe_view"] = str(wireframe_path)
        sketch_path = artifact_dir / "sketch.png"
        sketch_img.save(sketch_path, format="PNG")
        artifacts["sketch"] = str(sketch_path)

    report = DefectReport(
        passed=overall_passed,
        compile_ok=True,
        compile_diagnostics=[],
        axe_violations=axe_violations,
        axe_score=round(axe_score, 6),
        dom_node_count=dom_node_count,
        iou_table=iou_table,
        mean_iou=mean_iou,
        dom_similarity=dom_similarity,
        clip_score=clip_score,
        ssim_score=ssim_score,
        check_results={
            "compile": True,
            "accessibility": a11y_ok,
            "structure": structure_ok,
            "visual": visual_ok,
        },
        residual_issues=residual_issues,
        uncertain_labels=uncertain_labels,
        wcag_coverage=wcag_coverage,
        artifacts=artifacts,
    )

    if artifact_dir is not None:
        report_path = artifact_dir / "defect_report.json"
        report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        report.artifacts["defect_report"] = str(report_path)

    return report


class ValidationStage:
    """Implements ``ValidatorStage`` for the end-to-end pipeline orchestrator."""

    def __init__(
        self,
        *,
        compiler: ComponentCompiler | None = None,
        renderer: ComponentRenderer | None = None,
        clip_scorer: VisualEmbeddingScorer | None = None,
        artifact_dir: Path | None = None,
        keep_warm: bool = True,
    ) -> None:
        self.compiler: ComponentCompiler = compiler or SandboxCompiler()
        self.renderer: ComponentRenderer = renderer or PlaywrightRenderer(keep_warm=keep_warm)
        self.clip_scorer: VisualEmbeddingScorer = clip_scorer or OpenCLIPVisualScorer()
        self.artifact_dir = artifact_dir

    @property
    def runtime_stats(self) -> RuntimeStats:
        stats = getattr(self.renderer, "stats", None)
        if isinstance(stats, RuntimeStats):
            return stats
        return RuntimeStats()

    def warm_up(self, config: AppConfig | None = None) -> RuntimeStats:
        warm_fn = getattr(self.renderer, "warm_up", None)
        if callable(warm_fn):
            res = warm_fn(config)
            if isinstance(res, RuntimeStats):
                return res
        return self.runtime_stats

    def close(self) -> None:
        close_fn = getattr(self.renderer, "close", None)
        if callable(close_fn):
            close_fn()

    def __enter__(self) -> ValidationStage:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def run(
        self,
        component: EmittedComponent,
        ir: dict[str, Any],
        image: PreprocessedImage,
        config: AppConfig,
    ) -> DefectReport:
        return validate(
            component,
            ir,
            image,
            config,
            compiler=self.compiler,
            renderer=self.renderer,
            clip_scorer=self.clip_scorer,
            artifact_dir=self.artifact_dir,
        )
