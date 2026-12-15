"""P9 validation stage unit & integration tests (offline, synthetic fixtures only; F-080–F-088)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from wireframe_to_code.a11y.stage import RuleA11yStage
from wireframe_to_code.config import AppConfig
from wireframe_to_code.emit.stage import RuleEmitterStage
from wireframe_to_code.ir.models import IR
from wireframe_to_code.layout.planner import plan_layout
from wireframe_to_code.pipeline.contracts import EmittedComponent, PreprocessedImage
from wireframe_to_code.pipeline.orchestrator import Pipeline
from wireframe_to_code.preprocess.pipeline import preprocess
from wireframe_to_code.validation.axe import compute_axe_score
from wireframe_to_code.validation.models import (
    AxeViolation,
    CompileResult,
    DefectReport,
    RenderBundle,
    RenderedBox,
    ViewportRender,
)
from wireframe_to_code.validation.preview import (
    BAD_SYNTHETIC_TSX,
    COMPILE_FAIL_TSX,
    GOOD_SYNTHETIC_TSX,
    run_p9_preview,
)
from wireframe_to_code.validation.renderer import PlaywrightRenderer
from wireframe_to_code.validation.sandbox import compile_candidate
from wireframe_to_code.validation.stage import ValidationStage, validate
from wireframe_to_code.validation.structure import (
    bbox_iou,
    compute_dom_similarity,
    compute_iou_table,
)
from wireframe_to_code.validation.visual import compute_ssim_score, render_wireframe_view

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SYNTHETIC_IR_PATH = FIXTURES_DIR / "ir" / "synthetic_landing.json"
SYNTHETIC_SKETCH_PATH = FIXTURES_DIR / "sketches" / "synthetic_landing.png"


def _load_synthetic_inputs() -> tuple[dict[str, Any], PreprocessedImage, str]:
    cfg = AppConfig()
    raw_ir = json.loads(SYNTHETIC_IR_PATH.read_text(encoding="utf-8"))
    ir = IR.model_validate(raw_ir).model_dump(mode="json")
    pre = preprocess(SYNTHETIC_SKETCH_PATH.read_bytes(), cfg)
    a11y_dom = RuleA11yStage().run(plan_layout(ir, cfg), cfg)
    return ir, pre, a11y_dom.xml_tree


def _box_from_norm(
    ir_id: str | None,
    tag: str,
    nx: float,
    ny: float,
    nw: float,
    nh: float,
    *,
    role: str | None = None,
    has_text: bool = False,
) -> RenderedBox:
    return RenderedBox(
        ir_id=ir_id,
        tag=tag,
        x=nx * 1280.0,
        y=ny * 800.0,
        w=nw * 1280.0,
        h=nh * 800.0,
        norm_x=nx,
        norm_y=ny,
        norm_w=nw,
        norm_h=nh,
        role=role,
        has_text=has_text,
    )


def _matching_render_bundle(
    ir: dict[str, Any],
    dom_xml: str,
    *,
    violations: list[AxeViolation] | None = None,
    dom_node_count: int = 17,
) -> RenderBundle:
    boxes = [
        _box_from_norm("page_1", "div", 0.0, 0.0, 1.0, 1.0),
        _box_from_norm("header_1", "header", 0.04, 0.04, 0.92, 0.12),
        _box_from_norm("nav_1", "nav", 0.45, 0.06, 0.48, 0.08),
        _box_from_norm("hero_img_1", "img", 0.04, 0.20, 0.44, 0.42),
        _box_from_norm("hero_heading_1", "h1", 0.52, 0.22, 0.42, 0.10, has_text=True),
        _box_from_norm("hero_text_1", "p", 0.52, 0.35, 0.42, 0.14, has_text=True),
        _box_from_norm("cta_btn_1", "button", 0.52, 0.52, 0.22, 0.08, role="button", has_text=True),
    ]
    el_map = {b.ir_id: b for b in boxes if b.ir_id is not None}
    png_buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(255, 255, 255)).save(png_buf, format="PNG")
    png = png_buf.getvalue()

    desktop = ViewportRender(
        viewport_name="desktop",
        width=1280,
        height=800,
        root_width=1280.0,
        root_height=800.0,
        dom_node_count=dom_node_count,
        screenshot_png=png,
        element_boxes=el_map,
        all_boxes=boxes,
        rendered_dom_xml=dom_xml,
        axe_violations=list(violations or []),
    )
    mobile = ViewportRender(
        viewport_name="mobile",
        width=375,
        height=812,
        root_width=375.0,
        root_height=812.0,
        dom_node_count=dom_node_count,
        screenshot_png=png,
        element_boxes=el_map,
        all_boxes=boxes,
        rendered_dom_xml=dom_xml,
        axe_violations=[],
    )
    return RenderBundle(desktop=desktop, mobile=mobile)


class _StubCompiler:
    def __init__(self, *, ok: bool = True, diagnostics: list[str] | None = None) -> None:
        self.ok = ok
        self.diagnostics = list(diagnostics or [])
        self.calls = 0

    def compile(self, tsx_code: str, config: AppConfig) -> CompileResult:
        self.calls += 1
        return CompileResult(ok=self.ok, diagnostics=self.diagnostics)


class _StubRenderer:
    def __init__(self, bundle: RenderBundle) -> None:
        self.bundle = bundle
        self.calls = 0

    def render(self, tsx_code: str, config: AppConfig) -> RenderBundle:
        self.calls += 1
        return self.bundle


class _StubClipScorer:
    def __init__(self, score: float = 0.88) -> None:
        self.score = score
        self.calls = 0

    def similarity(self, wireframe_img: Image.Image, sketch_img: Image.Image, config: AppConfig) -> float:
        self.calls += 1
        return self.score


# ---------------------------------------------------------------------------
# Open Questions #6, #9, #10 config defaults
# ---------------------------------------------------------------------------


def test_p9_config_defaults_q6_q9_q10() -> None:
    val = AppConfig().validation
    assert val.clip_model_name == "ViT-B-32"
    assert val.clip_pretrained == "openai"
    assert val.clip_cache_dir == "src/.cache/hf"
    assert val.playwright_browsers_dir == "src/.cache/playwright"
    assert val.axe_severity_weights == {
        "minor": 0.1,
        "moderate": 0.2,
        "serious": 0.3,
        "critical": 0.4,
    }
    assert val.max_axe_score == pytest.approx(0.0)
    assert val.min_iou == pytest.approx(0.50)
    assert val.min_dom_similarity == pytest.approx(0.80)
    assert val.min_clip == pytest.approx(0.70)
    assert val.min_ssim == pytest.approx(0.50)
    assert val.min_unaffected_dom_similarity == pytest.approx(0.90)


# ---------------------------------------------------------------------------
# F-080: Compile gate short-circuit (mocked + real strict tsc)
# ---------------------------------------------------------------------------


def test_f080_compile_failure_short_circuits_without_render() -> None:
    ir, pre, dom_xml = _load_synthetic_inputs()
    bundle = _matching_render_bundle(ir, dom_xml)
    renderer = _StubRenderer(bundle)
    clip = _StubClipScorer(0.95)
    compiler = _StubCompiler(ok=False, diagnostics=["Candidate.tsx(2,9): error TS2322"])

    report = validate(
        EmittedComponent(tsx_code=COMPILE_FAIL_TSX, accessible_dom_xml=dom_xml),
        ir,
        pre,
        AppConfig(),
        compiler=compiler,
        renderer=renderer,
        clip_scorer=clip,
    )

    assert compiler.calls == 1
    assert renderer.calls == 0
    assert clip.calls == 0
    assert report.passed is False
    assert report.compile_ok is False
    assert report.compile_diagnostics == ["Candidate.tsx(2,9): error TS2322"]
    assert report.check_results["compile"] is False
    assert report.axe_score is None
    assert report.mean_iou is None
    assert report.clip_score is None
    assert report.ssim_score is None


def test_f080_real_tsc_compile_failure_short_circuits_without_render() -> None:
    ir, pre, dom_xml = _load_synthetic_inputs()
    bundle = _matching_render_bundle(ir, dom_xml)
    renderer = _StubRenderer(bundle)
    clip = _StubClipScorer(0.95)

    res = compile_candidate(COMPILE_FAIL_TSX, AppConfig())
    assert res.ok is False
    assert any("TS2322" in line for line in res.diagnostics)

    report = validate(
        EmittedComponent(tsx_code=COMPILE_FAIL_TSX, accessible_dom_xml=dom_xml),
        ir,
        pre,
        AppConfig(),
        renderer=renderer,
        clip_scorer=clip,
    )
    assert report.passed is False
    assert report.compile_ok is False
    assert any("TS2322" in line for line in report.compile_diagnostics)
    assert renderer.calls == 0
    assert clip.calls == 0


# ---------------------------------------------------------------------------
# F-082: DOM-shrinkage invariance on normalized axe-core score
# ---------------------------------------------------------------------------


def test_f082_normalized_axe_score_prevents_dom_shrinkage_hacking() -> None:
    weights = AppConfig().validation.axe_severity_weights
    single_critical = [AxeViolation(id="image-alt", impact="critical", node_count=1)]

    # Removing clean DOM elements shrinks denominator -> normalized score strictly increases.
    full_dom_score = compute_axe_score(single_critical, dom_node_count=20, weights=weights)
    shrunk_dom_score = compute_axe_score(single_critical, dom_node_count=5, weights=weights)
    assert shrunk_dom_score > full_dom_score
    assert full_dom_score == pytest.approx(0.4 / 20)
    assert shrunk_dom_score == pytest.approx(0.4 / 5)

    # Uniformly shrinking a page (proportional violations & nodes) keeps normalized score constant.
    score_10 = compute_axe_score(
        [AxeViolation(id="color-contrast", impact="serious", node_count=2)],
        dom_node_count=10,
        weights=weights,
    )
    score_5 = compute_axe_score(
        [AxeViolation(id="color-contrast", impact="serious", node_count=1)],
        dom_node_count=5,
        weights=weights,
    )
    assert score_5 == pytest.approx(score_10)

    # Even if an agent deletes the offending IR element entirely so axe=0, structure gate fails.
    ir, pre, dom_xml = _load_synthetic_inputs()
    shrunk_bundle = _matching_render_bundle(ir, "<main />", violations=[], dom_node_count=1)
    shrunk_bundle.desktop.element_boxes.pop("hero_img_1", None)
    shrunk_bundle.desktop.element_boxes.pop("cta_btn_1", None)
    report = validate(
        EmittedComponent(tsx_code=GOOD_SYNTHETIC_TSX, accessible_dom_xml=dom_xml),
        ir,
        pre,
        AppConfig(),
        compiler=_StubCompiler(ok=True),
        renderer=_StubRenderer(shrunk_bundle),
        clip_scorer=_StubClipScorer(0.90),
    )
    assert report.axe_score == 0.0
    assert report.check_results["accessibility"] is True
    assert report.check_results["structure"] is False
    assert report.passed is False


# ---------------------------------------------------------------------------
# F-083: Per-element IoU & DOM similarity
# ---------------------------------------------------------------------------


def test_f083_iou_and_dom_similarity_metrics() -> None:
    assert bbox_iou((0.1, 0.1, 0.4, 0.4), (0.1, 0.1, 0.4, 0.4)) == pytest.approx(1.0)
    assert bbox_iou((0.0, 0.0, 0.2, 0.2), (0.5, 0.5, 0.2, 0.2)) == pytest.approx(0.0)
    assert bbox_iou((0.0, 0.0, 0.4, 0.4), (0.2, 0.0, 0.4, 0.4)) == pytest.approx(1.0 / 3.0)
    assert bbox_iou((0.0, 0.0, 0.0, 0.2), (0.0, 0.0, 0.2, 0.2)) == pytest.approx(0.0)

    ir, _, dom_xml = _load_synthetic_inputs()
    bundle = _matching_render_bundle(ir, dom_xml)
    bundle.desktop.element_boxes.pop("cta_btn_1")
    table, mean_iou = compute_iou_table(ir, bundle.desktop.element_boxes)
    assert table["page_1"] == pytest.approx(1.0)
    assert table["hero_img_1"] == pytest.approx(1.0)
    assert table["cta_btn_1"] == 0.0
    # 5 matched non-page elements at 1.0 + 1 missing at 0.0 -> 5/6
    assert mean_iou == pytest.approx(5.0 / 6.0, abs=1e-3)

    assert compute_dom_similarity(dom_xml, dom_xml) == pytest.approx(1.0)
    mutated_xml = dom_xml.replace("<button ", "<div ").replace("</button>", "</div>")
    dropped_xml = "<div data-ir-id='page_1'><main><h1 data-ir-id='hero_heading_1' /></main></div>"
    assert compute_dom_similarity(mutated_xml, dom_xml) < 1.0
    assert compute_dom_similarity(dropped_xml, dom_xml) < 0.6


# ---------------------------------------------------------------------------
# F-084 – F-086: Wireframe view style invariance, SSIM, and CLIP bounds
# ---------------------------------------------------------------------------


def test_f084_wireframe_view_is_grayscale_nofill_and_style_invariant() -> None:
    ir, pre, dom_xml = _load_synthetic_inputs()
    bundle_a = _matching_render_bundle(ir, dom_xml)
    bundle_b = _matching_render_bundle(ir, dom_xml)
    # Different styled screenshots shouldn't affect the wireframe view at all.
    blue_png = io.BytesIO()
    Image.new("RGB", (64, 64), color=(15, 23, 42)).save(blue_png, format="PNG")
    bundle_b.desktop.screenshot_png = blue_png.getvalue()

    wf_a = render_wireframe_view(bundle_a.desktop, (pre.width, pre.height))
    wf_b = render_wireframe_view(bundle_b.desktop, (pre.width, pre.height))

    assert wf_a.mode == "L"
    assert wf_a.size == (pre.width, pre.height)
    assert wf_a.tobytes() == wf_b.tobytes()

    arr = np.asarray(wf_a)
    white_ratio = float(np.mean(arr >= 250))
    black_ratio = float(np.mean(arr <= 10))
    assert white_ratio > 0.80  # interiors are unfilled white
    assert black_ratio > 0.01  # outlined strokes present


def test_f085_f086_visual_alignment_ssim_and_clip_bounds() -> None:
    ir, pre, dom_xml = _load_synthetic_inputs()
    bundle = _matching_render_bundle(ir, dom_xml)
    wf = render_wireframe_view(bundle.desktop, (pre.width, pre.height))

    with Image.open(io.BytesIO(pre.image_bytes)) as raw_sk:
        sketch_img = raw_sk.convert("RGB")

    assert compute_ssim_score(wf, wf) == pytest.approx(1.0)
    matched_ssim = compute_ssim_score(wf, sketch_img)

    # Shifted / mismatched layout canvas scores lower on SSIM than aligned layout.
    mismatch_img = Image.new("L", sketch_img.size, color=255)
    draw = ImageDraw.Draw(mismatch_img)
    for y in range(20, sketch_img.height - 20, 22):
        draw.rectangle([20, y, sketch_img.width - 20, y + 12], outline=0, width=3)
    mismatched_ssim = compute_ssim_score(mismatch_img, sketch_img)

    assert -1.0 <= matched_ssim <= 1.0
    assert matched_ssim > mismatched_ssim

    clip_score = _StubClipScorer(0.87).similarity(wf, sketch_img, AppConfig())
    assert -1.0 <= clip_score <= 1.0


# ---------------------------------------------------------------------------
# F-087 & F-088: Five-part DefectReport Pydantic model & combined gate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("failing_check", "overrides"),
    [
        ("none", {}),
        ("compile", {"compile_ok": False}),
        (
            "accessibility",
            {"violations": [AxeViolation(id="color-contrast", impact="serious", node_count=2)]},
        ),
        ("structure_iou", {"shift_boxes": True}),
        ("structure_dom", {"override_dom": "<div />"}),
        ("visual_clip", {"clip_score": 0.45}),
        ("visual_ssim", {"min_ssim_override": 0.99}),
    ],
)
def test_f087_f088_combined_gate_and_defect_report_roundtrip(
    failing_check: str,
    overrides: dict[str, Any],
) -> None:
    ir, pre, dom_xml = _load_synthetic_inputs()
    ir["elements"][-1]["uncertain"] = True
    ir["elements"][-1]["label"] = "Get Started"

    bundle = _matching_render_bundle(
        ir,
        overrides.get("override_dom", dom_xml),
        violations=overrides.get("violations"),
    )
    if overrides.get("shift_boxes"):
        for k, box in list(bundle.desktop.element_boxes.items()):
            if k != "page_1":
                bundle.desktop.element_boxes[k] = box.model_copy(update={"norm_x": 0.0, "norm_y": 0.9, "norm_w": 0.05, "norm_h": 0.05})

    cfg = AppConfig()
    if "min_ssim_override" in overrides:
        cfg = cfg.with_overrides({"validation": {"min_ssim": overrides["min_ssim_override"]}})

    compiler = _StubCompiler(
        ok=overrides.get("compile_ok", True),
        diagnostics=[] if overrides.get("compile_ok", True) else ["TS1005: ';' expected"],
    )
    report = validate(
        EmittedComponent(tsx_code=GOOD_SYNTHETIC_TSX, accessible_dom_xml=dom_xml),
        ir,
        pre,
        cfg,
        compiler=compiler,
        renderer=_StubRenderer(bundle),
        clip_scorer=_StubClipScorer(overrides.get("clip_score", 0.90)),
    )

    roundtrip = DefectReport.model_validate_json(report.model_dump_json())
    assert roundtrip.uncertain_labels == ["cta_btn_1: Get Started"]
    assert {"compile", "accessibility", "structure", "visual"} <= set(roundtrip.check_results)

    if failing_check == "none":
        assert roundtrip.passed is True
        assert all(roundtrip.check_results.values())
    else:
        assert roundtrip.passed is False
        expected_key = failing_check.split("_")[0]
        assert roundtrip.check_results[expected_key] is False


# ---------------------------------------------------------------------------
# Targeted Vite + Playwright + axe-core integration tests (mocked CLIP)
# ---------------------------------------------------------------------------


def test_f081_f088_playwright_axe_integration_good_and_bad_cases(tmp_path: Path) -> None:
    ir, pre, dom_xml = _load_synthetic_inputs()
    cfg = AppConfig()
    renderer = PlaywrightRenderer()
    clip = _StubClipScorer(0.88)

    good_dir = tmp_path / "good"
    good_report = validate(
        EmittedComponent(tsx_code=GOOD_SYNTHETIC_TSX, accessible_dom_xml=dom_xml),
        ir,
        pre,
        cfg,
        renderer=renderer,
        clip_scorer=clip,
        artifact_dir=good_dir,
    )
    assert good_report.compile_ok is True
    assert good_report.axe_score == pytest.approx(0.0)
    assert good_report.axe_violations == []
    assert (good_report.mean_iou or 0.0) >= cfg.validation.min_iou
    assert good_report.dom_similarity == pytest.approx(1.0)
    assert (good_report.ssim_score or 0.0) >= cfg.validation.min_ssim
    assert good_report.passed is True
    assert Path(good_report.artifacts["desktop_screenshot"]).exists()
    assert Path(good_report.artifacts["mobile_screenshot"]).exists()
    assert Path(good_report.artifacts["wireframe_view"]).exists()
    assert Path(good_report.artifacts["defect_report"]).exists()

    # Verify ValidationStage also works cleanly when wired inside Pipeline.stubbed().
    class _FixedEmitter:
        def run(self, dom: Any, ir_data: dict[str, Any], c: AppConfig) -> EmittedComponent:
            return EmittedComponent(tsx_code=GOOD_SYNTHETIC_TSX, accessible_dom_xml=dom_xml)

    pipe = Pipeline.stubbed(
        config=cfg,
        emitter=_FixedEmitter(),
        validator=ValidationStage(renderer=renderer, clip_scorer=clip),
    )
    pipe_res = pipe.run(SYNTHETIC_SKETCH_PATH)
    assert pipe_res.validation_report.compile_ok is True
    assert pipe_res.validation_report.axe_score == pytest.approx(0.0)
    assert pipe_res.validation_report.dom_node_count == good_report.dom_node_count

    bad_dir = tmp_path / "bad"
    bad_report = validate(
        EmittedComponent(tsx_code=BAD_SYNTHETIC_TSX, accessible_dom_xml=dom_xml),
        ir,
        pre,
        cfg,
        renderer=renderer,
        clip_scorer=clip,
        artifact_dir=bad_dir,
    )
    assert bad_report.compile_ok is True
    assert bad_report.passed is False
    assert bad_report.check_results["accessibility"] is False
    assert bad_report.check_results["structure"] is False
    assert (bad_report.axe_score or 0.0) > 0.0
    violation_ids = {v["id"] for v in bad_report.axe_violations}
    assert {"image-alt", "label", "button-name"} & violation_ids


def test_f084_playwright_style_invariance_real_chromium() -> None:
    cfg = AppConfig()
    renderer = PlaywrightRenderer()

    variant_a = """
export default function GeneratedWireframe() {
  return (
    <main data-ir-id="page_1" className="flex flex-col gap-4 p-6 min-h-screen w-full bg-white text-slate-900">
      <header data-ir-id="header_1" className="w-full h-24 border border-slate-300 bg-white">
        <h1 data-ir-id="hero_heading_1" className="text-xl font-bold">Title</h1>
      </header>
      <button data-ir-id="cta_btn_1" type="button" className="w-48 h-12 bg-blue-700 text-white">Go</button>
    </main>
  );
}
"""
    variant_b = """
export default function GeneratedWireframe() {
  return (
    <main data-ir-id="page_1" className="flex flex-col gap-4 p-6 min-h-screen w-full bg-amber-100 text-purple-950">
      <header data-ir-id="header_1" className="w-full h-24 border border-emerald-600 bg-emerald-200 rounded-xl shadow-lg">
        <h1 data-ir-id="hero_heading_1" className="text-xl font-bold text-emerald-950">Title</h1>
      </header>
      <button data-ir-id="cta_btn_1" type="button" className="w-48 h-12 bg-rose-700 text-yellow-100 rounded-full shadow">Go</button>
    </main>
  );
}
"""
    res_a = renderer.render(variant_a, cfg)
    res_b = renderer.render(variant_b, cfg)
    wf_a = render_wireframe_view(res_a.desktop, (800, 500))
    wf_b = render_wireframe_view(res_b.desktop, (800, 500))

    assert wf_a.tobytes() == wf_b.tobytes()
    assert compute_ssim_score(wf_a, wf_b) == pytest.approx(1.0)


def test_p9_preview_writes_artifacts_and_report_with_injected_backends(tmp_path: Path) -> None:
    ir, _, dom_xml = _load_synthetic_inputs()
    bundle = _matching_render_bundle(ir, dom_xml)

    class _MixedCompiler:
        def compile(self, tsx_code: str, config: AppConfig) -> CompileResult:
            if "not_a_number" in tsx_code:
                return CompileResult(ok=False, diagnostics=["Candidate.tsx(2,9): error TS2322"])
            return CompileResult(ok=True, diagnostics=[])

    summary = run_p9_preview(
        output_dir=tmp_path,
        compiler=_MixedCompiler(),
        renderer=_StubRenderer(bundle),
        clip_scorer=_StubClipScorer(0.89),
    )

    assert Path(summary["report_md"]).exists()
    assert (tmp_path / "summary.json").exists()
    assert summary["cases"]["good_case"]["passed"] is True
    assert summary["cases"]["compile_fail_case"]["compile_ok"] is False
    assert (tmp_path / "good_case_comparison.png").exists()
    assert (tmp_path / "good_case" / "defect_report.json").exists()
