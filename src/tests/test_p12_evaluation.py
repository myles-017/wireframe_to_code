"""P12 dataset, split-guard, calibration, resumable batch, metrics, baseline/ablations, and reporting tests (offline only)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from wireframe_to_code.config import AppConfig, ModelCapabilities, ModelConfig
from wireframe_to_code.evaluation import (
    LIGHTHOUSE_CLI_JS,
    BatchHaltedOnPinnedModelError,
    LighthouseResult,
    PrivacyPolicyError,
    ReproducibilityRecord,
    ReviewEntry,
    SplitViolationError,
    adapt_gt_annotation,
    aggregate_ratings,
    aggregate_run_metrics,
    compute_ir_agreement,
    compute_run_metrics,
    enforce_evaluation_policy,
    escape_latex,
    find_local_chromium,
    generate_report_bundle,
    load_dataset,
    parse_lighthouse_json,
    run_baseline,
    run_batch,
    run_calibration_sweep,
    run_interactive_review,
    text_similarity,
    validate_and_render_gt_overlays,
)
from wireframe_to_code.ir.models import IR
from wireframe_to_code.ir.validate import validate_ir
from wireframe_to_code.pipeline.contracts import EmittedComponent, PreprocessedImage, ValidationReport
from wireframe_to_code.pipeline.stubs import StubOCRStage
from wireframe_to_code.providers.base import RateLimitError, VisionRequest
from wireframe_to_code.providers.fake import FakeProvider
from wireframe_to_code.providers.registry import ProviderRegistry

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SYNTHETIC_IR_PATH = FIXTURES_DIR / "ir" / "synthetic_landing.json"
SYNTHETIC_SKETCH_PATH = FIXTURES_DIR / "sketches" / "synthetic_landing.png"


def _synthetic_elements() -> list[dict[str, Any]]:
    raw = json.loads(SYNTHETIC_IR_PATH.read_text(encoding="utf-8"))
    ir = IR.model_validate(raw).model_dump(mode="json")
    els: list[dict[str, Any]] = []
    for el in ir["elements"]:
        cleaned = {k: v for k, v in el.items() if k not in ("uncertain", "ocr_confidence")}
        if cleaned["id"] == "hero_img_1":
            cleaned["functional_tag"] = "decorative"
        els.append(cleaned)
    return els


def _write_synthetic_dataset(root: Path) -> Path:
    data_dir = root / "data"
    sketches_dir = data_dir / "sketches"
    ann_dir = data_dir / "annotations"
    sketches_dir.mkdir(parents=True)
    ann_dir.mkdir(parents=True)

    raw_ir = json.loads(SYNTHETIC_IR_PATH.read_text(encoding="utf-8"))
    img_bytes = SYNTHETIC_SKETCH_PATH.read_bytes()

    # Convert to data/annotations draft format (parent, text, image_size) to verify adapter.
    draft_elements = [
        {
            "id": el["id"],
            "type": el["type"],
            "parent": el["parent_id"],
            "bbox": el["bbox"],
            "text": el.get("label"),
        }
        for el in raw_ir["elements"]
    ]

    rows = [
        ("D01", "D01.png", "Landing", "clean", "photo", "pencil", "dev"),
        ("D02", "D02.png", "Form", "medium", "scan", "ballpoint", "dev"),
        ("T01", "T01.png", "Landing", "messy", "photo", "pencil", "test"),
        ("T02", "T02.png", "Dashboard", "medium", "photo", "ballpoint", "test"),
    ]
    for sid, fname, *_ in rows:
        (sketches_dir / fname).write_bytes(img_bytes)
        (ann_dir / f"{sid}.json").write_text(
            json.dumps(
                {
                    "sketch": sid,
                    "source_image": fname,
                    "image_size": [1000, 700],
                    "root_synthetic": False,
                    "elements": draft_elements,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    (data_dir / "split.json").write_text(
        json.dumps({"dev": ["D01", "D02"], "test": ["T01", "T02"]}, indent=2),
        encoding="utf-8",
    )
    with (data_dir / "metadata.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sketch", "file", "page_type", "difficulty", "capture", "pen", "split", "n_elements"])
        for sid, fname, ptype, diff, cap, pen, sp in rows:
            writer.writerow([sid, fname, ptype, diff, cap, pen, sp, len(draft_elements)])

    return data_dir


def _fake_eval_config(
    model_ids: list[str] | None = None,
    *,
    pinned_model: str | None = "gemini-4-hydrogen",
) -> AppConfig:
    ids = model_ids or ["gemini-4-hydrogen", "gemini-3.8-flash"]
    return AppConfig().with_overrides(
        {
            "provider_chain": {
                "pinned_model": pinned_model,
                "models": [
                    ModelConfig(
                        model_id=mid,
                        provider="fake_vision",
                        capabilities=ModelCapabilities(
                            supports_image=True,
                            supports_json_mode=True,
                            supports_json_schema=True,
                        ),
                    ).model_dump()
                    for mid in ids
                ],
            }
        }
    )


class _FastValidator:
    """Offline validator writing synthetic desktop/mobile previews into artifact_dir."""

    def __init__(self, *, pass_all: bool = True, fail_ids: set[str] | None = None) -> None:
        self.pass_all = pass_all
        self.fail_ids = fail_ids or set()
        self.artifact_dir: Path | None = None
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def run(
        self,
        component: EmittedComponent,
        ir: dict[str, Any],
        image: PreprocessedImage,
        config: AppConfig,
    ) -> ValidationReport:
        del config
        compile_ok = "BROKEN_TSX" not in component.tsx_code
        has_bad_a11y = "<img " in component.tsx_code and "alt=" not in component.tsx_code
        axe_score = 0.05 if has_bad_a11y else 0.0
        axe_violations = (
            [{"id": "image-alt", "impact": "critical", "node_count": 1}] if has_bad_a11y else []
        )
        passed = bool(compile_ok and self.pass_all and not has_bad_a11y)
        if self.artifact_dir is not None:
            self.artifact_dir.mkdir(parents=True, exist_ok=True)
            if compile_ok:
                (self.artifact_dir / "desktop.png").write_bytes(SYNTHETIC_SKETCH_PATH.read_bytes())
                (self.artifact_dir / "mobile.png").write_bytes(SYNTHETIC_SKETCH_PATH.read_bytes())
                (self.artifact_dir / "wireframe.png").write_bytes(SYNTHETIC_SKETCH_PATH.read_bytes())
        return ValidationReport(
            passed=passed,
            compile_ok=compile_ok,
            compile_diagnostics=[] if compile_ok else ["TS2322: bad code"],
            axe_violations=axe_violations,
            axe_score=axe_score,
            dom_node_count=12,
            iou_table={"page_1": 1.0},
            mean_iou=0.82 if ir.get("elements") else 0.0,
            dom_similarity=0.96,
            clip_score=0.88 if compile_ok else None,
            ssim_score=0.66 if compile_ok else None,
            check_results={
                "compile": compile_ok,
                "accessibility": not has_bad_a11y,
                "structure": passed,
                "visual": compile_ok,
            },
            residual_issues=[] if passed else ["synthetic validation defect"],
        )


class _FakeLighthouse:
    def __init__(self, score: float = 0.96) -> None:
        self.score = score
        self.calls = 0

    def audit(self, tsx_code: str, config: AppConfig) -> LighthouseResult:
        del config
        self.calls += 1
        penalty = 0.25 if ("<img " in tsx_code and "alt=" not in tsx_code) else 0.0
        return LighthouseResult(
            auditor="lighthouse",
            available=True,
            accessibility_score=max(0.0, self.score - penalty),
            failed_audits=[],
        )


# ---------------------------------------------------------------------------
# F-120 – F-122 & Q#17: Dataset, GT validation/overlays, split guard & privacy
# ---------------------------------------------------------------------------


def test_f120_f122_dataset_loader_adapter_and_dev_split_guard(tmp_path: Path) -> None:
    data_dir = _write_synthetic_dataset(tmp_path)

    dev_records = load_dataset(data_dir, split="dev")
    assert [r.sketch_id for r in dev_records] == ["D01", "D02"]

    with pytest.raises(SplitViolationError, match="dev-only guard"):
        load_dataset(data_dir, split="test")
    with pytest.raises(SplitViolationError, match="dev-only guard"):
        load_dataset(data_dir, split="all")
    with pytest.raises(SplitViolationError, match="T01"):
        load_dataset(data_dir, split="dev", requested_ids=["D01", "T01"])

    test_records = load_dataset(data_dir, split="test", allow_test=True)
    assert [r.sketch_id for r in test_records] == ["T01", "T02"]

    raw_ann = json.loads((data_dir / "annotations" / "D01.json").read_text(encoding="utf-8"))
    adapted = adapt_gt_annotation(raw_ann)
    assert adapted["aspect_ratio"] == pytest.approx(1000 / 700)
    assert isinstance(validate_ir(adapted), IR)

    overlay_dir = tmp_path / "gt_overlays"
    summary = validate_and_render_gt_overlays(data_dir, overlay_dir, split="all")
    assert summary["total"] == 4
    assert summary["valid_count"] == 4
    assert (overlay_dir / "D01_gt_overlay.png").is_file()
    assert (overlay_dir / "T02_gt_overlay.png").is_file()
    assert Path(summary["report_md"]).is_file()


def test_q17_privacy_policy_and_pinned_enforcement() -> None:
    unpinned_cfg = _fake_eval_config(pinned_model=None)
    with pytest.raises(ValueError, match="pin a single model"):
        enforce_evaluation_policy(unpinned_cfg, require_pinned=True)

    nemotron_cfg = AppConfig().with_overrides(
        {"provider_chain": {"pinned_model": "nvidia/nemotron-3.5-super-vl:free"}}
    )
    with pytest.raises(PrivacyPolicyError, match="logs requests"):
        enforce_evaluation_policy(nemotron_cfg, require_pinned=True)

    # Allowed when explicitly opted in for non-sensitive data, and allowed for Gemini pinned model.
    enforce_evaluation_policy(nemotron_cfg, require_pinned=True, allow_logging_providers=True)
    enforce_evaluation_policy(_fake_eval_config(pinned_model="gemini-4-hydrogen"), require_pinned=True)


# ---------------------------------------------------------------------------
# F-125 – F-128 & Q#18: Four-pillar metrics, GT IR agreement & repeat spread
# ---------------------------------------------------------------------------


def test_f125_f128_q18_four_pillar_metrics_and_repeat_aggregation(tmp_path: Path) -> None:
    data_dir = _write_synthetic_dataset(tmp_path)
    rec = load_dataset(data_dir, split="test", allow_test=True, requested_ids=["T01"])[0]
    gt_ir = adapt_gt_annotation(json.loads(rec.annotation_path.read_text(encoding="utf-8")))

    # Identical IR with nav spaces instead of pipes matches cleanly (Q#18).
    assert text_similarity("Home | Features | Pricing", "Home Features Pricing") == pytest.approx(1.0)
    perfect = compute_ir_agreement(gt_ir, gt_ir)
    assert perfect.block_f1 == pytest.approx(1.0)
    assert perfect.type_accuracy == pytest.approx(1.0)
    assert perfect.parent_type_agreement == pytest.approx(1.0)
    assert perfect.text_edit_similarity == pytest.approx(1.0)
    assert perfect.position_mean_iou == pytest.approx(1.0)

    # Shifted and mistyped prediction degrades type accuracy and IoU.
    pred_ir = json.loads(json.dumps(gt_ir))
    for el in pred_ir["elements"]:
        if el["id"] == "cta_btn_1":
            el["type"] = "text"
            el["label"] = "Start"
            el["bbox"] = [0.54, 0.53, 0.20, 0.07]
    partial = compute_ir_agreement(pred_ir, gt_ir)
    assert 0.5 < partial.type_accuracy < 1.0
    assert partial.text_edit_similarity < 1.0
    assert partial.position_mean_iou < 1.0

    # Aggregate across 3 repeated runs -> checks mean/std spread and all 4 pillars.
    valid_json = json.dumps({"elements": _synthetic_elements()})
    reg = ProviderRegistry.default()
    reg.register("fake_vision", FakeProvider(provider_name="fake_vision", default_text=valid_json))
    cfg = _fake_eval_config(["gemini-4-hydrogen"], pinned_model="gemini-4-hydrogen")
    summary = run_batch(
        data_dir=data_dir,
        output_dir=tmp_path / "batch_metrics",
        split="test",
        requested_ids=["T01"],
        variants=("proposed",),
        repeats=3,
        config=cfg,
        registry=reg,
        validator=_FastValidator(),
        ocr=StubOCRStage(),
        lighthouse_auditor=_FakeLighthouse(0.95),
    )
    overall = summary["aggregated"]["variants"]["proposed"]["overall"]
    assert overall["total_runs"] == 3
    assert overall["pillar1_visual"]["block_f1"]["mean"] == pytest.approx(1.0)
    assert overall["pillar2_engineering"]["compile_success_rate"] == pytest.approx(1.0)
    assert overall["pillar3_accessibility"]["pages_with_violation_share"] == pytest.approx(0.0)
    assert overall["pillar3_accessibility"]["lighthouse_score"]["mean"] == pytest.approx(0.95)
    assert overall["pillar3_accessibility"]["independent_auditor"] == "lighthouse"
    assert overall["pillar4_efficiency"]["semantic_calls_used"]["mean"] == pytest.approx(1.0)
    assert overall["pillar4_efficiency"]["total_tokens"]["mean"] == pytest.approx(30.0)


# ---------------------------------------------------------------------------
# F-124, F-133, F-115: Resumable batch, pinned-429 immediate halt & resume
# ---------------------------------------------------------------------------


def test_f124_f133_batch_continues_on_sketch_error_but_halts_on_pinned_429_and_resumes(
    tmp_path: Path,
) -> None:
    data_dir = _write_synthetic_dataset(tmp_path)
    valid_json = json.dumps({"elements": _synthetic_elements()})

    # 1. Normal per-sketch failure (e.g. invalid IR exhausting re-prompts on T01) must NOT stop T02.
    invalid_only = json.dumps(
        {
            "elements": [
                {"id": "root", "type": "page", "bbox": [0, 0, 1, 1], "parent_id": None},
                {"id": "x1", "type": "button", "bbox": [0.1, 0.1, 0.5, 0.2], "parent_id": "root", "label": "A"},
                {"id": "x2", "type": "heading", "bbox": [0.1, 0.1, 0.5, 0.2], "parent_id": "root", "label": "B"},
            ]
        }
    )
    call_counter = 0

    def err_then_ok_responder(_req: VisionRequest, _model: ModelConfig) -> str:
        nonlocal call_counter
        call_counter += 1
        if call_counter <= 3:  # T01 exhausts initial + 2 re-prompts
            return invalid_only
        return valid_json

    reg_err = ProviderRegistry.default()
    reg_err.register(
        "fake_vision", FakeProvider(provider_name="fake_vision", responder=err_then_ok_responder)
    )
    cfg = _fake_eval_config(pinned_model="gemini-4-hydrogen")
    summary_err = run_batch(
        data_dir=data_dir,
        output_dir=tmp_path / "batch_continue",
        split="test",
        variants=("proposed",),
        repeats=1,
        config=cfg,
        registry=reg_err,
        validator=_FastValidator(),
        ocr=StubOCRStage(),
        run_lighthouse=False,
    )
    overall_err = summary_err["aggregated"]["variants"]["proposed"]["overall"]
    assert overall_err["total_runs"] == 2
    assert overall_err["error_runs"] == 1
    assert overall_err["ok_runs"] == 1

    # 2. Pinned model hitting 429 on T02 MUST halt immediately (zero fallback), then resume cleanly!
    out_halt = tmp_path / "batch_halt_resume"
    seen_models_run1: list[str] = []

    def halt_responder(_req: VisionRequest, model: ModelConfig) -> str | Exception:
        seen_models_run1.append(model.model_id)
        if len(seen_models_run1) == 1:
            return valid_json  # T01 rep_1 succeeds on gemini-4-hydrogen
        return RateLimitError(
            "Quota exceeded",
            provider="fake_vision",
            model_id=model.model_id,
            status_code=429,
        )

    reg_halt = ProviderRegistry.default()
    reg_halt.register("fake_vision", FakeProvider(provider_name="fake_vision", responder=halt_responder))

    with pytest.raises(BatchHaltedOnPinnedModelError) as exc_info:
        run_batch(
            data_dir=data_dir,
            output_dir=out_halt,
            split="test",
            variants=("proposed",),
            repeats=1,
            config=cfg,
            registry=reg_halt,
            validator=_FastValidator(),
            ocr=StubOCRStage(),
            lighthouse_auditor=_FakeLighthouse(),
        )

    halt_err = exc_info.value
    assert halt_err.model_id == "gemini-4-hydrogen"
    assert halt_err.completed_runs == 1
    assert halt_err.total_runs == 2
    assert "gemini-4-hydrogen" in str(halt_err)
    assert "--resume" in halt_err.resume_command
    assert seen_models_run1 == ["gemini-4-hydrogen", "gemini-4-hydrogen"]  # zero fallback calls
    assert (out_halt / "proposed" / "T01" / "rep_1" / "_completed.flag").is_file()
    assert (out_halt / "reproducibility.json").is_file()

    # Resume after quota reset: T01 must NOT be called again; only T02 runs!
    seen_models_run2: list[str] = []

    def resume_responder(_req: VisionRequest, model: ModelConfig) -> str:
        seen_models_run2.append(model.model_id)
        return valid_json

    reg_res = ProviderRegistry.default()
    reg_res.register("fake_vision", FakeProvider(provider_name="fake_vision", responder=resume_responder))
    resumed_summary = run_batch(
        data_dir=data_dir,
        output_dir=out_halt,
        split="test",
        variants=("proposed",),
        repeats=1,
        resume=True,
        config=cfg,
        registry=reg_res,
        validator=_FastValidator(),
        ocr=StubOCRStage(),
        lighthouse_auditor=_FakeLighthouse(),
    )
    assert seen_models_run2 == ["gemini-4-hydrogen"]  # only T02 called!
    assert resumed_summary["aggregated"]["total_runs"] == 2
    repro = ReproducibilityRecord.model_validate(resumed_summary["reproducibility"])
    assert repro.pinned_model == "gemini-4-hydrogen"
    assert repro.models_actually_used == ["gemini-4-hydrogen"]
    assert repro.independent_auditor == "lighthouse"
    assert len(repro.prompt_version) == 12


# ---------------------------------------------------------------------------
# F-129 & F-130: Single-prompt baseline & component-removal ablations
# ---------------------------------------------------------------------------


def test_f129_f130_baseline_and_ablations_produce_distinct_variant_rows(tmp_path: Path) -> None:
    data_dir = _write_synthetic_dataset(tmp_path)
    valid_json = json.dumps({"elements": _synthetic_elements()})
    baseline_tsx = """```tsx
export default function GeneratedWireframe() {
  return <main className="p-4"><h1>Baseline</h1></main>;
}
```"""

    def variant_responder(req: VisionRequest, _model: ModelConfig) -> str:
        if "Convert the attached hand-drawn website wireframe directly" in req.prompt:
            return baseline_tsx
        return valid_json

    reg = ProviderRegistry.default()
    reg.register(
        "fake_vision", FakeProvider(provider_name="fake_vision", responder=variant_responder)
    )
    cfg = _fake_eval_config(pinned_model="gemini-4-hydrogen")

    # Direct baseline unit call check
    base_res = run_baseline(
        SYNTHETIC_SKETCH_PATH.read_bytes(),
        cfg,
        registry=reg,
        validator=_FastValidator(),
    )
    assert base_res.ir is None
    assert "export default function GeneratedWireframe()" in base_res.tsx_code

    # Multi-variant batch: proposed + baseline + ablations
    summary = run_batch(
        data_dir=data_dir,
        output_dir=tmp_path / "batch_variants",
        split="test",
        requested_ids=["T01"],
        variants=(
            "proposed",
            "baseline",
            "ablation_no_ocr",
            "ablation_no_a11y",
            "ablation_no_repair",
        ),
        repeats=1,
        config=cfg,
        registry=reg,
        validator=_FastValidator(),
        ocr=StubOCRStage(),
        lighthouse_auditor=_FakeLighthouse(0.98),
    )

    variants = summary["aggregated"]["variants"]
    assert set(variants) == {
        "proposed",
        "baseline",
        "ablation_no_ocr",
        "ablation_no_a11y",
        "ablation_no_repair",
    }
    assert variants["proposed"]["overall"]["pillar3_accessibility"]["pages_with_violation_share"] == pytest.approx(0.0)
    # ablation_no_a11y removes P3 rules -> missing alt on <img> triggers axe + Lighthouse penalty
    assert variants["ablation_no_a11y"]["overall"]["pillar3_accessibility"]["pages_with_violation_share"] == pytest.approx(1.0)
    assert variants["baseline"]["overall"]["pillar1_visual"]["block_f1"]["n"] == 0


# ---------------------------------------------------------------------------
# F-123: Dev-set calibration sweep + dev-only enforcement
# ---------------------------------------------------------------------------


def test_f123_f122_calibration_sweep_enforces_dev_split_and_writes_plots(tmp_path: Path) -> None:
    data_dir = _write_synthetic_dataset(tmp_path)

    with pytest.raises(SplitViolationError, match="T01"):
        run_calibration_sweep(
            data_dir=data_dir,
            output_dir=tmp_path / "cal_bad",
            requested_ids=["T01"],
        )

    # Seed a cached dev defect_report.json so Q#9/Q#10 sweep runs over real report payloads.
    dev_batch = tmp_path / "dev_batch"
    rep_dir = dev_batch / "proposed" / "D01" / "rep_1"
    rep_dir.mkdir(parents=True)
    (rep_dir / "defect_report.json").write_text(
        json.dumps(
            {
                "passed": True,
                "compile_ok": True,
                "axe_score": 0.0,
                "mean_iou": 0.42,
                "clip_score": 0.84,
                "ssim_score": 0.61,
            }
        ),
        encoding="utf-8",
    )

    applied_cfg_path = tmp_path / "cal_applied.json"
    cal = run_calibration_sweep(
        data_dir=data_dir,
        output_dir=tmp_path / "cal_out",
        dev_batch_dir=dev_batch,
        apply_config_path=applied_cfg_path,
    )
    assert cal["dev_sketches"] == ["D01", "D02"]
    assert Path(cal["plots"]["q2"]).is_file()
    assert Path(cal["plots"]["q10"]).is_file()
    assert Path(cal["recommended_config_path"]).is_file()
    assert applied_cfg_path.is_file()
    assert Path(cal["report_md"]).is_file()


# ---------------------------------------------------------------------------
# F-131 & F-132: Report-ready figures, CSV/LaTeX export & interactive review
# ---------------------------------------------------------------------------


def test_f131_f132_report_bundle_and_interactive_review_log(tmp_path: Path) -> None:
    data_dir = _write_synthetic_dataset(tmp_path)
    valid_json = json.dumps({"elements": _synthetic_elements()})
    reg = ProviderRegistry.default()
    reg.register("fake_vision", FakeProvider(provider_name="fake_vision", default_text=valid_json))
    cfg = _fake_eval_config(pinned_model="gemini-4-hydrogen")

    batch_dir = tmp_path / "batch_rep"
    run_batch(
        data_dir=data_dir,
        output_dir=batch_dir,
        split="test",
        variants=("proposed",),
        repeats=2,
        config=cfg,
        registry=reg,
        validator=_FastValidator(),
        ocr=StubOCRStage(),
        lighthouse_auditor=_FakeLighthouse(0.95),
    )

    bundle = generate_report_bundle(batch_dir, dpi=120)
    assert Path(bundle["tables"]["per_sketch_csv"]).is_file()
    assert Path(bundle["tables"]["summary_csv"]).is_file()
    summary_tex = Path(bundle["tables"]["summary_tex"]).read_text(encoding="utf-8")
    per_sketch_tex = Path(bundle["tables"]["per_sketch_tex"]).read_text(encoding="utf-8")
    assert r"\begin{tabular}" in summary_tex
    assert r"\begin{tabular}" in per_sketch_tex
    assert escape_latex("ablation_no_ocr") == r"ablation\_no\_ocr"
    assert set(bundle["examples"]) == {"best", "typical", "failure"}
    assert Path(bundle["examples"]["best"]["figure"]).is_file()

    # Interactive review CLI logic (F-132)
    answers = iter(["Layout looks great | minor gap", "5", "Needs tighter nav", "4"])
    log_path = tmp_path / "reviews" / "review_log.md"
    rev = run_interactive_review(
        [
            {"sketch_id": "T01", "paths": [bundle["examples"]["best"]["figure"]], "question": "Looks right?"},
            {"sketch_id": "T02", "paths": [bundle["examples"]["typical"]["figure"]], "question": "Looks right?"},
        ],
        phase="P12",
        log_path=log_path,
        input_fn=lambda _prompt: next(answers),
        print_fn=lambda _msg: None,
    )
    assert rev["rating_summary"]["count"] == 2
    assert rev["rating_summary"]["mean"] == pytest.approx(4.5)
    assert "Single rater" in rev["rating_summary"]["limitation"]
    log_text = log_path.read_text(encoding="utf-8")
    assert "| P12 | T01 |" in log_text
    assert "[Rating: 5/5]" in log_text
    assert r"\|" in log_text  # pipe escaped cleanly

    empty_agg = aggregate_ratings([ReviewEntry(sketch_id="T01", question="Q", answer="OK", rating=None)])
    assert empty_agg["count"] == 0


# ---------------------------------------------------------------------------
# F-127: Lighthouse parser & local binary detection
# ---------------------------------------------------------------------------


def test_f127_lighthouse_parser_and_local_tooling_present() -> None:
    sample_lh = json.dumps(
        {
            "categories": {
                "accessibility": {
                    "score": 0.92,
                    "auditRefs": [{"id": "color-contrast"}, {"id": "image-alt"}],
                }
            },
            "audits": {
                "color-contrast": {
                    "title": "Background and foreground colors have sufficient contrast",
                    "score": 1,
                    "scoreDisplayMode": "binary",
                },
                "image-alt": {
                    "title": "Image elements have [alt] attributes",
                    "score": 0,
                    "scoreDisplayMode": "binary",
                    "description": "Informative elements should aim for short alt text.",
                },
            },
        }
    )
    parsed = parse_lighthouse_json(sample_lh)
    assert parsed.available is True
    assert parsed.accessibility_score == pytest.approx(0.92)
    assert [a["id"] for a in parsed.failed_audits] == ["image-alt"]

    assert LIGHTHOUSE_CLI_JS.is_file()
    assert find_local_chromium(AppConfig()) is not None


def test_batch_cli_resume_and_timeout_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import wireframe_to_code.evaluation.batch as batch_mod

    assert AppConfig().provider_chain.request_timeout_seconds == pytest.approx(120.0)

    data_dir = _write_synthetic_dataset(tmp_path)
    reg = ProviderRegistry.default()
    reg.register(
        "fake_vision",
        FakeProvider(
            provider_name="fake_vision",
            responder=lambda _req, model: RateLimitError(
                "Quota exceeded",
                provider="fake_vision",
                model_id=model.model_id,
                status_code=429,
            ),
        ),
    )
    cfg = _fake_eval_config(pinned_model="gemini-4-hydrogen")
    with pytest.raises(BatchHaltedOnPinnedModelError) as exc_info:
        run_batch(
            data_dir=data_dir,
            output_dir=tmp_path / "halt_cli",
            split="dev",
            variants=("proposed",),
            repeats=1,
            config=cfg,
            registry=reg,
            validator=_FastValidator(),
            ocr=StubOCRStage(),
            run_lighthouse=False,
        )
    cmd = exc_info.value.resume_command
    assert "--variants proposed" in cmd
    assert "--skip-lighthouse" in cmd
    assert "--resume" in cmd

    captured: dict[str, Any] = {}

    def _fake_run_batch(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"aggregated": {"total_runs": 0}, "output_dir": str(kwargs["output_dir"])}

    monkeypatch.setattr(batch_mod, "run_batch", _fake_run_batch)
    rc = batch_mod.main(
        [
            "--split",
            "dev",
            "--variants",
            "proposed",
            "--repeats",
            "1",
            "--pinned-model",
            "gemini-4-hydrogen",
            "--skip-lighthouse",
            "--request-timeout",
            "75.0",
            "--resume",
            "--output-dir",
            str(tmp_path / "cli_out"),
        ]
    )
    assert rc == 0
    assert captured["resume"] is True
    assert captured["run_lighthouse"] is False
    assert captured["variants"] == ["proposed"]
    assert captured["config"].provider_chain.request_timeout_seconds == pytest.approx(75.0)
