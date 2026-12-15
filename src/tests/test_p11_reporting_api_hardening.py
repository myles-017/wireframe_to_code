"""P11 reporting, FastAPI service, budget enforcement, warm runtime, and pinning tests (offline only)."""

from __future__ import annotations

import base64
import copy
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from wireframe_to_code.api import ErrorDetail, GenerateSketchRequest, HealthResponse, create_app
from wireframe_to_code.config import AppConfig, BudgetConfig, ModelCapabilities, ModelConfig
from wireframe_to_code.ir.models import IR
from wireframe_to_code.ocr.engines import OCRChannelStage
from wireframe_to_code.ocr.models import OCRBox
from wireframe_to_code.pipeline.contracts import (
    EmittedComponent,
    IRValidationResult,
    PipelineResult,
    PreprocessedImage,
    ValidationReport,
    WCAGCoverage,
)
from wireframe_to_code.pipeline.orchestrator import IRSchemaExhaustedError, Pipeline
from wireframe_to_code.pipeline.stubs import StubValidatorStage
from wireframe_to_code.providers.base import (
    PinnedModelUnavailableError,
    ProviderTimeoutError,
    RateLimitError,
    VisionRequest,
)
from wireframe_to_code.providers.chain import (
    HARD_MAX_SEMANTIC_CALLS,
    BudgetExceededError,
    CallBudgetTracker,
    ModelChainClient,
)
from wireframe_to_code.providers.fake import FakeProvider
from wireframe_to_code.providers.registry import ProviderRegistry
from wireframe_to_code.validation.renderer import PlaywrightRenderer
from wireframe_to_code.validation.stage import ValidationStage, validate
from wireframe_to_code.validation.wcag import (
    WCAG_AUTOMATED_CRITERIA,
    WCAG_MANUAL_REVIEW_CRITERIA,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SYNTHETIC_IR_PATH = FIXTURES_DIR / "ir" / "synthetic_landing.json"
SYNTHETIC_SKETCH_PATH = FIXTURES_DIR / "sketches" / "synthetic_landing.png"


class _FakeClock:
    def __init__(self, initial: float = 1000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _NoopOCR:
    name = "fake_ocr"

    def __init__(self, boxes: list[OCRBox] | None = None) -> None:
        self.boxes = boxes or []

    def recognize(self, image: Any, config: AppConfig) -> list[OCRBox]:
        return list(self.boxes)


class _StubClipScorer:
    def __init__(self, score: float = 0.90) -> None:
        self.score = score

    def similarity(
        self, wireframe_img: Image.Image, sketch_img: Image.Image, config: AppConfig
    ) -> float:
        return self.score


class _OfflineValidator:
    """Fast deterministic validator without Vite/Playwright for orchestrator/API unit tests."""

    def __init__(
        self,
        *,
        pass_elements: bool = True,
        low_iou_id: str | None = None,
        base_score: float = 0.88,
        low_score: float = 0.15,
    ) -> None:
        self.pass_elements = pass_elements
        self.low_iou_id = low_iou_id
        self.base_score = base_score
        self.low_score = low_score
        self.calls = 0

    def run(
        self,
        component: EmittedComponent,
        ir: dict[str, Any],
        image: PreprocessedImage,
        config: AppConfig,
    ) -> ValidationReport:
        self.calls += 1
        els = [e for e in (ir.get("elements") or []) if isinstance(e, dict)]
        iou_table: dict[str, float] = {}
        non_page: list[float] = []
        for el in els:
            eid = str(el["id"])
            if el.get("type") == "page":
                iou_table[eid] = 1.0
                continue
            if self.low_iou_id == eid:
                score = self.low_score
            elif not self.pass_elements:
                score = 0.25
            else:
                score = self.base_score
            iou_table[eid] = score
            non_page.append(score)

        mean_iou = round(sum(non_page) / len(non_page), 4) if non_page else 1.0
        passed = bool(self.pass_elements and mean_iou >= config.validation.min_iou)
        residuals = [] if passed else [f"mean_iou={mean_iou:.4f} < min_iou={config.validation.min_iou:.4f}"]
        return ValidationReport(
            passed=passed,
            compile_ok=True,
            axe_violations=[],
            axe_score=0.0,
            dom_node_count=max(4, len(els) * 2),
            iou_table=iou_table,
            mean_iou=mean_iou,
            dom_similarity=1.0,
            clip_score=0.90,
            ssim_score=0.72,
            check_results={
                "compile": True,
                "accessibility": True,
                "structure": passed,
                "visual": True,
            },
            residual_issues=residuals,
        )


def _load_valid_elements() -> list[dict[str, Any]]:
    raw = json.loads(SYNTHETIC_IR_PATH.read_text(encoding="utf-8"))
    ir = IR.model_validate(raw).model_dump(mode="json")
    els: list[dict[str, Any]] = []
    for el in ir["elements"]:
        cleaned = {k: v for k, v in el.items() if k not in ("uncertain", "ocr_confidence")}
        if cleaned["id"] == "hero_img_1":
            cleaned["functional_tag"] = "decorative"
        els.append(cleaned)
    return els


def _invalid_overlap_elements() -> list[dict[str, Any]]:
    return [
        {
            "id": "root",
            "type": "page",
            "bbox": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
            "parent_id": None,
            "label": None,
            "functional_tag": "page_root",
        },
        {
            "id": "b1",
            "type": "button",
            "bbox": {"x": 0.10, "y": 0.20, "w": 0.40, "h": 0.15},
            "parent_id": "root",
            "label": "Alpha",
            "functional_tag": "primary_action",
        },
        {
            "id": "b2",
            "type": "heading",
            "bbox": {"x": 0.10, "y": 0.20, "w": 0.40, "h": 0.15},
            "parent_id": "root",
            "label": "Beta",
            "functional_tag": "page_title",
        },
    ]


def _make_chain_config(
    model_ids: list[str],
    *,
    pinned_model: str | None = None,
    provider_name: str = "fake_vision",
) -> AppConfig:
    return AppConfig().with_overrides(
        {
            "provider_chain": {
                "pinned_model": pinned_model,
                "models": [
                    ModelConfig(
                        model_id=mid,
                        provider=provider_name,
                        capabilities=ModelCapabilities(
                            supports_image=True,
                            supports_json_mode=True,
                            supports_json_schema=True,
                        ),
                    ).model_dump()
                    for mid in model_ids
                ],
            }
        }
    )


# ---------------------------------------------------------------------------
# F-004 & F-103: Final result package & WCAG 2.1 A/AA coverage statement
# ---------------------------------------------------------------------------


def test_f004_f103_accepted_and_fallback_results_include_source_uncertain_residuals_and_wcag() -> None:
    valid_json = json.dumps({"elements": _load_valid_elements()})
    from wireframe_to_code.ir.models import BBox

    ocr_boxes = [
        OCRBox(text="Home | Features | Pricing", bbox=BBox(x=0.46, y=0.07, w=0.45, h=0.06), confidence=0.95),
        OCRBox(text="Synthetic Landing", bbox=BBox(x=0.53, y=0.23, w=0.38, h=0.08), confidence=0.95),
        OCRBox(text="Short synthetic copy block", bbox=BBox(x=0.53, y=0.36, w=0.38, h=0.10), confidence=0.95),
        OCRBox(text="Get Strtd", bbox=BBox(x=0.52, y=0.52, w=0.20, h=0.08), confidence=0.25),
    ]
    cfg = _make_chain_config(["gemini-4-hydrogen"]).with_overrides(
        {"ocr_fusion": {"default_llm_confidence": 0.40}}
    )

    # 1. Accepted path
    reg_ok = ProviderRegistry.default()
    reg_ok.register("fake_vision", FakeProvider(provider_name="fake_vision", default_text=valid_json))
    pipe_ok = Pipeline(
        config=cfg,
        registry=reg_ok,
        ocr=OCRChannelStage(primary=_NoopOCR(ocr_boxes)),
        validator=_OfflineValidator(pass_elements=True),
    )
    accepted = pipe_ok.run(SYNTHETIC_SKETCH_PATH)

    assert accepted.outcome == "accepted"
    assert "GeneratedWireframe" in accepted.tsx_code
    assert accepted.validation_report.passed is True
    assert accepted.validation_report.residual_issues == []
    assert accepted.validation_report.uncertain_labels == ["cta_btn_1: Get Started"]
    assert accepted.validation_report.wcag_coverage.standard == "WCAG 2.1 A/AA"
    assert accepted.validation_report.wcag_coverage.automated_criteria == list(WCAG_AUTOMATED_CRITERIA)
    assert accepted.validation_report.wcag_coverage.manual_review_criteria == list(
        WCAG_MANUAL_REVIEW_CRITERIA
    )
    assert any("1.4.3" in item for item in accepted.validation_report.wcag_coverage.automated_criteria)
    assert any("2.1.1" in item for item in accepted.validation_report.wcag_coverage.manual_review_criteria)

    # 2. Fallback path (validation fails + LLM patch deletes root so it is rejected)
    bad_patch = json.dumps({"operations": [{"op": "remove", "element_id": "page_1"}]})
    responses = [valid_json, bad_patch]
    idx = 0

    def fallback_responder(_req: VisionRequest, _model: ModelConfig) -> str:
        nonlocal idx
        out = responses[min(idx, len(responses) - 1)]
        idx += 1
        return out

    reg_fb = ProviderRegistry.default()
    reg_fb.register(
        "fake_vision", FakeProvider(provider_name="fake_vision", responder=fallback_responder)
    )
    pipe_fb = Pipeline(
        config=cfg,
        registry=reg_fb,
        ocr=OCRChannelStage(primary=_NoopOCR(ocr_boxes)),
        validator=_OfflineValidator(pass_elements=False),
    )
    fallback = pipe_fb.run(SYNTHETIC_SKETCH_PATH)

    assert fallback.outcome == "fallback"
    assert "GeneratedWireframe" in fallback.tsx_code
    assert fallback.validation_report.passed is False
    assert len(fallback.validation_report.residual_issues) >= 1
    assert fallback.validation_report.uncertain_labels == ["cta_btn_1: Get Started"]
    assert len(fallback.validation_report.wcag_coverage.automated_criteria) >= 5
    assert len(fallback.validation_report.wcag_coverage.manual_review_criteria) >= 5


def test_f103_compile_failure_report_still_includes_wcag_coverage() -> None:
    class _FailCompiler:
        def compile(self, tsx_code: str, config: AppConfig):
            from wireframe_to_code.validation.models import CompileResult

            return CompileResult(ok=False, diagnostics=["Candidate.tsx(1,1): error TS2322"])

    raw_ir = json.loads(SYNTHETIC_IR_PATH.read_text(encoding="utf-8"))
    pre = PreprocessedImage(
        image_bytes=SYNTHETIC_SKETCH_PATH.read_bytes(),
        mime_type="image/png",
        width=100,
        height=100,
        original_aspect_ratio=1.0,
    )
    report = validate(
        EmittedComponent(tsx_code="broken"),
        raw_ir,
        pre,
        AppConfig(),
        compiler=_FailCompiler(),
    )
    assert report.compile_ok is False
    assert isinstance(report.wcag_coverage, WCAGCoverage)
    assert len(report.wcag_coverage.automated_criteria) == len(WCAG_AUTOMATED_CRITERIA)
    assert len(report.wcag_coverage.manual_review_criteria) == len(WCAG_MANUAL_REVIEW_CRITERIA)


# ---------------------------------------------------------------------------
# F-102 & F-115: Per-stage timings, token counts & per-call model attribution
# ---------------------------------------------------------------------------


def test_f102_f115_per_stage_timings_tokens_and_model_attribution_in_report() -> None:
    invalid_json = json.dumps({"elements": _invalid_overlap_elements()})
    valid_els = _load_valid_elements()
    for el in valid_els:
        if el["id"] == "hero_img_1":
            el["bbox"] = {"x": 0.04, "y": 0.22, "w": 0.14, "h": 0.14}
    valid_json_low_iou = json.dumps({"elements": valid_els})
    repair_patch = json.dumps(
        {
            "operations": [
                {
                    "op": "update",
                    "element_id": "hero_img_1",
                    "bbox": {"x": 0.04, "y": 0.22, "w": 0.44, "h": 0.40},
                }
            ]
        }
    )

    call_step = 0

    def responder(_req: VisionRequest, model: ModelConfig) -> str | Exception:
        nonlocal call_step
        call_step += 1
        # Call 1: m1 hits 429 -> fails over to m2 (returns invalid IR)
        if call_step == 1:
            return RateLimitError("429 on m1", provider="fake_vision", model_id=model.model_id, status_code=429)
        if call_step == 2:
            return invalid_json
        # Call 3: re-prompt on m2 returns valid IR with low-IoU hero_img_1
        if call_step == 3:
            return valid_json_low_iou
        # Call 4: repair on m2 fixes hero_img_1 bbox
        return repair_patch

    reg = ProviderRegistry.default()
    reg.register("fake_vision", FakeProvider(provider_name="fake_vision", responder=responder))
    cfg = _make_chain_config(["gemini-4-hydrogen", "gemini-3.8-flash"], pinned_model=None)
    shared_client = ModelChainClient(cfg.provider_chain, registry=reg, clock=_FakeClock())

    pipe = Pipeline(
        config=cfg,
        registry=reg,
        model_client=shared_client,
        ocr=OCRChannelStage(primary=_NoopOCR()),
        validator=_OfflineValidator(pass_elements=True, low_iou_id=None),
    )

    # Override validator so initial hero_img_1 (w=0.14) fails IoU (<0.50) and patched (w=0.44) passes.
    class _BboxAwareValidator(_OfflineValidator):
        def run(self, component, ir, image, c):
            els = {e["id"]: e for e in ir.get("elements", [])}
            w = els["hero_img_1"]["bbox"]["w"] if isinstance(els["hero_img_1"]["bbox"], dict) else els["hero_img_1"]["bbox"][2]
            if w < 0.30:
                self.low_iou_id = "hero_img_1"
                self.base_score = 0.052
                self.low_score = 0.0
            else:
                self.low_iou_id = None
                self.base_score = 0.85
            return super().run(component, ir, image, c)

    pipe.validator = _BboxAwareValidator()
    pipe.repairer.validator = pipe.validator  # type: ignore[attr-defined]

    result = pipe.run(SYNTHETIC_SKETCH_PATH)
    rep = result.validation_report

    assert result.outcome == "accepted"
    assert result.semantic_calls_used == 3  # 1 initial + 1 schema_reprompt + 1 repair_patch
    assert rep.pinned_model is None
    assert rep.total_duration_ms is not None and rep.total_duration_ms > 0.0

    stage_names = [s.stage for s in rep.stage_timings]
    for expected_stage in (
        "preprocess",
        "perception_parallel",
        "ir_builder",
        "ir_validator",
        "ground_reprompt",
        "layout_planner",
        "a11y",
        "emitter",
        "validator",
        "repair",
    ):
        assert expected_stage in stage_names
    for trace in rep.stage_timings:
        assert trace.duration_ms >= 0.0

    perc = next(s for s in rep.stage_timings if s.stage == "perception_parallel")
    assert "ground_duration_ms" in perc.details
    assert "ocr_duration_ms" in perc.details
    assert perc.input_tokens == 10 and perc.output_tokens == 20 and perc.total_tokens == 30

    reprompt = next(s for s in rep.stage_timings if s.stage == "ground_reprompt")
    assert reprompt.total_tokens == 30

    repair_trace = next(s for s in rep.stage_timings if s.stage == "repair")
    assert repair_trace.total_tokens == 30

    assert rep.token_usage.input_tokens == 30
    assert rep.token_usage.output_tokens == 60
    assert rep.token_usage.total_tokens == 90

    assert len(rep.model_calls) == 3
    assert [m.purpose for m in rep.model_calls] == ["initial", "schema_reprompt", "repair_patch"]
    assert rep.model_calls[0].serving_model_id == "gemini-3.8-flash"
    assert rep.model_calls[0].failover_count == 1
    assert rep.model_calls[1].serving_model_id == "gemini-3.8-flash"
    assert rep.model_calls[1].failover_count == 0
    assert all(m.pinned is False and m.latency_ms >= 0.0 for m in rep.model_calls)


# ---------------------------------------------------------------------------
# F-115: Single-model pinning (zero fallback, explicit error, multi-call cases)
# ---------------------------------------------------------------------------


def test_f115_pinned_model_success_records_pinned_attribution() -> None:
    valid_json = json.dumps({"elements": _load_valid_elements()})
    called_models: list[str] = []

    def responder(_req: VisionRequest, model: ModelConfig) -> str:
        called_models.append(model.model_id)
        return valid_json

    reg = ProviderRegistry.default()
    reg.register("fake_vision", FakeProvider(provider_name="fake_vision", responder=responder))
    cfg = _make_chain_config(
        ["gemini-4-hydrogen", "gemini-3.8-flash", "google/gemma-4-31b-it:free"],
        pinned_model="gemini-4-hydrogen",
    )
    pipe = Pipeline(
        config=cfg,
        registry=reg,
        ocr=OCRChannelStage(primary=_NoopOCR()),
        validator=_OfflineValidator(pass_elements=True),
    )

    result = pipe.run(SYNTHETIC_SKETCH_PATH)
    assert called_models == ["gemini-4-hydrogen"]
    assert result.validation_report.pinned_model == "gemini-4-hydrogen"
    assert len(result.validation_report.model_calls) == 1
    assert result.validation_report.model_calls[0].serving_model_id == "gemini-4-hydrogen"
    assert result.validation_report.model_calls[0].failover_count == 0
    assert result.validation_report.model_calls[0].pinned is True


@pytest.mark.parametrize("failure_kind", ["429", "5xx", "timeout", "404"])
def test_f115_pinned_model_never_falls_back_and_raises_explicit_error(failure_kind: str) -> None:
    called_models: list[str] = []

    def responder(_req: VisionRequest, model: ModelConfig) -> str | Exception:
        called_models.append(model.model_id)
        if model.model_id == "gemini-4-hydrogen":
            if failure_kind == "429":
                return RateLimitError("Quota exceeded", provider="fake_vision", model_id=model.model_id, status_code=429)
            if failure_kind == "timeout":
                return ProviderTimeoutError("Timed out", provider="fake_vision", model_id=model.model_id)
            from wireframe_to_code.providers.fake import _FAILURE_FACTORIES

            return _FAILURE_FACTORIES[failure_kind]("fake_vision", model.model_id)
        return json.dumps({"elements": _load_valid_elements()})

    reg = ProviderRegistry.default()
    reg.register("fake_vision", FakeProvider(provider_name="fake_vision", responder=responder))
    cfg = _make_chain_config(
        ["gemini-4-hydrogen", "gemini-3.8-flash", "google/gemma-4-31b-it:free"],
        pinned_model="gemini-4-hydrogen",
    )
    pipe = Pipeline(
        config=cfg,
        registry=reg,
        ocr=OCRChannelStage(primary=_NoopOCR()),
        validator=_OfflineValidator(pass_elements=True),
    )

    with pytest.raises(PinnedModelUnavailableError) as exc_info:
        pipe.run(SYNTHETIC_SKETCH_PATH)

    err = exc_info.value
    assert err.model_id == "gemini-4-hydrogen"
    assert called_models == ["gemini-4-hydrogen"]
    assert "gemini-4-hydrogen" in str(err)
    assert "fallback is disabled" in str(err).lower()
    assert "retry later" in str(err).lower()


@pytest.mark.parametrize("second_failure", ["429", "timeout"])
def test_f115_pinned_model_first_call_succeeds_second_call_reprompt_fails_with_zero_fallback(
    second_failure: str,
) -> None:
    invalid_json = json.dumps({"elements": _invalid_overlap_elements()})
    called_models: list[str] = []

    def responder(_req: VisionRequest, model: ModelConfig) -> str | Exception:
        called_models.append(model.model_id)
        if len(called_models) == 1:
            return invalid_json  # 1st call (initial grounding) succeeds on pinned model
        if second_failure == "429":
            return RateLimitError("429 on 2nd call", provider="fake_vision", model_id=model.model_id, status_code=429)
        return ProviderTimeoutError("Timeout on 2nd call", provider="fake_vision", model_id=model.model_id)

    reg = ProviderRegistry.default()
    reg.register("fake_vision", FakeProvider(provider_name="fake_vision", responder=responder))
    cfg = _make_chain_config(
        ["gemini-4-hydrogen", "gemini-3.8-flash", "google/gemma-4-31b-it:free"],
        pinned_model="gemini-4-hydrogen",
    )
    pipe = Pipeline(
        config=cfg,
        registry=reg,
        ocr=OCRChannelStage(primary=_NoopOCR()),
        validator=_OfflineValidator(pass_elements=True),
    )

    with pytest.raises(PinnedModelUnavailableError) as exc_info:
        pipe.run(SYNTHETIC_SKETCH_PATH)

    assert called_models == ["gemini-4-hydrogen", "gemini-4-hydrogen"]
    assert exc_info.value.model_id == "gemini-4-hydrogen"
    assert exc_info.value.failure_kind == ("rate_limit" if second_failure == "429" else "timeout")
    assert "gemini-4-hydrogen" in str(exc_info.value)


@pytest.mark.parametrize("second_failure", ["429", "timeout"])
def test_f115_pinned_model_first_call_succeeds_second_call_repair_fails_with_zero_fallback(
    second_failure: str,
) -> None:
    valid_json = json.dumps({"elements": _load_valid_elements()})
    called_models: list[str] = []

    def responder(_req: VisionRequest, model: ModelConfig) -> str | Exception:
        called_models.append(model.model_id)
        if len(called_models) == 1:
            return valid_json  # 1st call (initial grounding) succeeds on pinned model
        if second_failure == "429":
            return RateLimitError("429 on repair", provider="fake_vision", model_id=model.model_id, status_code=429)
        return ProviderTimeoutError("Timeout on repair", provider="fake_vision", model_id=model.model_id)

    reg = ProviderRegistry.default()
    reg.register("fake_vision", FakeProvider(provider_name="fake_vision", responder=responder))
    cfg = _make_chain_config(
        ["gemini-4-hydrogen", "gemini-3.8-flash", "google/gemma-4-31b-it:free"],
        pinned_model="gemini-4-hydrogen",
    )
    pipe = Pipeline(
        config=cfg,
        registry=reg,
        ocr=OCRChannelStage(primary=_NoopOCR()),
        validator=_OfflineValidator(pass_elements=False),
    )

    with pytest.raises(PinnedModelUnavailableError) as exc_info:
        pipe.run(SYNTHETIC_SKETCH_PATH)

    assert called_models == ["gemini-4-hydrogen", "gemini-4-hydrogen"]
    assert exc_info.value.model_id == "gemini-4-hydrogen"
    assert exc_info.value.failure_kind == ("rate_limit" if second_failure == "429" else "timeout")


@pytest.mark.parametrize("second_failure", ["429", "timeout"])
def test_f115_pinned_model_first_request_succeeds_second_request_fails_and_cooldown_raises(
    second_failure: str,
) -> None:
    valid_json = json.dumps({"elements": _load_valid_elements()})
    called_models: list[str] = []
    clock = _FakeClock(500.0)

    def responder(_req: VisionRequest, model: ModelConfig) -> str | Exception:
        called_models.append(model.model_id)
        if len(called_models) == 1:
            return valid_json
        if second_failure == "429":
            return RateLimitError("429 on 2nd request", provider="fake_vision", model_id=model.model_id, status_code=429)
        return ProviderTimeoutError("Timeout on 2nd request", provider="fake_vision", model_id=model.model_id)

    reg = ProviderRegistry.default()
    reg.register("fake_vision", FakeProvider(provider_name="fake_vision", responder=responder))
    cfg = _make_chain_config(
        ["gemini-4-hydrogen", "gemini-3.8-flash", "google/gemma-4-31b-it:free"],
        pinned_model="gemini-4-hydrogen",
    )
    shared_client = ModelChainClient(cfg.provider_chain, registry=reg, clock=clock)
    pipe = Pipeline(
        config=cfg,
        registry=reg,
        model_client=shared_client,
        ocr=OCRChannelStage(primary=_NoopOCR()),
        validator=_OfflineValidator(pass_elements=True),
    )

    # Request 1 succeeds on pinned model
    res1 = pipe.run(SYNTHETIC_SKETCH_PATH)
    assert res1.outcome == "accepted"
    assert called_models == ["gemini-4-hydrogen"]

    # Request 2 hits 429 / timeout on pinned model -> raises immediately without fallback
    with pytest.raises(PinnedModelUnavailableError) as exc_2:
        pipe.run(SYNTHETIC_SKETCH_PATH)
    assert exc_2.value.model_id == "gemini-4-hydrogen"
    assert exc_2.value.failure_kind == ("rate_limit" if second_failure == "429" else "timeout")
    assert called_models == ["gemini-4-hydrogen", "gemini-4-hydrogen"]

    # Request 3 while pinned model is in cooldown -> raises PinnedModelUnavailableError (cooldown) with 0 fallback calls
    clock.advance(5.0)
    with pytest.raises(PinnedModelUnavailableError) as exc_3:
        pipe.run(SYNTHETIC_SKETCH_PATH)
    assert exc_3.value.model_id == "gemini-4-hydrogen"
    assert exc_3.value.failure_kind == "cooldown"
    assert called_models == ["gemini-4-hydrogen", "gemini-4-hydrogen"]


# ---------------------------------------------------------------------------
# F-100: Hard semantic call-budget enforcement (<= 4 semantic calls)
# ---------------------------------------------------------------------------


def test_f100_budget_config_and_tracker_enforce_hard_cap_of_four() -> None:
    assert HARD_MAX_SEMANTIC_CALLS == 4

    with pytest.raises(ValidationError):
        BudgetConfig(max_initial_calls=2)
    with pytest.raises(ValidationError):
        BudgetConfig(max_schema_reprompts=3)
    with pytest.raises(ValidationError):
        BudgetConfig(max_repair_patches=2)

    tracker = CallBudgetTracker(BudgetConfig())
    tracker.consume("initial")
    tracker.consume("schema_reprompt")
    tracker.consume("schema_reprompt")
    tracker.consume("repair_patch")
    assert tracker.total_used == 4
    assert tracker.can_consume("initial") is False
    assert tracker.can_consume("schema_reprompt") is False
    assert tracker.can_consume("repair_patch") is False

    with pytest.raises(BudgetExceededError):
        tracker.consume("repair_patch")


def test_f100_worst_case_scenario_caps_at_four_semantic_calls_with_separate_failovers() -> None:
    invalid_json = json.dumps({"elements": _invalid_overlap_elements()})
    valid_json = json.dumps({"elements": _load_valid_elements()})
    bad_patch = json.dumps({"operations": [{"op": "remove", "element_id": "page_1"}]})

    semantic_calls = 0

    def responder(req: VisionRequest, model: ModelConfig) -> str | Exception:
        nonlocal semantic_calls
        if model.model_id == "m1":
            return RateLimitError("429 on m1", provider="fake_vision", model_id="m1", status_code=429)
        if model.model_id == "m2" and "JSON patch" in req.prompt:
            from wireframe_to_code.providers.base import ProviderServerError

            return ProviderServerError("503 on m2", provider="fake_vision", model_id="m2", status_code=503)
        semantic_calls += 1
        if "Previous output failed validation" not in req.prompt and "JSON patch" not in req.prompt:
            return invalid_json  # Semantic #1 (initial)
        if "Previous output failed validation" in req.prompt:
            if semantic_calls == 2:
                return invalid_json  # Semantic #2 (reprompt #1)
            return valid_json  # Semantic #3 (reprompt #2)
        return bad_patch  # Semantic #4 (repair_patch)

    reg = ProviderRegistry.default()
    reg.register("fake_vision", FakeProvider(provider_name="fake_vision", responder=responder))
    cfg = _make_chain_config(["m1", "m2", "m3"])
    shared_client = ModelChainClient(cfg.provider_chain, registry=reg, clock=_FakeClock())

    pipe = Pipeline(
        config=cfg,
        registry=reg,
        model_client=shared_client,
        ocr=OCRChannelStage(primary=_NoopOCR()),
        validator=_OfflineValidator(pass_elements=False),
    )
    result = pipe.run(SYNTHETIC_SKETCH_PATH)

    assert result.semantic_calls_used == 4
    assert len(result.call_records) == 4
    assert [r.purpose for r in result.call_records] == [
        "initial",
        "schema_reprompt",
        "schema_reprompt",
        "repair_patch",
    ]
    assert result.call_records[0].failover_count == 1
    assert result.call_records[3].failover_count == 1
    assert result.outcome == "fallback"

    # Schema exhaustion path also never exceeds 4 (terminates at 3).
    invalid_only = FakeProvider(provider_name="fake_vision", default_text=invalid_json)
    reg2 = ProviderRegistry.default()
    reg2.register("fake_vision", invalid_only)
    pipe2 = Pipeline(
        config=_make_chain_config(["m1"]),
        registry=reg2,
        ocr=OCRChannelStage(primary=_NoopOCR()),
        validator=_OfflineValidator(pass_elements=True),
    )
    with pytest.raises(IRSchemaExhaustedError) as err_info:
        pipe2.run(SYNTHETIC_SKETCH_PATH)
    assert len(err_info.value.call_records) <= HARD_MAX_SEMANTIC_CALLS


# ---------------------------------------------------------------------------
# F-101: Warm Playwright & Vite sandbox across consecutive requests
# ---------------------------------------------------------------------------


def test_f101_warm_renderer_reuses_vite_and_browser_and_serves_fresh_candidate() -> None:
    cfg = AppConfig()
    tsx_first = """
export default function GeneratedWireframe() {
  return (
    <main data-ir-id="page_1" className="p-4">
      <h1 data-ir-id="first_h1" className="text-xl font-bold">First Warm Component</h1>
    </main>
  );
}
"""
    tsx_second = """
export default function GeneratedWireframe() {
  return (
    <main data-ir-id="page_1" className="p-4">
      <h1 data-ir-id="second_h1" className="text-xl font-bold">Second Warm Component</h1>
    </main>
  );
}
"""
    with PlaywrightRenderer(keep_warm=True) as renderer:
        assert renderer.is_warm is False

        bundle_1 = renderer.render(tsx_first, cfg)
        stats_1 = renderer.stats
        assert stats_1.is_warm is True
        assert stats_1.vite_starts == 1
        assert stats_1.browser_launches == 1
        assert stats_1.render_count == 1
        assert stats_1.last_startup_ms > 0.0
        assert "first_h1" in bundle_1.desktop.element_boxes

        bundle_2 = renderer.render(tsx_second, cfg)
        stats_2 = renderer.stats
        assert stats_2.is_warm is True
        assert stats_2.vite_starts == 1
        assert stats_2.browser_launches == 1
        assert stats_2.render_count == 2
        assert stats_2.last_startup_ms == 0.0
        assert "second_h1" in bundle_2.desktop.element_boxes
        assert "first_h1" not in bundle_2.desktop.element_boxes

        # Cross-thread invocation (like FastAPI run_in_threadpool) also reuses the same warm worker.
        with ThreadPoolExecutor(max_workers=1) as pool:
            bundle_3 = pool.submit(renderer.render, tsx_first, cfg).result()
        stats_3 = renderer.stats
        assert stats_3.vite_starts == 1
        assert stats_3.browser_launches == 1
        assert stats_3.render_count == 3
        assert stats_3.last_startup_ms == 0.0
        assert "first_h1" in bundle_3.desktop.element_boxes

    assert renderer.is_warm is False
    assert renderer.stats.vite_starts == 1
    assert renderer.stats.browser_launches == 1


def test_f101_pipeline_context_manager_shares_warm_validation_stage() -> None:
    valid_json = json.dumps({"elements": _load_valid_elements()})
    reg = ProviderRegistry.default()
    reg.register("fake_vision", FakeProvider(provider_name="fake_vision", default_text=valid_json))
    cfg = _make_chain_config(["gemini-4-hydrogen"])
    val_stage = ValidationStage(clip_scorer=_StubClipScorer(0.90), keep_warm=True)

    with Pipeline(
        config=cfg,
        registry=reg,
        ocr=OCRChannelStage(primary=_NoopOCR()),
        validator=val_stage,
    ) as pipe:
        res1 = pipe.run(SYNTHETIC_SKETCH_PATH)
        stats1 = val_stage.runtime_stats
        assert stats1.vite_starts == 1
        assert stats1.browser_launches == 1
        assert stats1.render_count >= 1
        assert res1.validation_report.compile_ok is True

        prev_renders = stats1.render_count
        res2 = pipe.run(SYNTHETIC_SKETCH_PATH)
        stats2 = val_stage.runtime_stats
        assert stats2.vite_starts == 1
        assert stats2.browser_launches == 1
        assert stats2.render_count == prev_renders + 1
        assert stats2.last_startup_ms == 0.0
        assert res2.validation_report.compile_ok is True

    assert val_stage.runtime_stats.is_warm is False


# ---------------------------------------------------------------------------
# F-005: FastAPI endpoints + OpenAPI schema from shared Pydantic models
# ---------------------------------------------------------------------------


def test_f005_fastapi_endpoints_and_shared_openapi_schema() -> None:
    valid_json = json.dumps({"elements": _load_valid_elements()})
    reg = ProviderRegistry.default()
    reg.register("fake_vision", FakeProvider(provider_name="fake_vision", default_text=valid_json))
    cfg = _make_chain_config(["gemini-4-hydrogen", "gemini-3.8-flash"])

    close_calls = 0

    class _TrackedValidator(_OfflineValidator):
        def close(self) -> None:
            nonlocal close_calls
            close_calls += 1

    pipe = Pipeline(
        config=cfg,
        registry=reg,
        ocr=OCRChannelStage(primary=_NoopOCR()),
        validator=_TrackedValidator(pass_elements=True),
    )
    app = create_app(pipeline=pipe, warm_on_startup=False, close_on_shutdown=True)

    with TestClient(app) as client:
        # 1. GET /health
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_model = HealthResponse.model_validate(health_resp.json())
        assert health_model.status == "ok"

        # 2. GET /v1/config
        cfg_resp = client.get("/v1/config")
        assert cfg_resp.status_code == 200
        assert AppConfig.model_validate(cfg_resp.json()) == pipe.config

        # 3. POST /v1/generate/json
        img_bytes = SYNTHETIC_SKETCH_PATH.read_bytes()
        b64_payload = base64.b64encode(img_bytes).decode("ascii")
        req_model = GenerateSketchRequest(
            image_base64=f"data:image/png;base64,{b64_payload}",
            pinned_model="gemini-4-hydrogen",
        )
        json_resp = client.post("/v1/generate/json", json=req_model.model_dump(mode="json"))
        assert json_resp.status_code == 200
        res_json = PipelineResult.model_validate(json_resp.json())
        assert res_json.outcome == "accepted"
        assert res_json.validation_report.pinned_model == "gemini-4-hydrogen"
        assert len(res_json.validation_report.wcag_coverage.automated_criteria) >= 5

        # 4. POST /v1/generate (multipart upload)
        upload_resp = client.post(
            "/v1/generate",
            files={"file": ("sketch.png", img_bytes, "image/png")},
            data={"pinned_model": "gemini-4-hydrogen"},
        )
        assert upload_resp.status_code == 200
        res_upload = PipelineResult.model_validate(upload_resp.json())
        assert "GeneratedWireframe" in res_upload.tsx_code

        # 5. POST /v1/validate-ir (valid + geometric error + invalid enum)
        valid_ir = json.loads(SYNTHETIC_IR_PATH.read_text(encoding="utf-8"))
        val_ok = client.post("/v1/validate-ir", json=valid_ir)
        assert val_ok.status_code == 200
        assert IRValidationResult.model_validate(val_ok.json()).valid is True

        bad_geom_ir = copy.deepcopy(valid_ir)
        bad_geom_ir["elements"] = _invalid_overlap_elements()
        val_fail = client.post("/v1/validate-ir", json=bad_geom_ir)
        assert val_fail.status_code == 200
        val_fail_model = IRValidationResult.model_validate(val_fail.json())
        assert val_fail_model.valid is False
        assert val_fail_model.error_report is not None

        # 6. OpenAPI schema comes directly from the shared Pydantic models
        openapi = client.get("/openapi.json").json()
        schemas = openapi["components"]["schemas"]
        for expected_schema in (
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
        ):
            assert expected_schema in schemas

        assert set(schemas["PipelineResult"]["properties"]) == set(
            PipelineResult.model_json_schema()["properties"]
        )
        assert set(schemas["ValidationReport"]["properties"]) == set(
            ValidationReport.model_json_schema()["properties"]
        )
        assert set(schemas["GenerateSketchRequest"]["properties"]) == set(
            GenerateSketchRequest.model_json_schema()["properties"]
        )

    assert close_calls == 1


def test_f005_fastapi_maps_pinned_and_schema_errors_to_structured_http_responses() -> None:
    def failing_responder(_req: VisionRequest, model: ModelConfig) -> str | Exception:
        if model.model_id == "gemini-4-hydrogen":
            return RateLimitError("Quota hit", provider="fake_vision", model_id=model.model_id, status_code=429)
        return json.dumps({"elements": _invalid_overlap_elements()})

    reg = ProviderRegistry.default()
    reg.register("fake_vision", FakeProvider(provider_name="fake_vision", responder=failing_responder))
    cfg = _make_chain_config(["gemini-4-hydrogen", "gemini-3.8-flash"])
    pipe = Pipeline(
        config=cfg,
        registry=reg,
        ocr=OCRChannelStage(primary=_NoopOCR()),
        validator=_OfflineValidator(pass_elements=True),
    )
    app = create_app(pipeline=pipe, close_on_shutdown=False)
    b64 = base64.b64encode(SYNTHETIC_SKETCH_PATH.read_bytes()).decode("ascii")

    with TestClient(app) as client:
        # Pinned model 429 -> HTTP 429 ErrorDetail naming the pinned model
        resp_429 = client.post(
            "/v1/generate/json",
            json={"image_base64": b64, "pinned_model": "gemini-4-hydrogen"},
        )
        assert resp_429.status_code == 429
        detail = ErrorDetail.model_validate(resp_429.json())
        assert detail.error == "pinned_model_unavailable"
        assert detail.model_id == "gemini-4-hydrogen"
        assert detail.failure_kind == "rate_limit"
        assert detail.retryable is True

        # Unpinned chain falling back to gemini-3.8-flash returning invalid IR -> HTTP 422 ir_schema_exhausted
        resp_422 = client.post("/v1/generate/json", json={"image_base64": b64})
        assert resp_422.status_code == 422
        detail_422 = ErrorDetail.model_validate(resp_422.json())
        assert detail_422.error == "ir_schema_exhausted"
        assert detail_422.error_report is not None
