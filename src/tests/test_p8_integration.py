"""P8 integration & F-047 schema re-prompt loop tests (offline only, no real sketches or live APIs)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from wireframe_to_code.a11y.stage import RuleA11yStage
from wireframe_to_code.config import AppConfig, ModelCapabilities, ModelConfig
from wireframe_to_code.emit.stage import RuleEmitterStage
from wireframe_to_code.fusion.stage import FusionIRBuilderStage
from wireframe_to_code.grounding.stage import VisionGroundingStage
from wireframe_to_code.ir.models import BBox
from wireframe_to_code.ir.stage import SchemaIRValidatorStage
from wireframe_to_code.layout.stage import LxmlLayoutPlannerStage
from wireframe_to_code.ocr.engines import OCRChannelStage
from wireframe_to_code.ocr.models import OCRBox
from wireframe_to_code.pipeline.orchestrator import IRSchemaExhaustedError, Pipeline
from wireframe_to_code.pipeline.preview import main as preview_main, run_m2_preview
from wireframe_to_code.pipeline.stubs import StubRepairStage, StubValidatorStage
from wireframe_to_code.preprocess.pipeline import ImagePreprocessorStage
from wireframe_to_code.providers.base import RateLimitError, VisionRequest
from wireframe_to_code.providers.fake import FakeProvider
from wireframe_to_code.providers.registry import ProviderRegistry

SYNTHETIC_SKETCH = (
    Path(__file__).resolve().parent / "fixtures" / "sketches" / "synthetic_landing.png"
)

VALID_ELEMENTS: list[dict[str, Any]] = [
    {
        "id": "root",
        "type": "page",
        "bbox": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
        "parent_id": None,
        "label": None,
        "functional_tag": "page_root",
    },
    {
        "id": "hdr",
        "type": "header",
        "bbox": {"x": 0.02, "y": 0.02, "w": 0.96, "h": 0.14},
        "parent_id": "root",
        "label": None,
        "functional_tag": "branding",
    },
    {
        "id": "brand",
        "type": "heading",
        "bbox": {"x": 0.05, "y": 0.04, "w": 0.30, "h": 0.08},
        "parent_id": "hdr",
        "label": "Acme",
        "functional_tag": "branding",
    },
    {
        "id": "hero_title",
        "type": "heading",
        "bbox": {"x": 0.05, "y": 0.22, "w": 0.90, "h": 0.10},
        "parent_id": "root",
        "label": "Build Faster",
        "functional_tag": "page_title",
    },
    {
        "id": "cta_btn",
        "type": "button",
        "bbox": {"x": 0.05, "y": 0.40, "w": 0.30, "h": 0.10},
        "parent_id": "root",
        "label": "Start",
        "functional_tag": "primary_action",
    },
]

# Violates F-044 (sibling_overlap): b1 and b2 overlap completely.
INVALID_OVERLAP_ELEMENTS: list[dict[str, Any]] = [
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


class _CountingFakeOCREngine:
    name = "fake_ocr"

    def __init__(self, boxes: list[OCRBox] | None = None) -> None:
        self.boxes = boxes or []
        self.call_count = 0

    def recognize(self, image: Any, config: AppConfig) -> list[OCRBox]:
        self.call_count += 1
        return list(self.boxes)


def _fake_config(model_ids: list[str] | None = None) -> AppConfig:
    ids = model_ids or ["fake-vision-1"]
    return AppConfig().with_overrides(
        {
            "provider_chain": {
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
                ]
            }
        }
    )


def _make_m2_pipeline(
    responses: list[str | Exception],
    *,
    ocr_boxes: list[OCRBox] | None = None,
    model_ids: list[str] | None = None,
    config_override: dict[str, Any] | None = None,
) -> tuple[Pipeline, list[VisionRequest], _CountingFakeOCREngine]:
    seen_requests: list[VisionRequest] = []
    idx = 0

    def responder(req: VisionRequest, model: ModelConfig) -> str | Exception:
        nonlocal idx
        seen_requests.append(req)
        item = responses[min(idx, len(responses) - 1)]
        idx += 1
        return item

    registry = ProviderRegistry.default()
    registry.register("fake_vision", FakeProvider(provider_name="fake_vision", responder=responder))
    cfg = _fake_config(model_ids).with_overrides(config_override)
    ocr_engine = _CountingFakeOCREngine(ocr_boxes)
    pipeline = Pipeline(
        config=cfg,
        registry=registry,
        ocr=OCRChannelStage(primary=ocr_engine),
        validator=StubValidatorStage(),
    )
    return pipeline, seen_requests, ocr_engine


# ---------------------------------------------------------------------------
# Default M2 wiring (F-001)
# ---------------------------------------------------------------------------


def test_default_pipeline_wires_real_m2_stages_and_keeps_p9_p10_stubbed() -> None:
    from wireframe_to_code.repair.stage import BoundedRepairStage
    from wireframe_to_code.validation.stage import ValidationStage

    pipeline = Pipeline()

    assert isinstance(pipeline.preprocessor, ImagePreprocessorStage)
    assert isinstance(pipeline._resolve_grounder(pipeline.config, has_override=False), VisionGroundingStage)
    assert isinstance(pipeline.ocr, OCRChannelStage)
    assert isinstance(pipeline.ir_builder, FusionIRBuilderStage)
    assert isinstance(pipeline.ir_validator, SchemaIRValidatorStage)
    assert isinstance(pipeline.layout_planner, LxmlLayoutPlannerStage)
    assert isinstance(pipeline.a11y, RuleA11yStage)
    assert isinstance(pipeline.emitter, RuleEmitterStage)
    assert isinstance(pipeline.validator, ValidationStage)
    assert isinstance(pipeline.repairer, BoundedRepairStage)


# ---------------------------------------------------------------------------
# F-047: Schema re-prompt retry counter (0, 1, 2 retries + 3rd failure stop)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("failures_before_pass", [0, 1, 2])
def test_f047_schema_reprompt_passes_within_retry_budget(failures_before_pass: int) -> None:
    invalid_json = json.dumps({"elements": INVALID_OVERLAP_ELEMENTS})
    valid_json = json.dumps({"elements": VALID_ELEMENTS})
    responses = [invalid_json] * failures_before_pass + [valid_json]

    pipeline, seen_requests, ocr_engine = _make_m2_pipeline(responses)
    result = pipeline.run(SYNTHETIC_SKETCH)

    expected_calls = failures_before_pass + 1
    assert result.semantic_calls_used == expected_calls
    assert len(result.call_records) == expected_calls
    assert len(seen_requests) == expected_calls
    assert ocr_engine.call_count == 1  # OCR runs once and is reused across re-prompts

    reprompt_traces = [t for t in result.stage_traces if t.stage == "ground_reprompt"]
    assert len(reprompt_traces) == failures_before_pass

    # Every re-prompt must include the machine-readable ErrorReport naming the violated rule.
    assert "Previous output failed validation" not in seen_requests[0].prompt
    for req in seen_requests[1:]:
        assert "Previous output failed validation" in req.prompt
        assert "sibling_overlap" in req.prompt

    assert result.ir is not None
    assert "GeneratedWireframe" in result.tsx_code


def test_f047_third_failure_stops_and_never_exceeds_cap() -> None:
    invalid_json = json.dumps({"elements": INVALID_OVERLAP_ELEMENTS})
    pipeline, seen_requests, ocr_engine = _make_m2_pipeline([invalid_json] * 5)

    with pytest.raises(IRSchemaExhaustedError) as exc_info:
        pipeline.run(SYNTHETIC_SKETCH)

    err = exc_info.value
    assert err.attempts == 3  # 1 initial + 2 re-prompts
    assert len(seen_requests) == 3  # Never exceeds max_schema_reprompts + 1
    assert len(err.call_records) == 3
    assert ocr_engine.call_count == 1
    assert err.error_report is not None
    assert err.error_report["valid"] is False
    assert any(v["rule"] == "sibling_overlap" for v in err.error_report["violations"])


def test_f047_respects_custom_max_schema_reprompts_override() -> None:
    invalid_json = json.dumps({"elements": INVALID_OVERLAP_ELEMENTS})
    pipeline, seen_requests, _ = _make_m2_pipeline([invalid_json] * 4)

    with pytest.raises(IRSchemaExhaustedError) as exc_info:
        pipeline.run(SYNTHETIC_SKETCH, config_override={"budgets": {"max_schema_reprompts": 1}})

    assert exc_info.value.attempts == 2
    assert len(seen_requests) == 2


def test_f047_unrecoverable_parse_error_uses_same_reprompt_budget() -> None:
    valid_json = json.dumps({"elements": VALID_ELEMENTS})
    pipeline, seen_requests, ocr_engine = _make_m2_pipeline(
        ["not json at all", valid_json]
    )

    result = pipeline.run(SYNTHETIC_SKETCH)

    assert result.semantic_calls_used == 2
    assert len(result.call_records) == 2  # Failed parse call is still attributed
    assert ocr_engine.call_count == 1
    assert "json_parse" in seen_requests[1].prompt
    assert result.ir is not None


def test_f047_three_consecutive_parse_errors_exhaust_budget_cleanly() -> None:
    pipeline, seen_requests, ocr_engine = _make_m2_pipeline(
        ["broken 1", "broken 2", "broken 3", "should never be called"]
    )

    with pytest.raises(IRSchemaExhaustedError) as exc_info:
        pipeline.run(SYNTHETIC_SKETCH)

    assert exc_info.value.attempts == 3
    assert len(seen_requests) == 3
    assert len(exc_info.value.call_records) == 3
    assert ocr_engine.call_count == 1
    assert exc_info.value.error_report is not None
    assert exc_info.value.error_report["violations"][0]["rule"] == "json_parse"


def test_f047_transport_failover_does_not_consume_reprompt_budget() -> None:
    invalid_json = json.dumps({"elements": INVALID_OVERLAP_ELEMENTS})
    valid_json = json.dumps({"elements": VALID_ELEMENTS})
    responses: list[str | Exception] = [
        invalid_json,  # initial call (semantic #1) -> fails validation
        RateLimitError("429", provider="fake_vision", model_id="m1", status_code=429),
        valid_json,  # failover on m2 completes re-prompt #1 (semantic #2)
    ]
    pipeline, _, _ = _make_m2_pipeline(responses, model_ids=["m1", "m2"])

    result = pipeline.run(SYNTHETIC_SKETCH)
    assert result.semantic_calls_used == 2
    assert result.call_records[1].serving_model_id == "m2"
    assert result.call_records[1].failover_count == 1


# ---------------------------------------------------------------------------
# Full M2 end-to-end flow + preview helper (offline)
# ---------------------------------------------------------------------------


def test_m2_end_to_end_preserves_aspect_ratio_uncertain_labels_and_emits_tsx() -> None:
    valid_json = json.dumps({"elements": VALID_ELEMENTS})
    ocr_boxes = [
        OCRBox(text="Acme", bbox=BBox(x=0.06, y=0.05, w=0.25, h=0.06), confidence=0.95),
        OCRBox(text="Build Faster", bbox=BBox(x=0.06, y=0.23, w=0.60, h=0.08), confidence=0.95),
        OCRBox(text="Stsrt", bbox=BBox(x=0.06, y=0.41, w=0.25, h=0.08), confidence=0.30),
    ]
    pipeline, _, ocr_engine = _make_m2_pipeline(
        [valid_json],
        ocr_boxes=ocr_boxes,
        config_override={"ocr_fusion": {"default_llm_confidence": 0.40}},
    )

    result = pipeline.run(SYNTHETIC_SKETCH)

    assert ocr_engine.call_count == 1
    assert result.ir is not None
    # synthetic_landing.png is 1000x700 (or preprocessed cropped aspect ratio > 0)
    assert result.ir["aspect_ratio"] > 0.0
    assert result.validation_report.passed is True
    assert result.validation_report.uncertain_labels == ["cta_btn: Start"]
    assert "GeneratedWireframe" in result.tsx_code
    assert "export interface Props" in result.tsx_code
    assert "<header" in result.tsx_code
    assert "<main" in result.tsx_code
    assert "Build Faster" in result.tsx_code


def test_m2_preview_helper_writes_artifacts_and_manifest(tmp_path: Path) -> None:
    valid_json = json.dumps({"elements": VALID_ELEMENTS})
    pipeline, _, _ = _make_m2_pipeline([valid_json])

    out_dir = tmp_path / "p8_preview"
    web_dir = tmp_path / "web_generated"
    summary = run_m2_preview(
        [("S_SYNTH", SYNTHETIC_SKETCH)],
        out_dir,
        web_dir=web_dir,
        pipeline=pipeline,
        run_tsc=False,
    )

    assert summary["sketches"][0]["status"] == "ok"
    assert (out_dir / "S_SYNTH.tsx").exists()
    assert (out_dir / "S_SYNTH_ir.json").exists()
    assert (out_dir / "S_SYNTH_summary.json").exists()
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "report.md").exists()
    assert (web_dir / "S_SYNTH.tsx").exists()
    assert (web_dir / "S_SYNTH_sketch.jpg").exists()

    manifest = json.loads((web_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest[0]["name"] == "S_SYNTH"
    assert manifest[0]["file"] == "S_SYNTH.tsx"
    assert manifest[0]["sketch"] == "S_SYNTH_sketch.jpg"


def test_m2_preview_cli_argument_wiring_and_dev_split_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sketches_dir = tmp_path / "sketches"
    sketches_dir.mkdir()
    sketch_file = sketches_dir / "S_DEV1.png"
    sketch_file.write_bytes(SYNTHETIC_SKETCH.read_bytes())

    split_file = tmp_path / "split.json"
    split_file.write_text(
        json.dumps({"dev": ["S_DEV1"], "test": ["S_TEST1"]}),
        encoding="utf-8",
    )

    captured: dict[str, Any] = {}

    def fake_run_m2_preview(
        sketch_items: list[tuple[str, Path]],
        output_dir: Path,
        *,
        web_dir: Path | None,
        run_tsc: bool,
    ) -> dict[str, Any]:
        captured["sketch_items"] = sketch_items
        captured["output_dir"] = output_dir
        captured["web_dir"] = web_dir
        captured["run_tsc"] = run_tsc
        return {
            "sketches": [
                {
                    "sketch_id": "S_DEV1",
                    "status": "ok",
                    "model_id": "fake",
                    "semantic_calls_used": 1,
                    "reprompts": 0,
                    "element_count": 5,
                    "uncertain_labels": [],
                    "total_ms": 12.0,
                }
            ],
            "tsc_strict_ok": None,
            "tsc_output": "",
        }

    monkeypatch.setattr("wireframe_to_code.pipeline.preview.run_m2_preview", fake_run_m2_preview)

    code = preview_main(
        [
            "--sketches",
            "S_DEV1",
            "--split-file",
            str(split_file),
            "--sketches-dir",
            str(sketches_dir),
            "--output-dir",
            str(tmp_path / "out"),
            "--no-web",
            "--skip-tsc",
        ]
    )
    assert code == 0
    assert captured["sketch_items"] == [("S_DEV1", sketch_file)]
    assert captured["web_dir"] is None
    assert captured["run_tsc"] is False

    # Test-split ID must be rejected
    with pytest.raises(ValueError, match="held-out test split"):
        preview_main(
            [
                "--sketches",
                "S_TEST1",
                "--split-file",
                str(split_file),
                "--sketches-dir",
                str(sketches_dir),
            ]
        )
