"""Unit tests for P7 OCR channel, fusion, post-processing, and parallel perception (F-030–F-034, F-040–F-041)."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from wireframe_to_code.config import AppConfig
from wireframe_to_code.fusion.fuse import (
    assign_ocr_to_elements,
    extract_uncertain_labels,
    fuse_ocr_and_draft,
    intersection_over_area,
    resolve_label,
)
from wireframe_to_code.fusion.postprocess import (
    apply_classwise_nms,
    apply_spatial_fallback,
    bbox_iou,
    prune_ir_elements,
)
from wireframe_to_code.fusion.preview import run_preview
from wireframe_to_code.fusion.stage import FusionIRBuilderStage, build_ir
from wireframe_to_code.ir.models import BBox, IR
from wireframe_to_code.ir.validate import validate_ir
from wireframe_to_code.ocr.engines import (
    OCRChannelStage,
    OCRUnavailableError,
    run_ocr,
)
from wireframe_to_code.ocr.models import OCRBox
from wireframe_to_code.pipeline.contracts import DraftElements, OCRResult, PreprocessedImage
from wireframe_to_code.pipeline.orchestrator import Pipeline
from wireframe_to_code.pipeline.stubs import StubValidatorStage
from wireframe_to_code.providers.chain import CallBudgetTracker


def _synthetic_image(width: int = 400, height: int = 300) -> PreprocessedImage:
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return PreprocessedImage(
        image_bytes=buf.getvalue(),
        mime_type="image/jpeg",
        width=width,
        height=height,
        original_aspect_ratio=width / height,
    )


class _FakeOCREngine:
    def __init__(
        self,
        name: str,
        boxes: list[OCRBox] | None = None,
        *,
        error: Exception | None = None,
        delay_s: float = 0.0,
    ) -> None:
        self.name = name
        self._boxes = boxes or []
        self._error = error
        self._delay_s = delay_s
        self.calls = 0

    def recognize(self, image: PreprocessedImage, config: AppConfig) -> list[OCRBox]:
        self.calls += 1
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        if self._error is not None:
            raise self._error
        return list(self._boxes)


class _SlowGrounderStage:
    def __init__(self, elements: list[dict[str, Any]], delay_s: float = 0.0) -> None:
        self._elements = elements
        self._delay_s = delay_s

    def run(
        self,
        image: PreprocessedImage,
        config: AppConfig,
        *,
        error_report: dict[str, Any] | None = None,
        call_budget: CallBudgetTracker | None = None,
    ) -> DraftElements:
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        return DraftElements(
            elements=self._elements,
            raw_text="{}",
            model_id="fake-vision",
            provider="fake",
        )


# ---------------------------------------------------------------------------
# F-030: OCR engine primary + fallback
# ---------------------------------------------------------------------------


def test_f030_ocr_uses_primary_when_available() -> None:
    box = OCRBox(text="Sign In", bbox=BBox(x=0.1, y=0.1, w=0.2, h=0.05), confidence=0.92)
    primary = _FakeOCREngine("easyocr", [box])
    fallback = _FakeOCREngine("pytesseract", [])

    result = run_ocr(_synthetic_image(), primary=primary, fallback=fallback)
    assert result.engine == "easyocr"
    assert len(result.items) == 1
    assert result.items[0]["text"] == "Sign In"
    assert primary.calls == 1
    assert fallback.calls == 0


def test_f030_ocr_falls_back_when_primary_fails() -> None:
    box = OCRBox(text="Submit", bbox=BBox(x=0.2, y=0.5, w=0.2, h=0.08), confidence=0.81)
    primary = _FakeOCREngine("easyocr", error=ImportError("easyocr missing"))
    fallback = _FakeOCREngine("pytesseract", [box])

    stage = OCRChannelStage(primary=primary, fallback=fallback)
    result = stage.run(_synthetic_image(), AppConfig())
    assert result.engine == "pytesseract"
    assert len(result.items) == 1
    assert result.items[0]["text"] == "Submit"
    assert primary.calls == 1
    assert fallback.calls == 1


def test_f030_ocr_raises_clear_error_when_both_fail() -> None:
    primary = _FakeOCREngine("easyocr", error=RuntimeError("boom-primary"))
    fallback = _FakeOCREngine("pytesseract", error=FileNotFoundError("tesseract not found"))

    with pytest.raises(OCRUnavailableError, match="boom-primary.*tesseract not found"):
        run_ocr(_synthetic_image(), primary=primary, fallback=fallback)


# ---------------------------------------------------------------------------
# F-031: IoA box assignment
# ---------------------------------------------------------------------------


def test_f031_ioa_assigns_highest_overlap_and_prefers_innermost_on_tie() -> None:
    elements = [
        {"id": "root", "type": "page", "bbox": [0.0, 0.0, 1.0, 1.0], "parent_id": None},
        {"id": "card_1", "type": "card", "bbox": [0.1, 0.1, 0.5, 0.4], "parent_id": "root"},
        {"id": "btn_1", "type": "button", "bbox": [0.15, 0.2, 0.2, 0.08], "parent_id": "card_1"},
        {"id": "btn_2", "type": "button", "bbox": [0.65, 0.2, 0.2, 0.08], "parent_id": "root"},
    ]
    ocr_boxes = [
        # Fully inside btn_1 (and card_1 and root) -> must go to innermost btn_1
        OCRBox(text="Buy", bbox=BBox(x=0.17, y=0.21, w=0.06, h=0.04), confidence=0.9),
        OCRBox(text="Now", bbox=BBox(x=0.24, y=0.21, w=0.06, h=0.04), confidence=0.8),
        # Partially overlaps btn_2 (IoA = 0.75)
        OCRBox(text="Cancel", bbox=BBox(x=0.63, y=0.21, w=0.08, h=0.04), confidence=0.88),
        # In empty page region (no non-page overlap) -> unassigned
        OCRBox(text="Footer Note", bbox=BBox(x=0.1, y=0.85, w=0.2, h=0.05), confidence=0.91),
    ]

    assert intersection_over_area(ocr_boxes[2].bbox, BBox(x=0.65, y=0.2, w=0.2, h=0.08)) == pytest.approx(0.75)

    assigned, unassigned = assign_ocr_to_elements(elements, ocr_boxes, overlap_threshold=0.3)
    assert set(assigned.keys()) == {"btn_1", "btn_2"}
    assert [b.text for b in assigned["btn_1"]] == ["Buy", "Now"]
    assert [b.text for b in assigned["btn_2"]] == ["Cancel"]
    assert [b.text for b in unassigned] == ["Footer Note"]


def test_f031_containers_never_steal_ocr_from_leaf_children() -> None:
    elements = [
        {"id": "root", "type": "page", "bbox": [0.0, 0.0, 1.0, 1.0], "parent_id": None},
        {"id": "hdr", "type": "header", "bbox": [0.0, 0.0, 1.0, 0.15], "parent_id": "root"},
        {"id": "brand", "type": "heading", "bbox": [0.05, 0.03, 0.20, 0.08], "parent_id": "hdr", "label": "Bookshop"},
        {"id": "card_empty", "type": "card", "bbox": [0.1, 0.2, 0.4, 0.3], "parent_id": "root"},
        {"id": "list_empty", "type": "list", "bbox": [0.55, 0.2, 0.4, 0.3], "parent_id": "root"},
    ]
    ocr_boxes = [
        # Slightly wider than brand (IoA=1.0 on hdr, IoA~0.67 on brand) -> must go to leaf brand, NOT hdr
        OCRBox(text="Sookshop", bbox=BBox(x=0.04, y=0.03, w=0.27, h=0.08), confidence=0.82),
        # Inside empty card/list -> must NOT attach to card/list containers
        OCRBox(text="Card Copy", bbox=BBox(x=0.15, y=0.25, w=0.2, h=0.06), confidence=0.85),
        OCRBox(text="List Copy", bbox=BBox(x=0.60, y=0.25, w=0.2, h=0.06), confidence=0.85),
    ]

    assigned, unassigned = assign_ocr_to_elements(elements, ocr_boxes, overlap_threshold=0.3)
    assert set(assigned.keys()) == {"brand"}
    assert "hdr" not in assigned
    assert "card_empty" not in assigned
    assert "list_empty" not in assigned
    assert [b.text for b in unassigned] == ["Card Copy", "List Copy"]


def test_f032_default_llm_confidence_090_prevents_noisy_ocr_overwrite() -> None:
    cfg = AppConfig()
    assert cfg.ocr_fusion.default_llm_confidence == pytest.approx(0.90)

    # Noisy EasyOCR (0.85) vs Vision-LLM default (0.90) -> LLM label preserved
    chosen, uncertain, source = resolve_label("Book $12", None, "Gook $", 0.85, cfg)
    assert (chosen, uncertain, source) == ("Book $12", False, "llm")

    # Very high-confidence OCR (0.96) still beats default LLM (0.90)
    chosen2, uncertain2, source2 = resolve_label("Book $12", None, "Book $15", 0.96, cfg)
    assert (chosen2, uncertain2, source2) == ("Book $15", False, "ocr")


# ---------------------------------------------------------------------------
# F-032 & F-033: Confidence conflict resolution & uncertain flag
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("llm_label", "llm_conf", "ocr_text", "ocr_conf", "expected_label", "expected_uncertain", "expected_source"),
    [
        # Agreement (case-insensitive) -> confident, not uncertain
        ("Submit", 0.75, "submit", 0.85, "submit", False, "agreed"),
        # Agreement when both low -> still marked uncertain
        ("Submit", 0.40, "SUBMIT", 0.30, "Submit", True, "agreed"),
        # Disagreement: OCR confident, LLM low -> OCR wins
        ("Submt", 0.45, "Submit", 0.82, "Submit", False, "ocr"),
        # Disagreement: LLM confident, OCR low -> LLM wins
        ("Submit", 0.80, "Subrnit", 0.35, "Submit", False, "llm"),
        # Disagreement: both confident -> higher confidence wins
        ("Sign Up", 0.70, "Sign In", 0.92, "Sign In", False, "ocr"),
        ("Sign Up", 0.90, "Sign In", 0.75, "Sign Up", False, "llm"),
        # Disagreement: both low -> keep higher confidence AND flag uncertain=True (F-033)
        ("Logon", 0.40, "Login", 0.45, "Login", True, "ocr"),
        ("Login", 0.55, "L0gin", 0.25, "Login", True, "llm"),
        # Only OCR present
        (None, None, "Search", 0.85, "Search", False, "ocr"),
        (None, None, "Srch", 0.30, "Srch", True, "ocr"),
        # Only LLM present
        ("Welcome", 0.80, None, None, "Welcome", False, "llm"),
        ("Wlcme", 0.40, None, None, "Wlcme", True, "llm"),
        # Neither present
        (None, None, None, None, None, False, "none"),
    ],
)
def test_f032_f033_resolve_label_table(
    llm_label: str | None,
    llm_conf: float | None,
    ocr_text: str | None,
    ocr_conf: float | None,
    expected_label: str | None,
    expected_uncertain: bool,
    expected_source: str,
) -> None:
    cfg = AppConfig()  # low_ocr=0.5, low_llm=0.6
    chosen, uncertain, source = resolve_label(llm_label, llm_conf, ocr_text, ocr_conf, cfg)
    assert chosen == expected_label
    assert uncertain is expected_uncertain
    assert source == expected_source


def test_f033_uncertain_flag_and_ocr_confidence_reach_validation_report() -> None:
    elements = [
        {"id": "root", "type": "page", "bbox": [0.0, 0.0, 1.0, 1.0], "parent_id": None},
        {
            "id": "btn_1",
            "type": "button",
            "bbox": [0.1, 0.2, 0.3, 0.1],
            "parent_id": "root",
            "label": "Submt",
            "llm_confidence": 0.4,
        },
    ]
    ocr_boxes = [
        OCRBox(text="Subrnit", bbox=BBox(x=0.12, y=0.22, w=0.2, h=0.05), confidence=0.35),
    ]
    fused = fuse_ocr_and_draft(elements, ocr_boxes, AppConfig())
    btn = next(e for e in fused.elements if e["id"] == "btn_1")
    assert btn["uncertain"] is True
    assert btn["ocr_confidence"] == pytest.approx(0.35)
    assert "llm_confidence" not in btn  # stripped so Element(extra='forbid') accepts it

    # Verify it propagates through Pipeline -> ValidationReport.uncertain_labels
    pipeline = Pipeline(
        grounder=_SlowGrounderStage(elements),
        ocr=OCRChannelStage(primary=_FakeOCREngine("fake", ocr_boxes)),
        ir_builder=FusionIRBuilderStage(aspect_ratio=4 / 3),
        validator=StubValidatorStage(),
    )
    img_bytes = _synthetic_image().image_bytes
    result = pipeline.run(img_bytes)
    assert result.ir is not None
    assert extract_uncertain_labels(result.ir) == ["btn_1: Submt"]
    assert result.validation_report.uncertain_labels == ["btn_1: Submt"]


# ---------------------------------------------------------------------------
# F-034: Parallel perception wall time
# ---------------------------------------------------------------------------


def test_f034_build_ir_runs_grounding_and_ocr_in_parallel() -> None:
    delay = 0.15
    elements = [
        {"id": "root", "type": "page", "bbox": [0.0, 0.0, 1.0, 1.0], "parent_id": None},
        {"id": "h1", "type": "heading", "bbox": [0.1, 0.1, 0.5, 0.1], "parent_id": "root", "label": "Title"},
    ]
    ocr_boxes = [
        OCRBox(text="Title", bbox=BBox(x=0.12, y=0.11, w=0.2, h=0.06), confidence=0.95),
    ]

    t0 = time.perf_counter()
    res = build_ir(
        _synthetic_image(),
        AppConfig(),
        grounder=_SlowGrounderStage(elements, delay_s=delay),
        ocr=OCRChannelStage(primary=_FakeOCREngine("fake", ocr_boxes, delay_s=delay)),
    )
    elapsed = time.perf_counter() - t0

    # Parallel execution should complete well below the sequential sum (2 * delay = 0.30s)
    assert elapsed < delay * 1.75
    assert res.ocr.engine == "fake"
    assert res.candidate_ir.data["aspect_ratio"] == pytest.approx(4 / 3)


# ---------------------------------------------------------------------------
# F-040: Class-wise NMS + spatial fallback
# ---------------------------------------------------------------------------


def test_f040_classwise_nms_merges_same_class_duplicates_and_reparents_children() -> None:
    elements = [
        {"id": "root", "type": "page", "bbox": [0.0, 0.0, 1.0, 1.0], "parent_id": None},
        # Two nearly identical cards (IoU > 0.5)
        {"id": "card_a", "type": "card", "bbox": [0.1, 0.1, 0.4, 0.4], "parent_id": "root", "ocr_confidence": 0.9},
        {"id": "card_b", "type": "card", "bbox": [0.11, 0.11, 0.4, 0.4], "parent_id": "root", "ocr_confidence": 0.5},
        # Child originally attached to suppressed card_b -> must reparent to card_a
        {"id": "txt_1", "type": "text", "bbox": [0.15, 0.15, 0.2, 0.08], "parent_id": "card_b", "label": "Hello"},
        # Different class overlapping card_a heavily -> must NOT be suppressed by class-wise NMS
        {"id": "btn_diff", "type": "button", "bbox": [0.1, 0.1, 0.4, 0.4], "parent_id": "root", "label": "Go"},
    ]
    assert bbox_iou(BBox(x=0.1, y=0.1, w=0.4, h=0.4), BBox(x=0.11, y=0.11, w=0.4, h=0.4)) > 0.5

    kept = apply_classwise_nms(elements, AppConfig())
    kept_ids = {e["id"] for e in kept}
    assert kept_ids == {"root", "card_a", "txt_1", "btn_diff"}
    txt = next(e for e in kept if e["id"] == "txt_1")
    assert txt["parent_id"] == "card_a"


def test_f040_spatial_fallback_recovers_missed_text_region() -> None:
    elements = [
        {"id": "root", "type": "page", "bbox": [0.0, 0.0, 1.0, 1.0], "parent_id": None},
        {"id": "hdr", "type": "header", "bbox": [0.0, 0.0, 1.0, 0.2], "parent_id": "root"},
    ]
    unassigned = [
        # High-confidence, area = 0.25 * 0.06 = 0.015 >= 0.005 -> recovered under hdr
        OCRBox(text="Acme Corp", bbox=BBox(x=0.05, y=0.05, w=0.25, h=0.06), confidence=0.91),
        # Low-confidence -> ignored
        OCRBox(text="noise", bbox=BBox(x=0.1, y=0.5, w=0.2, h=0.06), confidence=0.2),
        # Too small (area = 0.02 * 0.02 = 0.0004 < 0.005) -> ignored
        OCRBox(text="x", bbox=BBox(x=0.8, y=0.8, w=0.02, h=0.02), confidence=0.95),
    ]

    recovered = apply_spatial_fallback(elements, unassigned, AppConfig())
    added = [e for e in recovered if e["id"].startswith("ocr_fallback_")]
    assert len(added) == 1
    assert added[0]["type"] == "text"
    assert added[0]["label"] == "Acme Corp"
    assert added[0]["parent_id"] == "hdr"
    assert added[0]["ocr_confidence"] == pytest.approx(0.91)


# ---------------------------------------------------------------------------
# F-041: Configurable box area and tree depth pruning
# ---------------------------------------------------------------------------


def test_f041_prunes_stray_strokes_and_excess_depth_using_config() -> None:
    elements = [
        {"id": "root", "type": "page", "bbox": [0.0, 0.0, 1.0, 1.0], "parent_id": None},
        # Stray stroke: area = 0.01 * 0.01 = 0.0001 < 0.001 -> pruned
        {"id": "stray", "type": "text", "bbox": [0.9, 0.9, 0.01, 0.01], "parent_id": "root"},
        # Chain of depth 1 -> 2 -> 3 -> 4 -> 5
        {"id": "d1", "type": "card", "bbox": [0.05, 0.05, 0.8, 0.8], "parent_id": "root"},
        {"id": "d2", "type": "card", "bbox": [0.08, 0.08, 0.7, 0.7], "parent_id": "d1"},
        {"id": "d3", "type": "card", "bbox": [0.10, 0.10, 0.6, 0.6], "parent_id": "d2"},
        {"id": "d4", "type": "card", "bbox": [0.12, 0.12, 0.5, 0.5], "parent_id": "d3"},
        {"id": "d5", "type": "text", "bbox": [0.15, 0.15, 0.3, 0.1], "parent_id": "d4", "label": "Too deep"},
    ]

    # Default config: min_box_area_ratio=0.001, max_tree_depth=4
    pruned_default = prune_ir_elements(elements, AppConfig())
    ids_default = {e["id"] for e in pruned_default}
    assert "stray" not in ids_default
    assert "d4" in ids_default
    assert "d5" not in ids_default

    # Custom tighter config: max_tree_depth=2, min_box_area_ratio=0.2
    tight_cfg = AppConfig().with_overrides(
        {"ir_validation": {"max_tree_depth": 2, "min_box_area_ratio": 0.2}}
    )
    pruned_tight = prune_ir_elements(elements, tight_cfg)
    ids_tight = {e["id"] for e in pruned_tight}
    assert ids_tight == {"root", "d1", "d2"}


def test_build_ir_output_passes_p1_validate_ir() -> None:
    elements = [
        {"id": "root", "type": "page", "bbox": [0.0, 0.0, 1.0, 1.0], "parent_id": None},
        {"id": "hdr", "type": "header", "bbox": [0.0, 0.0, 1.0, 0.15], "parent_id": "root"},
        {"id": "h1", "type": "heading", "bbox": [0.05, 0.03, 0.4, 0.08], "parent_id": "hdr", "label": "Home"},
        # Duplicate heading to be removed by NMS
        {"id": "h1_dup", "type": "heading", "bbox": [0.055, 0.032, 0.4, 0.08], "parent_id": "hdr", "label": "Home"},
        # Stray stroke to be pruned
        {"id": "dot", "type": "text", "bbox": [0.95, 0.95, 0.01, 0.01], "parent_id": "root"},
    ]
    ocr_boxes = [
        OCRBox(text="Home", bbox=BBox(x=0.06, y=0.04, w=0.2, h=0.05), confidence=0.93),
        # Missed footer text recovered by spatial fallback
        OCRBox(text="Copyright", bbox=BBox(x=0.1, y=0.85, w=0.25, h=0.06), confidence=0.88),
    ]

    res = build_ir(
        _synthetic_image(),
        AppConfig(),
        grounder=_SlowGrounderStage(elements),
        ocr=OCRChannelStage(primary=_FakeOCREngine("fake", ocr_boxes)),
    )
    validated = validate_ir(res.candidate_ir.data, AppConfig().ir_validation)
    assert isinstance(validated, IR)
    ids = {el.id for el in validated.elements}
    assert "h1" in ids
    assert "h1_dup" not in ids
    assert "dot" not in ids
    assert any(el.id.startswith("ocr_fallback_") and el.label == "Copyright" for el in validated.elements)


# ---------------------------------------------------------------------------
# Preview CLI helper (synthetic offline test)
# ---------------------------------------------------------------------------


def test_p7_preview_generates_crops_and_report_offline(tmp_path: Path) -> None:
    sketch_path = tmp_path / "S99.jpg"
    sketch_path.write_bytes(_synthetic_image().image_bytes)

    elements = [
        {"id": "root", "type": "page", "bbox": [0.0, 0.0, 1.0, 1.0], "parent_id": None},
        {
            "id": "btn_1",
            "type": "button",
            "bbox": [0.1, 0.2, 0.3, 0.1],
            "parent_id": "root",
            "label": "Go",
            "llm_confidence": 0.4,
        },
    ]
    ocr_boxes = [
        OCRBox(text="G0", bbox=BBox(x=0.12, y=0.22, w=0.1, h=0.05), confidence=0.3),
    ]

    out_dir = tmp_path / "p7_preview"
    records = run_preview(
        [("S99", sketch_path)],
        out_dir,
        config=AppConfig(),
        grounder=_SlowGrounderStage(elements),
        ocr=OCRChannelStage(primary=_FakeOCREngine("fake", ocr_boxes)),
    )
    assert len(records) == 1
    assert records[0]["status"] == "ok"
    assert records[0]["uncertain_count"] == 1
    assert (out_dir / "S99_crops" / "btn_1.png").exists()
    assert (out_dir / "report.md").exists()
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary[0]["uncertain_labels"] == ["btn_1: Go"]
