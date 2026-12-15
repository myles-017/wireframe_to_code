"""P1 tests: IR schema and validation (F-042 – F-046)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from wireframe_to_code.config import AppConfig, IRValidationConfig
from wireframe_to_code.ir import (
    ELEMENT_TYPES,
    IR,
    ElementType,
    ErrorReport,
    Rule,
    get_root,
    iter_depth_first,
    to_nested,
    tree_depth,
    validate_ir,
)
from wireframe_to_code.ir.stage import SchemaIRValidatorStage
from wireframe_to_code.pipeline.contracts import CandidateIR

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "ir"


def load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


def as_report(result: object) -> ErrorReport:
    assert isinstance(result, ErrorReport), f"expected ErrorReport, got {type(result).__name__}"
    return result


# ---------------------------------------------------------------- vocabulary / valid


def test_vocabulary_is_exact_closed_12_type_enum() -> None:
    assert ELEMENT_TYPES == (
        "page", "header", "nav", "footer", "heading", "text",
        "label", "button", "input", "image", "card", "list",
    )


def test_valid_fixture_passes_and_tree_helpers_work() -> None:
    ir = validate_ir(load("synthetic_landing.json"))
    assert isinstance(ir, IR)
    assert get_root(ir).type is ElementType.PAGE
    assert tree_depth(ir) == 2
    assert [e.id for e, _ in iter_depth_first(ir)][:3] == ["page_1", "header_1", "nav_1"]
    nested = to_nested(ir)
    assert nested["children"][0]["children"][0]["id"] == "nav_1"


def test_validate_accepts_json_string_and_bytes() -> None:
    text = (FIXTURES / "synthetic_landing.json").read_text()
    assert isinstance(validate_ir(text), IR)
    assert isinstance(validate_ir(text.encode()), IR)


def test_malformed_json_is_reported() -> None:
    report = as_report(validate_ir("{not json"))
    assert report.rules == {Rule.SCHEMA_JSON.value}


# ---------------------------------------------------------------- one invalid fixture per rule


@pytest.mark.parametrize(
    ("fixture", "rule", "element_id"),
    [
        ("invalid_enum.json", Rule.SCHEMA_ENUM, "cta_btn_1"),                       # F-042
        ("invalid_coordinate_range.json", Rule.SCHEMA_COORDINATE_RANGE, "hero_img_1"),  # F-042
        ("invalid_containment.json", Rule.CONTAINMENT, "nav_1"),                    # F-043
        ("invalid_sibling_overlap.json", Rule.SIBLING_OVERLAP, "cta_btn_1"),        # F-044
        ("invalid_zero_roots.json", Rule.SINGLE_ROOT, None),                        # F-045
        ("invalid_two_roots.json", Rule.SINGLE_ROOT, "page_2"),                     # F-045
    ],
)
def test_invalid_fixture_names_rule_and_element(fixture: str, rule: Rule, element_id: str | None) -> None:
    report = as_report(validate_ir(load(fixture)))
    matching = [v for v in report.violations if v.rule is rule]
    assert matching, f"{rule.value} not in {report.rules}"
    if element_id is not None:
        assert any(element_id in v.element_ids for v in matching)


def test_single_targeted_fixtures_report_only_their_rule() -> None:
    for fixture, rule in [
        ("invalid_enum.json", Rule.SCHEMA_ENUM),
        ("invalid_coordinate_range.json", Rule.SCHEMA_COORDINATE_RANGE),
        ("invalid_containment.json", Rule.CONTAINMENT),
        ("invalid_sibling_overlap.json", Rule.SIBLING_OVERLAP),
        ("invalid_two_roots.json", Rule.SINGLE_ROOT),
    ]:
        assert as_report(validate_ir(load(fixture))).rules == {rule.value}, fixture


# ---------------------------------------------------------------- F-042 details


@pytest.mark.parametrize(
    "bbox",
    [[-0.1, 0.0, 0.5, 0.5], [0.0, 0.0, 0.0, 0.5], [0.6, 0.0, 0.5, 0.5], [0.0, 0.7, 0.5, 0.4], [0.1, 0.1, 0.5]],
)
def test_out_of_range_coordinates_rejected(bbox: list[float]) -> None:
    data = load("synthetic_landing.json")
    data["elements"][3]["bbox"] = bbox
    report = as_report(validate_ir(data))
    assert report.rules == {Rule.SCHEMA_COORDINATE_RANGE.value}
    assert report.violations[0].element_ids == ["hero_img_1"]


def test_bbox_accepts_object_form_and_extra_fields_rejected() -> None:
    data = load("synthetic_landing.json")
    data["elements"][3]["bbox"] = {"x": 0.04, "y": 0.2, "w": 0.44, "h": 0.42}
    assert isinstance(validate_ir(data), IR)
    data["elements"][3]["colour"] = "red"
    assert as_report(validate_ir(data)).rules == {Rule.SCHEMA_INVALID.value}


# ---------------------------------------------------------------- F-043 / F-044 thresholds


def test_containment_within_tolerance_passes_and_reads_config() -> None:
    data = load("synthetic_landing.json")
    # nav bottom = 0.06 + 0.12 = 0.18, header bottom = 0.16 → overflow 0.02 (< 0.03 default)
    data["elements"][2]["bbox"] = [0.45, 0.06, 0.48, 0.12]
    assert isinstance(validate_ir(data), IR)
    strict = IRValidationConfig(parent_containment_tolerance=0.01)
    report = as_report(validate_ir(data, strict))
    assert report.rules == {Rule.CONTAINMENT.value}
    assert report.violations[0].element_ids == ["nav_1", "header_1"]


def test_sibling_overlap_uses_intersection_over_min_area() -> None:
    data = load("synthetic_landing.json")
    # Small button fully inside the large image sibling: IoU is tiny, but inter/min = 1.0.
    data["elements"][6]["bbox"] = [0.1, 0.3, 0.05, 0.05]
    report = as_report(validate_ir(data))
    v = next(v for v in report.violations if v.rule is Rule.SIBLING_OVERLAP)
    assert set(v.element_ids) == {"hero_img_1", "cta_btn_1"}
    assert v.detail["overlap_ratio"] == pytest.approx(1.0)
    assert v.detail["measure"] == "intersection/min_area"


def test_sibling_overlap_threshold_from_config() -> None:
    data = load("invalid_sibling_overlap.json")
    assert isinstance(validate_ir(data, IRValidationConfig(sibling_overlap_threshold=0.9)), IR)


# ---------------------------------------------------------------- F-045 structure


def test_root_must_be_page_and_page_reserved_for_root() -> None:
    data = load("synthetic_landing.json")
    data["elements"][0]["type"] = "card"
    data["elements"][4]["type"] = "page"
    report = as_report(validate_ir(data))
    ids = {i for v in report.violations if v.rule is Rule.ROOT_TYPE for i in v.element_ids}
    assert ids == {"page_1", "hero_heading_1"}


def test_duplicate_ids_missing_parent_and_cycles_reported() -> None:
    data = load("synthetic_landing.json")
    data["elements"][5]["id"] = "hero_heading_1"
    data["elements"][6]["parent_id"] = "ghost"
    data["elements"][1]["parent_id"] = "nav_1"
    report = as_report(validate_ir(data))
    assert {Rule.UNIQUE_ID.value, Rule.PARENT_EXISTS.value, Rule.ACYCLIC.value} <= report.rules
    cycle = next(v for v in report.violations if v.rule is Rule.ACYCLIC)
    assert cycle.element_ids == ["header_1", "nav_1"]


def test_empty_element_list_has_zero_roots() -> None:
    report = as_report(validate_ir({"aspect_ratio": 1.0, "elements": []}))
    assert report.rules == {Rule.SINGLE_ROOT.value}


# ---------------------------------------------------------------- F-046 report


def test_error_report_is_json_listing_each_rule_and_element_id() -> None:
    data = load("synthetic_landing.json")
    data["elements"][2]["bbox"] = [0.45, 0.06, 0.48, 0.3]   # containment
    data["elements"][6]["bbox"] = [0.3, 0.4, 0.22, 0.08]    # overlap
    data["elements"].append({"id": "page_2", "type": "page", "bbox": [0, 0, 1, 1], "parent_id": None})
    report = as_report(validate_ir(data))
    payload = json.loads(report.to_json())
    assert payload["valid"] is False
    rules = {v["rule"] for v in payload["violations"]}
    assert rules == {"containment", "sibling_overlap", "single_root"}
    for v in payload["violations"]:
        assert isinstance(v["element_ids"], list) and v["element_ids"]
        assert isinstance(v["message"], str) and v["message"]


def test_stage_adapter_returns_contract_result() -> None:
    stage = SchemaIRValidatorStage()
    ok = stage.run(CandidateIR(data=load("synthetic_landing.json")), AppConfig())
    assert ok.valid and ok.ir is not None and ok.error_report is None
    bad = stage.run(CandidateIR(data=load("invalid_enum.json")), AppConfig())
    assert not bad.valid and bad.ir is None
    assert bad.error_report["violations"][0]["rule"] == "schema.enum"
