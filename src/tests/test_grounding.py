"""Offline tests for P6 Vision-LLM grounding (F-020–F-024).

Uses fake providers and recorded/malformed JSON fixtures only — never real sketches
or live API calls.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from lxml import etree
from PIL import Image

from wireframe_to_code.a11y import apply_a11y
from wireframe_to_code.config import AppConfig, ModelCapabilities, ModelConfig, ProviderChainConfig
from wireframe_to_code.grounding import (
    FEW_SHOT_EXAMPLES,
    GroundingParseError,
    JSONRecoveryError,
    VisionGroundingStage,
    build_grounding_prompt,
    ground,
    grounding_response_schema,
    parse_draft_elements,
    recover_json,
)
from wireframe_to_code.grounding.preview import draw_ir_overlay, load_dev_sketch_paths
from wireframe_to_code.ir.models import IR
from wireframe_to_code.ir.validate import validate_ir
from wireframe_to_code.ir.vocabulary import ELEMENT_TYPES, FUNCTIONAL_TAGS
from wireframe_to_code.layout import plan_layout
from wireframe_to_code.pipeline.contracts import GrounderStage, PreprocessedImage
from wireframe_to_code.providers.chain import CallBudgetTracker, ModelChainClient
from wireframe_to_code.providers.fake import FakeProvider
from wireframe_to_code.providers.registry import ProviderRegistry

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "grounding"


def _synthetic_preprocessed_image() -> PreprocessedImage:
    buf = io.BytesIO()
    Image.new("RGB", (200, 150), (255, 255, 255)).save(buf, format="JPEG")
    return PreprocessedImage(
        image_bytes=buf.getvalue(),
        mime_type="image/jpeg",
        width=200,
        height=150,
        original_aspect_ratio=200 / 150,
    )


def _make_chain(
    *,
    response_text: str,
    supports_json_schema: bool = True,
    supports_json_mode: bool = True,
    model_id: str = "fake-vision-1",
) -> tuple[ModelChainClient, FakeProvider]:
    provider = FakeProvider(provider_name="fake", default_text=response_text)
    registry = ProviderRegistry({"fake": provider})
    chain_cfg = ProviderChainConfig(
        models=[
            ModelConfig(
                model_id=model_id,
                provider="fake",
                capabilities=ModelCapabilities(
                    supports_image=True,
                    supports_json_mode=supports_json_mode,
                    supports_json_schema=supports_json_schema,
                ),
            )
        ]
    )
    return ModelChainClient(chain_cfg, registry=registry), provider


# --- F-020: Prompt builder & single-sourced vocabulary ---


def test_prompt_single_sources_vocabulary_and_conventions() -> None:
    prompt = build_grounding_prompt(aspect_ratio=1.3333, include_few_shot=True)
    for el_type in ELEMENT_TYPES:
        assert el_type in prompt
    for tag in FUNCTIONAL_TAGS:
        assert tag in prompt
    assert "crossed" in prompt.lower() or "diagonal cross" in prompt.lower()
    assert "wavy" in prompt.lower()
    assert "1.3333" in prompt
    assert "landing_page" in prompt
    assert "sign_in_form" in prompt


def test_prompt_can_omit_few_shot_and_include_error_report() -> None:
    report = {"valid": False, "violations": [{"rule": "single_root", "element_id": None}]}
    prompt = build_grounding_prompt(include_few_shot=False, error_report=report)
    assert "Example 1" not in prompt
    assert "single_root" in prompt
    assert "Previous output failed validation" in prompt


def test_few_shot_examples_validate_against_draft_and_ir_schemas() -> None:
    assert len(FEW_SHOT_EXAMPLES) == 2
    for example in FEW_SHOT_EXAMPLES:
        raw = json.dumps(example["output"])
        parsed = parse_draft_elements(raw)
        assert len(parsed.elements) > 0
        ir_result = validate_ir({"aspect_ratio": 1.25, "elements": example["output"]["elements"]})
        assert isinstance(ir_result, IR), f"Few-shot example {example['name']} failed validate_ir: {ir_result}"


# --- F-021: Response schema ---


def test_response_schema_is_flat_and_single_sourced() -> None:
    schema = grounding_response_schema()
    schema_text = json.dumps(schema)
    assert "$ref" not in schema_text
    assert "$defs" not in schema_text
    enum_values = schema["properties"]["elements"]["items"]["properties"]["type"]["enum"]
    assert tuple(enum_values) == ELEMENT_TYPES


# --- F-022: JSON recovery parser ---


@pytest.mark.parametrize(
    ("fixture_name", "expected_count"),
    [
        ("valid_landing.json", 5),
        ("fenced_json.txt", 2),
        ("trailing_text.txt", 2),
        ("trailing_commas.txt", 2),
        ("truncated_json.txt", 2),
    ],
)
def test_recovery_parser_handles_malformed_fixtures(fixture_name: str, expected_count: int) -> None:
    raw = (FIXTURES_DIR / fixture_name).read_text(encoding="utf-8")
    parsed = parse_draft_elements(raw)
    assert len(parsed.elements) == expected_count


def test_recovery_parser_handles_braces_in_strings_and_bare_lists() -> None:
    raw_valid = (FIXTURES_DIR / "valid_landing.json").read_text(encoding="utf-8")
    parsed = parse_draft_elements(raw_valid)
    labels = {el.id: el.label for el in parsed.elements}
    assert labels["hero_h"] == "Welcome {beta}"

    bare_list = '[{"id": "root", "type": "page", "bbox": [0, 0, 1, 1], "parent_id": null, "label": null, "functional_tag": "page_root"}]'
    parsed_list = parse_draft_elements(bare_list)
    assert len(parsed_list.elements) == 1
    assert parsed_list.elements[0].id == "root"


def test_recovery_parser_handles_mid_element_truncation() -> None:
    truncated = (
        '{"elements": ['
        '{"id": "root", "type": "page", "bbox": {"x": 0, "y": 0, "w": 1, "h": 1}, "parent_id": null, "label": null, "functional_tag": "page_root"}, '
        '{"id": "broken", "type": "butt'
    )
    recovered = recover_json(truncated)
    assert isinstance(recovered, dict)
    assert len(recovered["elements"]) >= 1
    assert recovered["elements"][0]["id"] == "root"


def test_recovery_parser_fails_cleanly_on_unrecoverable_and_empty() -> None:
    unrecoverable = (FIXTURES_DIR / "unrecoverable.txt").read_text(encoding="utf-8")
    with pytest.raises(JSONRecoveryError) as exc_info:
        parse_draft_elements(unrecoverable)
    assert exc_info.value.reason == "no_json_found"

    with pytest.raises(JSONRecoveryError) as empty_exc:
        recover_json("   \n ")
    assert empty_exc.value.reason == "empty_output"


# --- F-021, F-023: ground() & VisionGroundingStage ---


def test_ground_passes_schema_when_supported_and_validates_elements() -> None:
    raw = (FIXTURES_DIR / "valid_landing.json").read_text(encoding="utf-8")
    chain, provider = _make_chain(response_text=raw, supports_json_schema=True)
    cfg = AppConfig()
    budget = CallBudgetTracker(cfg.budgets)

    result = ground(_synthetic_preprocessed_image(), chain, cfg, call_budget=budget)
    assert len(result.elements) == 5
    assert result.model_id == "fake-vision-1"
    assert result.provider == "fake"
    assert result.call_result is not None
    assert budget.used_for("initial") == 1
    assert budget.total_used == 1

    assert len(provider.calls) == 1
    req, _model, payload = provider.calls[0]
    assert req.response_schema is not None
    assert req.temperature == 0.0
    assert payload["has_schema"] is True
    assert payload["has_image"] is True


def test_ground_falls_back_to_recovery_when_model_lacks_schema_support() -> None:
    raw = (FIXTURES_DIR / "fenced_json.txt").read_text(encoding="utf-8")
    chain, provider = _make_chain(
        response_text=raw,
        supports_json_schema=False,
        supports_json_mode=False,
        model_id="google/gemma-4-31b-it:free",
    )
    result = ground(_synthetic_preprocessed_image(), chain, AppConfig())
    assert len(result.elements) == 2
    assert result.elements[1]["functional_tag"] == "form_submit"
    _req, _model, payload = provider.calls[0]
    assert payload["has_schema"] is False
    assert payload["json_mode"] is False


def test_ground_rejects_invalid_element_type_or_bbox() -> None:
    bad_enum = '{"elements": [{"id": "e1", "type": "carousel", "bbox": [0, 0, 1, 1]}]}'
    with pytest.raises(GroundingParseError) as exc1:
        parse_draft_elements(bad_enum)
    assert exc1.value.reason == "schema_validation_failed"

    bad_bbox = '{"elements": [{"id": "e1", "type": "button", "bbox": [0.8, 0.8, 0.5, 0.5]}]}'
    with pytest.raises(GroundingParseError) as exc2:
        parse_draft_elements(bad_bbox)
    assert exc2.value.reason == "schema_validation_failed"


def test_vision_grounding_stage_implements_protocol_and_reprompt_purpose() -> None:
    raw = (FIXTURES_DIR / "valid_landing.json").read_text(encoding="utf-8")
    chain, provider = _make_chain(response_text=raw)
    stage = VisionGroundingStage(client=chain)
    assert isinstance(stage, GrounderStage)

    cfg = AppConfig()
    budget = CallBudgetTracker(cfg.budgets)
    err = {"violations": [{"rule": "parent_containment", "element_id": "cta"}]}
    result = stage.run(_synthetic_preprocessed_image(), cfg, error_report=err, call_budget=budget)
    assert len(result.elements) == 5
    assert budget.used_for("schema_reprompt") == 1
    assert "parent_containment" in provider.calls[0][0].prompt


# --- F-024: Functional tags consumed by a11y (F-060) ---


def test_functional_tags_from_grounding_drive_a11y_semantics() -> None:
    raw_form = json.dumps(FEW_SHOT_EXAMPLES[1]["output"])
    parsed = parse_draft_elements(raw_form)
    ir_dict = {
        "aspect_ratio": 0.75,
        "elements": [el.model_dump(mode="python") for el in parsed.elements],
    }
    validated = validate_ir(ir_dict)
    assert isinstance(validated, IR)

    cfg = AppConfig()
    layout_dom = plan_layout(validated, cfg)
    layout_tree = etree.fromstring(layout_dom.xml_tree.encode("utf-8"))
    tree = apply_a11y(layout_tree, cfg)

    by_id = {el.get("data-ir-id"): el for el in tree.iter() if el.get("data-ir-id")}
    assert by_id["email_in"].tag == "input"
    assert by_id["email_in"].get("type") == "email"
    assert by_id["pwd_in"].get("type") == "password"
    assert by_id["submit_btn"].tag == "button"
    assert by_id["submit_btn"].get("type") == "submit"
    assert by_id["forgot_link"].tag == "a"


# --- Overlay renderer & dev-split guard (checkpoint helper) ---


def test_draw_ir_overlay_returns_rgb_image_on_synthetic_input() -> None:
    img = _synthetic_preprocessed_image()
    elements = FEW_SHOT_EXAMPLES[0]["output"]["elements"]
    overlay = draw_ir_overlay(img.image_bytes, elements)
    assert overlay.mode == "RGB"
    assert overlay.size == (img.width, img.height)


def test_preview_refuses_test_split_sketches(tmp_path: Path) -> None:
    split_file = tmp_path / "split.json"
    split_file.write_text(json.dumps({"dev": ["S01"], "test": ["S02"]}), encoding="utf-8")
    sketches_dir = tmp_path / "sketches"
    sketches_dir.mkdir()
    (sketches_dir / "S01.jpg").write_bytes(b"fake")
    (sketches_dir / "S02.jpg").write_bytes(b"fake")

    dev_items = load_dev_sketch_paths(split_file, sketches_dir, requested_ids=["S01"])
    assert dev_items == [("S01", sketches_dir / "S01.jpg")]

    with pytest.raises(ValueError, match="held-out test split"):
        load_dev_sketch_paths(split_file, sketches_dir, requested_ids=["S02"])
