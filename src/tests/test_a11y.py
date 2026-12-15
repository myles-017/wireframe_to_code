"""P3 accessibility rule tests (F-060 – F-067)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from lxml import etree

from wireframe_to_code.a11y import (
    ALLOWED_COLOUR_CLASSES,
    RULES,
    VERIFIED_PAIRS,
    RuleA11yStage,
    apply_a11y,
    apply_a11y_report,
    check_a11y_dom,
    check_palette,
    verify_aa,
)
from wireframe_to_code.a11y.palette import contrast_ratio, is_colour_utility
from wireframe_to_code.config import AppConfig
from wireframe_to_code.ir.vocabulary import ELEMENT_TYPES, ElementType
from wireframe_to_code.layout import build_layout_tree, plan_layout

TESTS = Path(__file__).parent
FIX = TESTS / "fixtures"


def _ir_files() -> dict[str, dict]:
    out: dict[str, dict] = {"form_page": json.loads((FIX / "a11y" / "form_page.json").read_text())}
    out["synthetic_landing"] = json.loads((FIX / "ir" / "synthetic_landing.json").read_text())
    for p in sorted((FIX / "layout").glob("*.json")):
        fx = json.loads(p.read_text())
        ir = fx.get("ir") or json.loads((FIX / "layout" / fx["ir_ref"]).read_text())
        out[f"layout_{p.stem}"] = ir
    return out


IRS = _ir_files()


def _a11y(name: str, cfg: AppConfig | None = None) -> etree._Element:
    return apply_a11y(build_layout_tree(IRS[name], cfg), cfg)


def _by_id(root: etree._Element, ir_id: str) -> etree._Element:
    return root.xpath(f'//*[@data-ir-id="{ir_id}"]')[0]


def _mini(elements: list[dict]) -> dict:
    return {"aspect_ratio": 1.0, "elements": [{"id": "page", "type": "page", "bbox": [0, 0, 1, 1]}, *elements]}


# ---- F-067 palette ---------------------------------------------------------------------------
def test_palette_pairs_meet_aa() -> None:
    assert verify_aa() == []
    assert all(p.ratio >= p.min_ratio for p in VERIFIED_PAIRS)
    assert contrast_ratio("#ffffff", "#000000") == pytest.approx(21.0)


def test_palette_contains_q8_tokens() -> None:
    for c in (
        "bg-white", "text-slate-900", "text-slate-700", "bg-slate-50", "border-slate-300", "bg-slate-900",
        "text-white", "bg-blue-700", "hover:bg-blue-800", "text-blue-700", "border-slate-500",
    ):
        assert c in ALLOWED_COLOUR_CLASSES


def test_colour_utility_detection_and_rejection() -> None:
    assert is_colour_utility("hover:bg-blue-800") and is_colour_utility("text-red-500")
    assert is_colour_utility("bg-[#fff]") and is_colour_utility("border-t-slate-200")
    assert not any(is_colour_utility(c) for c in ("text-sm", "border", "border-2", "gap-4", "md:w-1/2", "underline"))
    bad = etree.fromstring('<div class="bg-red-500 text-slate-900 text-gray-400"/>')
    assert [v["detail"] for v in check_palette(bad)] == [
        "colour class 'bg-red-500' not in palette",
        "colour class 'text-gray-400' not in palette",
    ]


# ---- F-060 rule table ------------------------------------------------------------------------
@pytest.mark.parametrize("etype", ELEMENT_TYPES)
def test_rule_exists_for_every_vocabulary_type(etype: str) -> None:
    assert RULES[ElementType(etype)].tag


def test_rule_table_has_no_extra_types() -> None:
    assert {t.value for t in RULES} == set(ELEMENT_TYPES)


# ---- structural checks on all fixtures ---------------------------------------------------------
@pytest.mark.parametrize("name", sorted(IRS))
@pytest.mark.parametrize("dark", [False, True])
def test_fixtures_satisfy_structural_checks(name: str, dark: bool) -> None:
    cfg = AppConfig.model_validate({"a11y": {"dark_landmarks": dark}})
    assert check_a11y_dom(_a11y(name, cfg)) == []


@pytest.mark.parametrize("name", sorted(IRS))
def test_deterministic_and_pure(name: str) -> None:
    layout = build_layout_tree(IRS[name])
    before = etree.tostring(layout)
    a, b = apply_a11y(layout), apply_a11y(layout)
    assert etree.tostring(a) == etree.tostring(b)
    assert etree.tostring(layout) == before


def test_every_vocab_type_is_exercised_by_fixtures() -> None:
    seen = {n.get("data-ir-type") for name in IRS for n in _a11y(name).iter() if n.get("data-ir-type")}
    assert seen == set(ELEMENT_TYPES)


# ---- F-061 landmarks -------------------------------------------------------------------------
def test_landmarks_outside_main_and_content_wrapped() -> None:
    root = _a11y("form_page")
    assert len(root.findall(".//main")) == 1
    main = root.find(".//main")
    assert main is not None
    for tag in ("header", "nav", "footer"):
        assert root.find(f".//{tag}") is not None
        assert main.find(f".//{tag}") is None
    assert main.find(".//h1") is not None and root.tag == "div"


def test_root_becomes_main_without_landmarks() -> None:
    root = _a11y("layout_grid")
    assert root.tag == "main" and root.find(".//main") is None


def test_landmark_only_page_has_no_main() -> None:
    ir = _mini([{"id": "h", "type": "header", "bbox": [0, 0, 1, 0.2], "parent_id": "page"}])
    assert apply_a11y(build_layout_tree(ir)).find(".//main") is None


# ---- F-062 headings --------------------------------------------------------------------------
def test_heading_levels_form_page() -> None:
    root = _a11y("form_page")
    assert _by_id(root, "h_main").tag == "h1"
    assert _by_id(root, "h_card").tag == "h2"


def test_headings_never_skip_and_single_h1() -> None:
    ir = _mini(
        [
            {"id": f"h{i}", "type": "heading", "bbox": [0.05, 0.05 + i * 0.15, 0.9, 0.1], "parent_id": "page", "label": f"H{i}"}
            for i in range(4)
        ]
    )
    root = apply_a11y(build_layout_tree(ir))
    assert [h.tag for h in root.xpath("//*[@data-ir-type='heading']")] == ["h1", "h2", "h2", "h2"]


def test_nested_heading_goes_one_level_deeper() -> None:
    ir = _mini(
        [
            {"id": "h1", "type": "heading", "bbox": [0.05, 0.02, 0.9, 0.1], "parent_id": "page", "label": "A"},
            {"id": "h2", "type": "heading", "bbox": [0.05, 0.14, 0.9, 0.1], "parent_id": "page", "label": "B"},
            {"id": "c", "type": "card", "bbox": [0.05, 0.3, 0.9, 0.3], "parent_id": "page"},
            {"id": "h3", "type": "heading", "bbox": [0.1, 0.35, 0.8, 0.1], "parent_id": "c", "label": "C"},
        ]
    )
    root = apply_a11y(build_layout_tree(ir))
    assert [h.tag for h in root.xpath("//*[@data-ir-type='heading']")] == ["h1", "h2", "h3"]


# ---- F-063 / F-066 controls ------------------------------------------------------------------
def test_buttons_links_and_names() -> None:
    root = _a11y("form_page")
    sub, link = _by_id(root, "btn_submit"), _by_id(root, "btn_link")
    assert (sub.tag, sub.get("type"), sub.get("aria-label")) == ("button", "submit", "Create account")
    assert (link.tag, link.get("href"), link.get("aria-label")) == ("a", "#", "Learn more")
    assert not root.xpath("//div[@role='button' or @onclick]")


def test_unlabelled_control_gets_fallback_name_and_issue() -> None:
    ir = _mini([{"id": "b", "type": "button", "functional_tag": "primary_action", "bbox": [0.1, 0.1, 0.3, 0.1], "parent_id": "page"}])
    tree, issues = apply_a11y_report(build_layout_tree(ir))
    assert _by_id(tree, "b").get("aria-label") == "Primary action"
    assert issues == [{"element": "b", "rule": "F-066", "detail": "no label text; fallback accessible name 'primary action'"}]
    assert check_a11y_dom(tree) == []


def test_nav_items_become_named_links() -> None:
    root = _a11y("form_page")
    nav = root.find(".//nav")
    assert nav is not None and nav.get("aria-label") == "Navigation"
    assert [a.get("aria-label") for a in nav.iter("a")] == ["Home", "Pricing", "Contact"]


# ---- F-064 labels ----------------------------------------------------------------------------
def test_labels_bound_to_inputs() -> None:
    root = _a11y("form_page")
    for lbl, inp in (("lbl_name", "in_name"), ("lbl_email", "in_email")):
        label, field = _by_id(root, lbl), _by_id(root, inp)
        assert label.tag == "label" and label.get("for") == field.get("id")
        assert field.tag == "input" and field.get("aria-label") is None
    assert _by_id(root, "in_email").get("type") == "email"


def test_unbound_label_stays_paragraph_and_orphan_input_uses_aria_label() -> None:
    tree, issues = apply_a11y_report(build_layout_tree(IRS["form_page"]))
    assert _by_id(tree, "lbl_caption").tag == "p"
    assert _by_id(tree, "in_orphan").get("aria-label") == "Promo code"
    assert {"element": "in_orphan", "rule": "F-064", "detail": "no bound label; aria-label fallback used"} in issues


def test_preceding_label_preferred_then_bbox_fallback() -> None:
    ir = _mini(
        [
            {"id": "l1", "type": "label", "bbox": [0.05, 0.05, 0.4, 0.05], "parent_id": "page", "label": "A"},
            {"id": "i1", "type": "input", "bbox": [0.05, 0.12, 0.4, 0.05], "parent_id": "page"},
            {"id": "i2", "type": "input", "bbox": [0.05, 0.3, 0.4, 0.05], "parent_id": "page"},
            {"id": "l2", "type": "label", "bbox": [0.05, 0.37, 0.4, 0.05], "parent_id": "page", "label": "B"},
        ]
    )
    root = apply_a11y(build_layout_tree(ir))
    assert _by_id(root, "l1").get("for") == _by_id(root, "i1").get("id")
    assert _by_id(root, "l2").get("for") == _by_id(root, "i2").get("id")  # i2 has no free preceding label


# ---- F-065 images ----------------------------------------------------------------------------
def test_image_alt_cases() -> None:
    root = _a11y("form_page")
    assert _by_id(root, "img_hero").get("alt") == "Team photo"  # own label
    assert _by_id(root, "img_caption").get("alt") == "Our office"  # nearest unbound label
    assert _by_id(root, "img_deco").get("alt") == ""  # decorative
    ir = _mini([{"id": "im", "type": "image", "bbox": [0.1, 0.1, 0.5, 0.3], "parent_id": "page"}])
    assert _by_id(apply_a11y(build_layout_tree(ir)), "im").get("alt") == ""  # no label anywhere


# ---- lists, colours, config ------------------------------------------------------------------
def test_list_children_are_li() -> None:
    ul = _a11y("form_page").find(".//ul[@data-ir-id='list_1']")
    assert ul is not None and len(ul) == 2
    assert all(c.tag == "li" for c in ul)


def test_colour_roles() -> None:
    root = _a11y("form_page")
    classes = lambda i: set(_by_id(root, i).get("class", "").split())  # noqa: E731
    assert {"bg-white", "text-slate-900"} <= set(root.get("class", "").split())
    assert {"bg-slate-50", "text-slate-900", "border-slate-300"} <= classes("card_1")
    assert "text-slate-700" in classes("txt_card") and "text-slate-900" in classes("h_card")
    assert {"bg-blue-700", "text-white", "hover:bg-blue-800"} <= classes("btn_submit")
    assert {"text-blue-700", "underline"} <= classes("btn_link")
    assert {"bg-white", "text-slate-900", "border-slate-500"} <= classes("in_name")


def test_dark_landmarks_flag_off_by_default() -> None:
    assert AppConfig().a11y.dark_landmarks is False
    assert "bg-slate-900" not in etree.tostring(_a11y("form_page"), encoding="unicode")
    root = _a11y("form_page", AppConfig.model_validate({"a11y": {"dark_landmarks": True}}))
    header, footer = root.find(".//header"), root.find(".//footer")
    assert header is not None and footer is not None
    for el in (header, footer):
        assert {"bg-slate-900", "text-white"} <= set(el.get("class", "").split())
    nav_link = header.find(".//nav//a")
    assert nav_link is not None and "text-white" in nav_link.get("class", "")
    assert "text-slate-700" not in (_by_id(footer, "txt_footer").get("class") or "")


def test_only_palette_colours_emitted() -> None:
    for name in IRS:
        for cfg in (AppConfig(), AppConfig.model_validate({"a11y": {"dark_landmarks": True}})):
            assert check_palette(_a11y(name, cfg)) == []


# ---- stage -----------------------------------------------------------------------------------
def test_stage_adapter_roundtrip() -> None:
    cfg = AppConfig()
    out = RuleA11yStage().run(plan_layout(IRS["form_page"], cfg), cfg)
    root = etree.fromstring(out.xml_tree)
    assert check_a11y_dom(root) == []
    assert out.metadata["heading_count"] == 2
    assert out.metadata["landmarks"] == ["footer", "header", "main", "nav"]
    assert re.search(r'<label[^>]* for="in-in_name"', out.xml_tree)
