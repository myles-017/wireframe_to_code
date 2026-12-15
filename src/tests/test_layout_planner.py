"""P2 layout planner tests (F-050 – F-057)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from lxml import etree

from wireframe_to_code.config import AppConfig, LayoutConfig
from wireframe_to_code.ir import validate_ir
from wireframe_to_code.layout import (
    LayoutPlanningError,
    LxmlLayoutPlannerStage,
    build_layout_tree,
    check_class_conflicts,
    check_layout_dom,
    check_relative_sizing,
    plan_layout,
    tree_to_dict,
)
from wireframe_to_code.pipeline.orchestrator import Pipeline

LAYOUT_DIR = Path(__file__).parent / "fixtures" / "layout"
FIXTURES = sorted(p.stem for p in LAYOUT_DIR.glob("*.json"))


def _load(name: str) -> tuple[dict, dict]:
    fx = json.loads((LAYOUT_DIR / f"{name}.json").read_text(encoding="utf-8"))
    ir = fx.get("ir") or json.loads((LAYOUT_DIR / fx["ir_ref"]).read_text(encoding="utf-8"))
    return ir, fx["expected"]


def _all_classes(root: etree._Element) -> list[str]:
    return [c for n in root.iter() for c in n.get("class", "").split()]


@pytest.mark.parametrize("name", FIXTURES)
def test_fixture_matches_expected_tree(name: str) -> None:
    ir, expected = _load(name)
    assert tree_to_dict(build_layout_tree(ir)) == expected


@pytest.mark.parametrize("name", FIXTURES)
def test_dom_passes_all_rule_checks(name: str) -> None:  # F-053, F-054, F-057
    ir, _ = _load(name)
    dom = plan_layout(ir)
    typed = validate_ir(ir)
    assert check_layout_dom(dom.xml_tree, typed) == []
    root = etree.fromstring(dom.xml_tree)
    assert all(n.tag == "div" and not n.text and not n.tail for n in root.iter())
    assert not any(c.endswith("-px") or "px]" in c for c in _all_classes(root))  # no px size classes


def test_noisy_fixture_yields_clean_tree() -> None:  # F-056 / P2 done-when
    clean, _ = _load("grid")
    noisy, _ = _load("noisy_grid")
    strip = lambda x: re.sub(r' data-bbox="[^"]*"', "", x)  # noqa: E731 - raw boxes legitimately differ
    assert strip(plan_layout(clean).xml_tree) == strip(plan_layout(noisy).xml_tree)


def test_irregular_rows_grouped_and_ordered_by_x() -> None:  # F-050
    ir, _ = _load("irregular_rows")
    root = build_layout_tree(ir)
    rows = [[c.get("data-ir-id") for c in row] for row in root]
    assert rows == [["btn_a", "btn_b", "btn_c"], ["text_1", "text_2"]]


def test_stack_and_band_and_container_types() -> None:  # F-051, F-052
    assert build_layout_tree(_load("stack")[0]).get("data-layout") == "stack"
    assert build_layout_tree(_load("band_flex")[0]).get("data-layout") == "band-flex"
    layouts = {n.get("data-layout") for n in build_layout_tree(_load("irregular_rows")[0]).iter()}
    assert {"band-flex", "band-grid"} <= layouts


def test_responsive_collapse_variants() -> None:  # F-055
    for name in FIXTURES:
        for node in build_layout_tree(_load(name)[0]).iter():
            cls = node.get("class").split()
            if node.get("data-layout") == "band-flex":
                assert {"flex-col", "md:flex-row"} <= set(cls)
            if node.get("data-layout") == "band-grid":
                assert "grid-cols-1" in cls and any(c.startswith("md:grid-cols-") for c in cls)


def test_breakpoint_is_configurable() -> None:
    cfg = AppConfig(layout=LayoutConfig(breakpoint="lg"))
    xml = plan_layout(_load("band_flex")[0], cfg).xml_tree
    assert "lg:flex-row" in xml and "md:" not in xml


def test_deterministic_output() -> None:
    ir, _ = _load("landing")
    assert len({plan_layout(ir).xml_tree for _ in range(3)}) == 1


def test_synthetic_wrappers_marked() -> None:
    dom = plan_layout(_load("landing")[0])
    assert dom.metadata["synthetic_count"] == 2
    root = etree.fromstring(dom.xml_tree)
    for node in root.iter():
        if node.get("data-synthetic") == "true":
            assert node.get("data-ir-id") is None and node.get("data-ir-type") is None


def test_relative_sizing_check_flags_absolute() -> None:
    assert check_relative_sizing(["w-1/2", "md:flex-1", "w-full", "min-h-screen"]) == []
    assert check_relative_sizing(["w-[320px]", "h-12", "md:w-px", "w-64"]) == [
        "w-[320px]", "h-12", "md:w-px", "w-64",
    ]


def test_conflict_check_flags_bad_pairs() -> None:
    assert check_class_conflicts(["flex", "flex-col", "md:flex-row", "gap-4", "p-4"]) == []
    for bad in (["mt-4"], ["space-y-2"], ["gap-2", "gap-4"], ["p-4", "px-2"], ["flex", "grid"],
                ["grid-cols-2"], ["flex-col"], ["w-1/2", "w-full"]):
        assert check_class_conflicts(bad), bad


def test_dom_check_flags_text_and_bad_tags() -> None:
    assert check_layout_dom('<div data-ir-id="a" data-ir-type="page" class="">hi</div>')
    assert check_layout_dom('<span data-ir-id="a" data-ir-type="page" class=""/>')
    assert check_layout_dom("<div><div>") != []


def test_invalid_ir_raises() -> None:
    bad = {"aspect_ratio": 1.0, "elements": []}
    with pytest.raises(LayoutPlanningError):
        plan_layout(bad)


def test_layout_config_tier_validation() -> None:
    with pytest.raises(ValueError):
        LayoutConfig(spacing_tier_bounds=[0.1, 0.05], spacing_tier_tokens=[1, 2, 3])
    with pytest.raises(ValueError):
        LayoutConfig(spacing_tier_tokens=[1, 2])


def test_stage_adapter_in_pipeline() -> None:
    ir, _ = _load("landing")
    dom = LxmlLayoutPlannerStage().run(ir, AppConfig())
    assert dom.metadata["grid_columns"] == 12 and dom.metadata["breakpoint_px"] == 768
    assert Pipeline(layout_planner=LxmlLayoutPlannerStage()).layout_planner is not None
