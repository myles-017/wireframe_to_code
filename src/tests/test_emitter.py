"""P4 emitter tests (F-070 – F-076) and Milestone M1 (deterministic core)."""

from __future__ import annotations

import hashlib
import json
import random
import re

import pytest
from lxml import etree

from wireframe_to_code.a11y import apply_a11y
from wireframe_to_code.config import AppConfig
from wireframe_to_code.emit import COMPONENT_NAME, RuleEmitterStage, emit, sort_classes
from wireframe_to_code.emit.m1 import build_component, fixture_specs, write_fixtures
from wireframe_to_code.emit.toolchain import GENERATED_DIR, WEB_DIR, format_tsx, toolchain_available, typecheck
from wireframe_to_code.layout import build_layout_tree, plan_layout
from wireframe_to_code.a11y import RuleA11yStage

SPECS = {s.name: s for s in fixture_specs()}
needs_node = pytest.mark.skipif(not toolchain_available(), reason="local Node toolchain not installed")


def _tree(name: str) -> etree._Element:
    spec = SPECS[name]
    cfg = AppConfig().with_overrides(spec.overrides)
    return apply_a11y(build_layout_tree(spec.ir, cfg), cfg)


def _code(name: str) -> str:
    spec = SPECS[name]
    return build_component(spec.ir, AppConfig().with_overrides(spec.overrides))


def _strings(root: etree._Element) -> set[str]:
    out: set[str] = set()
    for n in root.iter():
        for key in ("data-label", "alt", "aria-label"):
            if key == "data-label" and n.tag == "nav":  # nav label is split into link items
                continue
            if n.get(key, "").strip():
                out.add(n.get(key, "").strip())
    return out


def test_all_fixture_kinds_present() -> None:
    assert {"synthetic_landing", "form_page", "form_page_dark", "repeated_cards"} <= set(SPECS)
    assert len(SPECS) == 10


# ---- F-070 / F-071 / F-072 ---------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(SPECS))
def test_component_shape(name: str) -> None:
    code = _code(name)
    assert "export interface Props {" in code
    assert "export const defaultProps: Props = {" in code
    assert f"export default function {COMPONENT_NAME}(props: Partial<Props> = {{}})" in code
    assert "...defaultProps, ...props" in code


@pytest.mark.parametrize("name", sorted(SPECS))
def test_no_literal_user_text_in_jsx(name: str) -> None:
    code = _code(name)
    jsx = code[code.index("\nfunction ") if "\nfunction " in code else code.index("export default function") :]
    assert re.findall(r"(?<![=/])>([^<>{}]*[^\s<>{}][^<>{}]*)<", jsx) == []  # no bare text nodes
    assert re.findall(r'(?:alt|aria-label)="[^"]+"', jsx) == []  # no literal alt / aria-label
    for s in _strings(_tree(name)):
        assert _lit_free(jsx, s)
        assert json.dumps(s, ensure_ascii=False) in code  # but every string is in defaultProps


def _lit_free(jsx: str, s: str) -> bool:
    return f">{s}<" not in jsx and f'"{s}"' not in jsx


def test_jsx_attribute_mapping() -> None:
    code = _code("form_page")
    assert " htmlFor=" in code and " className=" in code
    assert not re.search(r"\sfor=", code) and not re.search(r"\sclass=", code)
    assert "data-bbox" not in code and "data-label" not in code


def test_images_use_inline_svg_placeholder_src() -> None:
    code = _code("form_page")
    assert code.count("const PLACEHOLDER_SRC = ") == 1 and 'src="http' not in code
    assert code.count("src={PLACEHOLDER_SRC}") == code.count("<img")
    assert "data:image/svg+xml," in code
    assert "PLACEHOLDER_SRC" not in _code("layout_stack")  # no images → no constant


def test_input_label_ids_match_in_emitted_code() -> None:
    code = _code("form_page")
    assert 'id="in-in_name"' in code and 'htmlFor="in-in_name"' in code


# ---- F-073 repeated structures ---------------------------------------------------------------------
def test_repeated_cards_become_one_component_and_typed_array() -> None:
    code = _code("repeated_cards")
    assert code.count("function Card(") == 1
    assert "cardItems: CardData[];" in code
    assert "{p.cardItems.map((item) => (" in code
    assert code.count('id: "card_') == 3 and "<Card key={item.id} item={item} />" in code
    assert "listItemItems: ListItemData[];" in code and code.count("function ListItem(") == 1


def test_empty_grid_cards_are_extracted() -> None:
    code = _code("layout_grid")
    assert code.count("function Card(") == 1 and "cardItems: CardData[];" in code


def test_non_identical_siblings_are_not_merged() -> None:
    code = _code("layout_stack")
    assert "function Card(" not in code


# ---- F-074 class order -----------------------------------------------------------------------------
def test_class_order_is_canonical_regardless_of_input_order() -> None:
    classes = "md:flex-1 text-slate-900 gap-4 flex flex-col p-2 w-full bg-white hover:bg-blue-800 md:w-1/2".split()
    expected = sort_classes(classes)
    assert expected[:3] == ["flex", "flex-col", "gap-4"]
    assert expected[-3:] == ["md:w-1/2", "md:flex-1", "hover:bg-blue-800"] or expected.index("md:w-1/2") > expected.index("bg-white")
    rng = random.Random(7)
    for _ in range(20):
        shuffled = classes[:]
        rng.shuffle(shuffled)
        assert sort_classes(shuffled) == expected


def test_shuffled_dom_classes_give_identical_output() -> None:
    tree = _tree("form_page")
    before = emit(tree)
    rng = random.Random(3)
    for n in tree.iter():
        cls = n.get("class", "").split()
        rng.shuffle(cls)
        if cls:
            n.set("class", " ".join(cls))
    assert emit(tree) == before


# ---- F-076 determinism -----------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(SPECS))
def test_byte_identical_output(name: str) -> None:
    a, b = _code(name), _code(name)
    assert hashlib.sha256(a.encode()).hexdigest() == hashlib.sha256(b.encode()).hexdigest()


# ---- F-075 strict tsc + formatter (needs local Node) -------------------------------------------------
@needs_node
def test_strict_tsc_zero_errors_on_all_fixtures() -> None:
    assert '"strict": true' in (WEB_DIR / "tsconfig.json").read_text()
    write_fixtures(GENERATED_DIR)
    res = typecheck()
    assert res.ok, res.output


@needs_node
@pytest.mark.parametrize("name", sorted(SPECS))
def test_formatter_is_idempotent(name: str) -> None:
    once = format_tsx(_code(name))
    assert format_tsx(once) == once


@needs_node
def test_generated_files_are_up_to_date() -> None:
    write_fixtures(GENERATED_DIR)
    for name in SPECS:
        spec = SPECS[name]
        cfg = AppConfig().with_overrides(spec.overrides)
        fresh = build_component(spec.ir, cfg, format_code=True)
        assert (GENERATED_DIR / f"{name}.tsx").read_text() == fresh
    manifest = json.loads((GENERATED_DIR / "manifest.json").read_text())
    assert [m["name"] for m in manifest] == list(SPECS)


# ---- M1: IR → validate → layout → a11y → .tsx (no LLM) ------------------------------------------------
def test_m1_pipeline_stages_compose() -> None:
    cfg = AppConfig()
    ir = SPECS["repeated_cards"].ir
    dom = RuleA11yStage().run(plan_layout(ir, cfg), cfg)
    comp = RuleEmitterStage().run(dom, ir, cfg)
    assert comp.component_name == COMPONENT_NAME
    assert "export default function GeneratedWireframe" in comp.tsx_code
    assert comp.tsx_code == RuleEmitterStage().run(dom, ir, cfg).tsx_code


def test_m1_rejects_invalid_ir() -> None:
    with pytest.raises(ValueError):
        build_component({"aspect_ratio": 1.0, "elements": []})
