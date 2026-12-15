"""Milestone M1: hand-written IR → validate → layout → a11y → ``.tsx`` (no LLM involved)."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lxml import etree

from wireframe_to_code.a11y import apply_a11y
from wireframe_to_code.config import AppConfig
from wireframe_to_code.emit.emitter import emit
from wireframe_to_code.emit.toolchain import GENERATED_DIR, SRC_DIR, format_tsx, toolchain_available, typecheck
from wireframe_to_code.ir import validate_ir
from wireframe_to_code.ir.validate import ErrorReport
from wireframe_to_code.layout import build_layout_tree

FIXTURES = SRC_DIR / "tests" / "fixtures"


def build_component(ir: dict[str, Any], config: AppConfig | None = None, *, format_code: bool = False) -> str:
    """Run the deterministic core on one IR and return the ``.tsx`` source."""
    cfg = config or AppConfig()
    typed = validate_ir(ir, cfg.ir_validation)
    if isinstance(typed, ErrorReport):
        raise ValueError(f"IR failed validation: {len(typed.violations)} violation(s)")
    tree: etree._Element = apply_a11y(build_layout_tree(typed, cfg), cfg)
    code = emit(tree, cfg)
    return format_tsx(code) if format_code else code


@dataclass(frozen=True)
class FixtureSpec:
    name: str
    description: str
    ir: dict[str, Any]
    overrides: dict[str, Any] | None = None


def _load(path: Path) -> tuple[dict[str, Any], str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    ir = raw.get("ir") or (
        json.loads((path.parent / raw["ir_ref"]).read_text(encoding="utf-8")) if "ir_ref" in raw else raw
    )
    return ir, raw.get("description", "") if isinstance(raw, dict) else ""


_DESCRIPTIONS = {
    "synthetic_landing": "Landing page: header with nav, hero image beside heading, body text and primary button.",
    "form_page": "Sign-up page: nav header, h1, labelled inputs, submit button + link, images, card, list, footer.",
    "form_page_dark": "Same as form_page with dark_landmarks=True (dark header and footer).",
    "repeated_cards": "Heading followed by three identical cards (heading, text, button) and a three-item list.",
}


def fixture_specs() -> list[FixtureSpec]:
    """All M1 fixtures in a stable order: shared IR fixtures, layout fixtures, emitter fixtures."""
    specs: list[FixtureSpec] = []
    ir, _ = _load(FIXTURES / "ir" / "synthetic_landing.json")
    specs.append(FixtureSpec("synthetic_landing", _DESCRIPTIONS["synthetic_landing"], ir))
    ir, _ = _load(FIXTURES / "a11y" / "form_page.json")
    specs.append(FixtureSpec("form_page", _DESCRIPTIONS["form_page"], ir))
    specs.append(FixtureSpec("form_page_dark", _DESCRIPTIONS["form_page_dark"], ir, {"a11y": {"dark_landmarks": True}}))
    for p in sorted((FIXTURES / "layout").glob("*.json")):
        ir, desc = _load(p)
        specs.append(FixtureSpec(f"layout_{p.stem}", desc or f"Layout fixture {p.stem}.", ir))
    ir, _ = _load(FIXTURES / "emit" / "repeated_cards.json")
    specs.append(FixtureSpec("repeated_cards", _DESCRIPTIONS["repeated_cards"], ir))
    return specs


def write_fixtures(out_dir: Path = GENERATED_DIR) -> list[Path]:
    """Generate, format and write every fixture plus ``manifest.json``. Returns written ``.tsx`` paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, str]] = []
    written: list[Path] = []
    for spec in fixture_specs():
        cfg = AppConfig().with_overrides(spec.overrides)
        code = build_component(spec.ir, cfg, format_code=toolchain_available())
        path = out_dir / f"{spec.name}.tsx"
        path.write_text(code, encoding="utf-8")
        written.append(path)
        manifest.append({"name": spec.name, "description": spec.description, "file": path.name})
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return written


def main() -> int:
    paths = write_fixtures()
    print(f"wrote {len(paths)} fixtures to {GENERATED_DIR}")
    result = typecheck()
    print("tsc --strict:", "OK" if result.ok else "FAILED")
    if not result.ok:
        print(result.output)
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
