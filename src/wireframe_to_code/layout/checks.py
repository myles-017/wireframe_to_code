"""Rule checks over the layout DOM: well-formedness, no text, relative sizing, no class conflicts."""

from __future__ import annotations

import re
from collections import defaultdict

from lxml import etree

from wireframe_to_code.ir.models import IR

_SIZE_RE = re.compile(r"^(?:min-|max-)?(?:w|h|size|basis)-(.+)$")
_ALLOWED_SIZE = {"full", "screen", "auto", "fit", "min", "max", "svh", "dvh", "lvh"}
_FRACTION_RE = re.compile(r"^\d+/\d+$")
_MARGIN_RE = re.compile(r"^-?(?:m|mx|my|mt|mr|mb|ml|ms|me)-|^-?space-[xy]-")
_PAD_SIDES = {
    "p": "trbl", "px": "rl", "py": "tb", "pt": "t", "pr": "r", "pb": "b", "pl": "l", "ps": "l", "pe": "r",
}
_DISPLAY = {"flex", "grid", "block", "inline-flex", "inline-grid", "hidden", "contents", "inline", "inline-block"}
_DIRECTION = {"flex-row", "flex-col", "flex-row-reverse", "flex-col-reverse"}
_FLEX = {"flex-1", "flex-auto", "flex-none", "flex-initial"}


def _split_variant(cls: str) -> tuple[str, str]:
    variant, _, base = cls.rpartition(":")
    return variant, base


def _group(base: str) -> str | None:
    if base in _DISPLAY:
        return "display"
    if base in _DIRECTION:
        return "direction"
    if base in _FLEX:
        return "flex"
    for prefix, group in (
        ("grid-cols-", "grid-cols"), ("gap-x-", "gap-x"), ("gap-y-", "gap-y"), ("gap-", "gap"),
        ("min-w-", "min-w"), ("min-h-", "min-h"), ("max-w-", "max-w"), ("max-h-", "max-h"),
        ("w-", "w"), ("h-", "h"), ("self-", "self"), ("items-", "items"), ("justify-", "justify"),
        ("aspect-", "aspect"), ("col-span-", "col-span"), ("basis-", "basis"),
    ):
        if base.startswith(prefix):
            return group
    return None


def check_relative_sizing(classes: list[str]) -> list[str]:
    """F-053: size classes must be relative (fractions, full, screen, ...), never px/fixed/arbitrary."""
    bad = []
    for cls in classes:
        _, base = _split_variant(cls)
        if "px]" in base or base.endswith("-px"):
            bad.append(cls)
            continue
        m = _SIZE_RE.match(base)
        if m and m.group(1) not in _ALLOWED_SIZE and not _FRACTION_RE.match(m.group(1)):
            bad.append(cls)
    return bad


def check_class_conflicts(classes: list[str]) -> list[str]:
    """F-054: no margins/space-* (decoupling), one class per utility group and variant, no padding overlap."""
    problems: list[str] = []
    seen: dict[tuple[str, str], list[str]] = defaultdict(list)
    sides: dict[tuple[str, str], list[str]] = defaultdict(list)
    for cls in classes:
        variant, base = _split_variant(cls)
        if _MARGIN_RE.match(base):
            problems.append(f"margin/space utility not allowed (sibling decoupling): {cls}")
            continue
        key, _, _ = base.partition("-")
        if key in _PAD_SIDES and "-" in base:
            for side in _PAD_SIDES[key]:
                sides[(variant, side)].append(cls)
            continue
        group = _group(base)
        if group:
            seen[(variant, group)].append(cls)
    for (variant, group), found in sorted(seen.items()):
        if len(found) > 1:
            problems.append(f"conflicting {group} classes{f' at {variant}' if variant else ''}: {found}")
    for (variant, side), found in sorted(sides.items()):
        if len(found) > 1:
            problems.append(f"conflicting padding on side {side!r}: {found}")
    bases = {_split_variant(c)[1] for c in classes}
    if any(b.startswith("grid-cols-") for b in bases) and "grid" not in bases:
        problems.append("grid-cols-* without grid display")
    if bases & _DIRECTION and "flex" not in bases:
        problems.append("flex direction without flex display")
    return problems


def check_layout_dom(tree: str | etree._Element, ir: IR | None = None) -> list[str]:
    """F-057 (+F-053/F-054): well-formed, div-only, text-free tree with valid attributes and classes."""
    if isinstance(tree, str):
        try:
            root = etree.fromstring(tree)
        except etree.XMLSyntaxError as exc:
            return [f"not well-formed: {exc}"]
    else:
        root = tree
    problems: list[str] = []
    ids: list[str] = []
    for node in root.iter():
        if not isinstance(node.tag, str):
            problems.append("non-element node (comment/PI) present")
            continue
        label = node.get("data-ir-id") or "synthetic"
        if node.tag != "div":
            problems.append(f"{label}: tag {node.tag!r} is not 'div'")
        if (node.text and node.text.strip()) or (node is not root and node.tail and node.tail.strip()):
            problems.append(f"{label}: text content present")
        if node.get("data-synthetic") == "true":
            if node.get("data-ir-id") is not None:
                problems.append("synthetic node carries data-ir-id")
        elif node.get("data-ir-id") is None or node.get("data-ir-type") is None:
            problems.append("node missing data-ir-id/data-ir-type")
        else:
            ids.append(node.get("data-ir-id"))
        if node.get("class") is None:
            problems.append(f"{label}: missing class attribute")
            continue
        classes = node.get("class").split()
        problems += [f"{label}: non-relative size class {c}" for c in check_relative_sizing(classes)]
        problems += [f"{label}: {p}" for p in check_class_conflicts(classes)]
    if len(ids) != len(set(ids)):
        problems.append("duplicate data-ir-id")
    if ir is not None and sorted(ids) != sorted(el.id for el in ir.elements):
        problems.append("DOM ids do not match IR element ids")
    return problems
