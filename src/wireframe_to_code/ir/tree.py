"""Lightweight tree views over the flat IR element list."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from wireframe_to_code.ir.models import IR, Element


def children_map(ir: IR) -> dict[str | None, list[Element]]:
    """Map ``parent_id`` → children, preserving input order."""
    out: dict[str | None, list[Element]] = {}
    for el in ir.elements:
        out.setdefault(el.parent_id, []).append(el)
    return out


def get_root(ir: IR) -> Element:
    roots = [el for el in ir.elements if el.parent_id is None]
    if len(roots) != 1:
        raise ValueError(f"expected exactly one root, found {len(roots)}")
    return roots[0]


def iter_depth_first(ir: IR) -> Iterator[tuple[Element, int]]:
    """Yield ``(element, depth)`` pre-order from the root (root depth = 0)."""
    kids = children_map(ir)
    stack: list[tuple[Element, int]] = [(get_root(ir), 0)]
    while stack:
        el, depth = stack.pop()
        yield el, depth
        for child in reversed(kids.get(el.id, [])):
            stack.append((child, depth + 1))


def tree_depth(ir: IR) -> int:
    return max(depth for _, depth in iter_depth_first(ir))


def to_nested(ir: IR) -> dict[str, Any]:
    """Nested ``children`` dict view (for display / later stages)."""
    kids = children_map(ir)

    def build(el: Element) -> dict[str, Any]:
        node = el.model_dump(mode="json", exclude={"parent_id"})
        node["children"] = [build(c) for c in kids.get(el.id, [])]
        return node

    return build(get_root(ir))
