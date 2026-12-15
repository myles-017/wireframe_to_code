"""Deterministic layout planner: validated IR → lxml DOM tree with Tailwind layout classes (F-050–F-057).

Every node is a ``div`` carrying ``data-ir-id`` / ``data-ir-type`` (or ``data-synthetic="true"`` for
implicit groups), a ``data-layout`` kind and a ``class`` attribute. No text nodes are emitted at this stage; ``data-bbox``,
``data-label`` and ``data-tag`` carry IR metadata for the accessibility pass.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from lxml import etree

from wireframe_to_code.config import AppConfig, LayoutConfig
from wireframe_to_code.ir.models import IR, BBox, Element
from wireframe_to_code.ir.tree import children_map, get_root
from wireframe_to_code.ir.validate import ErrorReport, validate_ir
from wireframe_to_code.ir.vocabulary import ElementType
from wireframe_to_code.pipeline.contracts import LayoutDOM

_EPS = 1e-9

Kind = Literal["leaf", "stack", "band"]


class LayoutPlanningError(ValueError):
    """Raised when the planner receives an IR that fails schema validation."""

    def __init__(self, report: ErrorReport) -> None:
        super().__init__(f"IR failed validation: {len(report.violations)} violation(s)")
        self.report = report


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    w: float
    h: float

    @property
    def x2(self) -> float:
        return self.x + self.w

    @property
    def y2(self) -> float:
        return self.y + self.h

    @classmethod
    def from_bbox(cls, bb: BBox) -> "Box":
        return cls(bb.x, bb.y, bb.w, bb.h)

    @classmethod
    def union(cls, boxes: list["Box"]) -> "Box":
        x1 = min(b.x for b in boxes)
        y1 = min(b.y for b in boxes)
        x2 = max(b.x2 for b in boxes)
        y2 = max(b.y2 for b in boxes)
        return cls(x1, y1, x2 - x1, y2 - y1)


Item = tuple[Box, Element]


@dataclass
class PlanNode:
    """Intermediate layout node (before class derivation)."""

    element: Element | None  # None → synthetic wrapper
    box: Box
    content: Box  # box children are snapped against (box minus padding inset)
    kind: Kind = "leaf"
    children: list["PlanNode"] = field(default_factory=list)
    spans: list[tuple[int, int]] = field(default_factory=list)  # snapped child column spans
    gap_token: int | None = None
    padding: tuple[int, int] | None = None  # (x token, y token)
    grid: bool = False


def _round_half_up(v: float) -> int:
    return math.floor(v + 0.5 + _EPS)


def _lower_median(values: list[float]) -> float:
    s = sorted(values)
    return s[(len(s) - 1) // 2]


class _Planner:
    def __init__(self, ir: IR, cfg: LayoutConfig) -> None:
        self.ir = ir
        self.cfg = cfg
        self.n = cfg.grid_columns
        self.kids = children_map(ir)

    # ---- quantization (F-056) -------------------------------------------------------------
    def tier(self, frac: float) -> int:
        for bound, token in zip(self.cfg.spacing_tier_bounds, self.cfg.spacing_tier_tokens):
            if frac <= bound + _EPS:
                return token
        return self.cfg.spacing_tier_tokens[-1]

    def snap(self, box: Box, content: Box) -> tuple[int, int]:
        """Snap a box's horizontal extent to grid columns of ``content``."""
        n = self.n
        if content.w <= _EPS:
            return 0, n
        s = _round_half_up((box.x - content.x) / content.w * n)
        e = _round_half_up((box.x2 - content.x) / content.w * n)
        s = min(max(s, 0), n - 1)
        e = min(max(e, s + 1), n)
        return s, e

    # ---- tree construction ----------------------------------------------------------------
    def build_element(self, el: Element) -> PlanNode:
        box = Box.from_bbox(el.bbox)
        kids = self.kids.get(el.id, [])
        if not kids:
            return PlanNode(el, box, box)
        union = Box.union([Box.from_bbox(k.bbox) for k in kids])
        ix = max(0.0, min(union.x - box.x, box.x2 - union.x2))
        iy = max(0.0, min(union.y - box.y, box.y2 - union.y2))
        content = Box(box.x + ix, box.y + iy, max(box.w - 2 * ix, _EPS), max(box.h - 2 * iy, _EPS))
        # Padding is quantized in normalized page units (inset is already a page fraction).
        node = PlanNode(el, box, content, padding=(self.tier(ix), self.tier(iy)))
        self.arrange(node, [(Box.from_bbox(k.bbox), k) for k in kids])
        return node

    def build_group(self, items: list[Item]) -> PlanNode:
        if len(items) == 1:
            return self.build_element(items[0][1])
        u = Box.union([b for b, _ in items])
        node = PlanNode(None, u, u)
        self.arrange(node, items)
        return node

    def group_rows(self, items: list[Item]) -> list[list[Item]]:
        """F-050: cluster by vertical overlap (items pre-sorted by y, x, id)."""
        rows: list[list[Item]] = []
        cy1 = cy2 = 0.0
        for box, el in items:
            if rows:
                ov = min(cy2, box.y2) - max(cy1, box.y)
                if ov > self.cfg.row_overlap_ratio * min(box.h, cy2 - cy1):
                    rows[-1].append((box, el))
                    cy2 = max(cy2, box.y2)
                    continue
            rows.append([(box, el)])
            cy1, cy2 = box.y, box.y2
        return rows

    def group_columns(self, items: list[Item], content: Box) -> list[list[Item]]:
        """Cluster a row's items into columns by overlap of their snapped spans, ordered by x."""
        keyed = sorted(
            ((self.snap(b, content), b, el) for b, el in items),
            key=lambda t: (t[0][0], t[1].y, t[2].id),
        )
        cols: list[list[Item]] = []
        end = -1
        for (s, e), b, el in keyed:
            if cols and s < end:
                cols[-1].append((b, el))
                end = max(end, e)
            else:
                cols.append([(b, el)])
                end = e
        for col in cols:
            col.sort(key=lambda it: (it[0].y, it[0].x, it[1].id))
        return cols

    def arrange(self, node: PlanNode, items: list[Item]) -> None:
        """F-051: gap-based recursive split into a vertical stack or a horizontal band."""
        items = sorted(items, key=lambda it: (it[0].y, it[0].x, it[1].id))
        rows = self.group_rows(items)
        if len(rows) > 1:
            node.kind, groups = "stack", rows
        else:
            cols = self.group_columns(items, node.content)
            if len(cols) > 1:
                node.kind, groups = "band", cols
            else:  # cannot split on either axis → ordered stack
                node.kind, groups = "stack", [[it] for it in items]
        node.children = [self.build_group(g) for g in groups]
        node.spans = [self.snap(c.box, node.content) for c in node.children]
        if len(node.children) > 1:
            boxes = [c.box for c in node.children]
            if node.kind == "stack":
                gaps = [(b2.y - b1.y2) / node.content.h for b1, b2 in zip(boxes, boxes[1:])]
            else:
                gaps = [(b2.x - b1.x2) / node.content.w for b1, b2 in zip(boxes, boxes[1:])]
            node.gap_token = self.tier(max(0.0, _lower_median(gaps)))
        if node.kind == "band":
            tol = self.cfg.uniform_span_tolerance
            widths = [e - s for s, e in node.spans]
            gutters = [s2 - e1 for (_, e1), (s2, _) in zip(node.spans, node.spans[1:])]
            node.grid = max(widths) - min(widths) <= tol and max(gutters) - min(gutters) <= tol  # F-052

    # ---- class derivation (F-053–F-055) ---------------------------------------------------
    def fraction(self, span: int) -> str:
        if span >= self.n:
            return "full"
        g = math.gcd(span, self.n)
        return f"{span // g}/{self.n // g}"

    def container_classes(self, node: PlanNode) -> list[str]:
        bp = self.cfg.breakpoint
        cls: list[str] = []
        if node.kind == "stack":
            cls += ["flex", "flex-col"]
        elif node.kind == "band":
            if node.grid:
                cls += ["grid", "grid-cols-1", f"{bp}:grid-cols-{len(node.children)}"]
            else:
                cls += ["flex", "flex-col", f"{bp}:flex-row", f"{bp}:items-start"]
        if node.gap_token is not None:
            cls.append(f"gap-{node.gap_token}")
        if node.padding is not None:
            px, py = node.padding
            cls += [f"p-{px}"] if px == py else [f"px-{px}", f"py-{py}"]
        return cls

    def sizing_in_parent(self, parent: PlanNode, idx: int) -> list[str]:
        bp = self.cfg.breakpoint
        s, e = parent.spans[idx]
        span = e - s
        if parent.kind == "stack":
            if span >= self.n:
                return ["w-full"]
            cls = [f"w-{self.fraction(span)}"]
            if s > 0 and e == self.n:
                cls.append("self-end")
            elif s > 0 and s == self.n - e:
                cls.append("self-center")
            return cls
        if parent.grid:
            return []
        widths = [b - a for a, b in parent.spans]
        if idx == widths.index(max(widths)):
            return [f"{bp}:flex-1"]
        return [f"{bp}:w-{self.fraction(span)}"]

    def leaf_classes(self, node: PlanNode) -> list[str]:
        el = node.element
        if el is None or node.kind != "leaf" or el.type != ElementType.IMAGE:
            return []
        ratio = node.box.w / node.box.h * self.ir.aspect_ratio
        if ratio >= self.cfg.aspect_video_min:
            return ["aspect-video"]
        if ratio >= self.cfg.aspect_square_min:
            return ["aspect-square"]
        return []

    # ---- lxml rendering (F-057) -----------------------------------------------------------
    def render(self, node: PlanNode, parent: PlanNode | None = None, idx: int = 0) -> etree._Element:
        div = etree.Element("div")
        if node.element is not None:
            div.set("data-ir-id", node.element.id)
            div.set("data-ir-type", ElementType(node.element.type).value)
            # Metadata carried for the P3 accessibility pass (no text nodes are emitted here).
            bb = node.element.bbox
            div.set("data-bbox", f"{bb.x:.4f},{bb.y:.4f},{bb.w:.4f},{bb.h:.4f}")
            if node.element.label:
                div.set("data-label", node.element.label)
            if node.element.functional_tag:
                div.set("data-tag", node.element.functional_tag)
        else:
            div.set("data-synthetic", "true")
        layout = node.kind if node.kind != "band" else ("band-grid" if node.grid else "band-flex")
        div.set("data-layout", layout)
        cls = self.container_classes(node)
        if parent is not None:
            cls += self.sizing_in_parent(parent, idx)
        else:
            cls += ["w-full", "min-h-screen"]
        cls += self.leaf_classes(node)
        div.set("class", " ".join(cls))
        for i, child in enumerate(node.children):
            div.append(self.render(child, node, i))
        return div


def _coerce_ir(ir: IR | Mapping[str, Any] | str | bytes, config: AppConfig) -> IR:
    if isinstance(ir, IR):
        return ir
    result = validate_ir(ir, config.ir_validation)
    if isinstance(result, ErrorReport):
        raise LayoutPlanningError(result)
    return result


def build_layout_tree(
    ir: IR | Mapping[str, Any] | str | bytes, config: AppConfig | None = None
) -> etree._Element:
    """Plan the layout and return the lxml root element."""
    cfg = config or AppConfig()
    typed = _coerce_ir(ir, cfg)
    planner = _Planner(typed, cfg.layout)
    return planner.render(planner.build_element(get_root(typed)))


def plan_layout(ir: IR | Mapping[str, Any] | str | bytes, config: AppConfig | None = None) -> LayoutDOM:
    """``plan_layout(IR) → LayoutDOM`` (serialized lxml tree + metadata)."""
    cfg = config or AppConfig()
    root = build_layout_tree(ir, cfg)
    nodes = list(root.iter())
    return LayoutDOM(
        xml_tree=etree.tostring(root, encoding="unicode"),
        metadata={
            "grid_columns": cfg.layout.grid_columns,
            "breakpoint": cfg.layout.breakpoint,
            "breakpoint_px": cfg.layout.breakpoint_px,
            "desktop_viewport": list(cfg.layout.desktop_viewport),
            "mobile_viewport": list(cfg.layout.mobile_viewport),
            "node_count": len(nodes),
            "synthetic_count": sum(1 for n in nodes if n.get("data-synthetic") == "true"),
        },
    )


def tree_to_dict(node: etree._Element) -> dict[str, Any]:
    """Compact nested view of a layout tree (used for expected-tree fixtures)."""
    out: dict[str, Any] = (
        {"synthetic": True} if node.get("data-synthetic") == "true" else {"id": node.get("data-ir-id")}
    )
    out["layout"] = node.get("data-layout")
    out["class"] = node.get("class", "")
    out["children"] = [tree_to_dict(c) for c in node]
    return out
