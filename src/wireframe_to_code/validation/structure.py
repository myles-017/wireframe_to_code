"""Structure alignment checks: per-element IoU and DOM similarity (F-083)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from lxml import etree

from wireframe_to_code.a11y.apply import apply_a11y
from wireframe_to_code.config import AppConfig
from wireframe_to_code.ir.models import IR
from wireframe_to_code.layout.planner import plan_layout
from wireframe_to_code.pipeline.contracts import EmittedComponent
from wireframe_to_code.validation.models import RenderedBox

BoxTuple = tuple[float, float, float, float]


def _extract_bbox(raw: Any) -> BoxTuple | None:
    if isinstance(raw, Mapping):
        if all(k in raw for k in ("x", "y", "w", "h")):
            return (float(raw["x"]), float(raw["y"]), float(raw["w"]), float(raw["h"]))
        return None
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) == 4:
        return (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
    return None


def bbox_iou(box_a: BoxTuple, box_b: BoxTuple) -> float:
    """Compute standard 2D intersection-over-union for two ``[x, y, w, h]`` boxes."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    if aw <= 0.0 or ah <= 0.0 or bw <= 0.0 or bh <= 0.0:
        return 0.0

    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0

    union = (aw * ah) + (bw * bh) - inter
    return inter / union if union > 0.0 else 0.0


def compute_iou_table(
    ir: Mapping[str, Any],
    element_boxes: Mapping[str, RenderedBox],
) -> tuple[dict[str, float], float]:
    """Compute per-element IoU against IR boxes plus mean IoU over non-root elements (F-083)."""
    raw_elements = ir.get("elements")
    if not isinstance(raw_elements, Sequence):
        return {}, 0.0

    iou_table: dict[str, float] = {}
    non_page_scores: list[float] = []

    for el in raw_elements:
        if not isinstance(el, Mapping):
            continue
        el_id = el.get("id")
        ir_bbox = _extract_bbox(el.get("bbox"))
        if not isinstance(el_id, str) or not el_id or ir_bbox is None:
            continue

        rendered = element_boxes.get(el_id)
        if rendered is None:
            score = 0.0
        else:
            score = bbox_iou(
                ir_bbox,
                (rendered.norm_x, rendered.norm_y, rendered.norm_w, rendered.norm_h),
            )
        rounded = round(score, 4)
        iou_table[el_id] = rounded
        if el.get("type") != "page":
            non_page_scores.append(score)

    scores_for_mean = non_page_scores if non_page_scores else list(iou_table.values())
    mean_iou = sum(scores_for_mean) / len(scores_for_mean) if scores_for_mean else 0.0
    return iou_table, round(mean_iou, 4)


def _node_key(node: etree._Element) -> str:
    tag = etree.QName(node.tag).localname if isinstance(node.tag, str) else str(node.tag)
    ir_id = node.get("data-ir-id")
    return f"{tag}[{ir_id}]" if ir_id else tag


def _dom_signature(xml_text: str) -> Counter[tuple[str, ...]]:
    sig: Counter[tuple[str, ...]] = Counter()
    if not xml_text.strip():
        return sig
    root = etree.fromstring(xml_text.encode("utf-8"))
    for node in root.iter():
        key = _node_key(node)
        sig[("node", key)] += 1
        children = [c for c in node if isinstance(c.tag, str)]
        for child in children:
            sig[("edge", key, _node_key(child))] += 1
        for prev_child, next_child in zip(children, children[1:]):
            sig[("sib", _node_key(prev_child), _node_key(next_child))] += 1
    return sig


def compute_dom_similarity(rendered_xml: str, reference_xml: str) -> float:
    """Compute Sørensen–Dice similarity in [0, 1] over DOM nodes, edges, and sibling pairs."""
    if not rendered_xml.strip() and not reference_xml.strip():
        return 1.0
    if not rendered_xml.strip() or not reference_xml.strip():
        return 0.0

    try:
        sig_a = _dom_signature(rendered_xml)
        sig_b = _dom_signature(reference_xml)
    except etree.XMLSyntaxError:
        return 0.0

    total = sum(sig_a.values()) + sum(sig_b.values())
    if total == 0:
        return 1.0
    overlap = sum((sig_a & sig_b).values())
    return round((2.0 * overlap) / total, 4)


def resolve_reference_dom(
    component: EmittedComponent,
    ir: Mapping[str, Any],
    config: AppConfig,
) -> str | None:
    """Return the accessible/planner DOM XML string for structural comparison."""
    if component.accessible_dom_xml:
        return component.accessible_dom_xml
    if not isinstance(ir.get("elements"), list) or "aspect_ratio" not in ir:
        return None
    try:
        validated = IR.model_validate(ir)
    except Exception:
        return None
    layout_dom = plan_layout(validated, config)
    accessible_tree = apply_a11y(etree.fromstring(layout_dom.xml_tree.encode("utf-8")), config)
    return etree.tostring(accessible_tree, encoding="unicode")
