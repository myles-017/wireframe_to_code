"""IR post-processing: class-wise NMS, spatial fallback, and box/depth pruning (F-040, F-041)."""

from __future__ import annotations

import copy
from typing import Any

from wireframe_to_code.config import AppConfig
from wireframe_to_code.fusion.fuse import intersection_over_area
from wireframe_to_code.ir.models import BBox
from wireframe_to_code.ocr.models import OCRBox

_EPS = 1e-9
_CONTAINER_TYPES = frozenset({"page", "header", "nav", "footer", "card", "list"})


def _to_bbox(raw: Any) -> BBox:
    if isinstance(raw, BBox):
        return raw
    return BBox.model_validate(raw)


def bbox_iou(a: BBox, b: BBox) -> float:
    """Intersection-over-Union of two normalized bounding boxes in [0, 1]."""
    inter = a.intersection_area(b)
    if inter <= 0.0:
        return 0.0
    union = a.area + b.area - inter
    return inter / union if union > _EPS else 0.0


def _contains(parent: BBox, child: BBox, tol: float) -> bool:
    return (
        child.x >= parent.x - tol
        and child.y >= parent.y - tol
        and child.x2 <= parent.x2 + tol
        and child.y2 <= parent.y2 + tol
    )


def _element_score(el: dict[str, Any], default_llm_conf: float) -> float:
    ocr_conf = el.get("ocr_confidence")
    if isinstance(ocr_conf, (int, float)):
        return float(ocr_conf)
    if el.get("label"):
        return default_llm_conf
    return default_llm_conf * 0.5


def apply_classwise_nms(
    elements: list[dict[str, Any]],
    config: AppConfig | None = None,
) -> list[dict[str, Any]]:
    """Remove duplicate same-class boxes via class-wise NMS and reparent children (F-040)."""
    cfg = config or AppConfig()
    iou_thresh = cfg.ir_validation.nms_iou_threshold
    default_llm = cfg.ocr_fusion.default_llm_confidence

    work = [copy.deepcopy(el) for el in elements]
    by_class: dict[str, list[int]] = {}
    for idx, el in enumerate(work):
        el_type = str(el.get("type", ""))
        if el_type == "page" or el.get("parent_id") is None:
            continue
        by_class.setdefault(el_type, []).append(idx)

    suppressed: dict[str, str] = {}  # dropped_id -> kept_id
    dropped_indices: set[int] = set()

    for indices in by_class.values():
        if len(indices) <= 1:
            continue
        # Higher score -> has label -> larger area -> earlier index wins
        ordered = sorted(
            indices,
            key=lambda i: (
                -_element_score(work[i], default_llm),
                0 if work[i].get("label") else 1,
                -_to_bbox(work[i]["bbox"]).area,
                i,
            ),
        )
        kept_indices: list[int] = []
        for idx in ordered:
            cur_box = _to_bbox(work[idx]["bbox"])
            merged_into: int | None = None
            for k_idx in kept_indices:
                k_box = _to_bbox(work[k_idx]["bbox"])
                if bbox_iou(cur_box, k_box) >= iou_thresh:
                    merged_into = k_idx
                    break
            if merged_into is not None:
                dropped_indices.add(idx)
                kept_el = work[merged_into]
                drop_el = work[idx]
                suppressed[str(drop_el["id"])] = str(kept_el["id"])
                # Preserve label/confidence if kept box lacked one
                if not kept_el.get("label") and drop_el.get("label"):
                    kept_el["label"] = drop_el["label"]
                    kept_el["ocr_confidence"] = drop_el.get("ocr_confidence")
                    kept_el["uncertain"] = bool(drop_el.get("uncertain", False))
            else:
                kept_indices.append(idx)

    # Resolve transitive suppression chains and reparent children
    def _resolve_target(el_id: str) -> str:
        seen: set[str] = set()
        cur = el_id
        while cur in suppressed and cur not in seen:
            seen.add(cur)
            cur = suppressed[cur]
        return cur

    kept_elements: list[dict[str, Any]] = []
    for idx, el in enumerate(work):
        if idx in dropped_indices:
            continue
        pid = el.get("parent_id")
        if pid is not None and str(pid) in suppressed:
            new_pid = _resolve_target(str(pid))
            if new_pid != str(el.get("id")):
                el["parent_id"] = new_pid
        kept_elements.append(el)

    return kept_elements


def apply_spatial_fallback(
    elements: list[dict[str, Any]],
    unassigned_ocr: list[OCRBox],
    config: AppConfig | None = None,
) -> list[dict[str, Any]]:
    """Recover missed text elements from unassigned high-confidence OCR boxes (F-040)."""
    if not unassigned_ocr:
        return [copy.deepcopy(el) for el in elements]

    cfg = config or AppConfig()
    min_area = cfg.ir_validation.spatial_fallback_min_area_ratio
    low_ocr = cfg.ocr_fusion.low_ocr_confidence
    overlap_thresh = cfg.ocr_fusion.ocr_overlap_threshold
    tol = cfg.ir_validation.parent_containment_tolerance

    result = [copy.deepcopy(el) for el in elements]
    existing_ids = {str(el.get("id", "")) for el in result}
    root_id: str | None = None
    for el in result:
        if el.get("parent_id") is None or el.get("type") == "page":
            root_id = str(el["id"])
            break

    occupied_leaf_boxes = [
        _to_bbox(el["bbox"])
        for el in result
        if el.get("type") not in _CONTAINER_TYPES and "bbox" in el
    ]

    counter = 1
    for ocr in unassigned_ocr:
        if ocr.confidence < low_ocr:
            continue
        if ocr.bbox.area < min_area:
            continue
        if any(intersection_over_area(ocr.bbox, b) >= overlap_thresh for b in occupied_leaf_boxes):
            continue

        # Assign smallest enclosing element as parent, falling back to root
        parent_id = root_id
        best_area = float("inf")
        for el in result:
            if "bbox" not in el:
                continue
            el_box = _to_bbox(el["bbox"])
            if _contains(el_box, ocr.bbox, tol) and el_box.area < best_area:
                best_area = el_box.area
                parent_id = str(el["id"])

        new_id = f"ocr_fallback_{counter}"
        while new_id in existing_ids:
            counter += 1
            new_id = f"ocr_fallback_{counter}"
        counter += 1
        existing_ids.add(new_id)

        result.append(
            {
                "id": new_id,
                "type": "text",
                "bbox": ocr.bbox.model_dump(mode="python"),
                "parent_id": parent_id,
                "label": ocr.text,
                "functional_tag": "body_copy",
                "uncertain": False,
                "ocr_confidence": round(ocr.confidence, 4),
            }
        )
        occupied_leaf_boxes.append(ocr.bbox)

    return result


def prune_ir_elements(
    elements: list[dict[str, Any]],
    config: AppConfig | None = None,
) -> list[dict[str, Any]]:
    """Discard non-root boxes below ``min_box_area_ratio`` or deeper than ``max_tree_depth`` (F-041)."""
    cfg = config or AppConfig()
    min_area = cfg.ir_validation.min_box_area_ratio
    max_depth = cfg.ir_validation.max_tree_depth

    work = [copy.deepcopy(el) for el in elements]

    # Step 1: area pruning (reparent children of pruned nodes upward so valid descendants survive)
    parent_by_id: dict[str, str | None] = {
        str(el["id"]): el.get("parent_id") for el in work if "id" in el
    }
    area_dropped: set[str] = set()
    for el in work:
        if el.get("parent_id") is None or el.get("type") == "page":
            continue
        if _to_bbox(el["bbox"]).area < min_area:
            area_dropped.add(str(el["id"]))

    def _nearest_kept_ancestor(pid: str | None) -> str | None:
        seen: set[str] = set()
        cur = pid
        while cur is not None and cur in area_dropped and cur not in seen:
            seen.add(cur)
            cur = parent_by_id.get(cur)
        return cur

    after_area: list[dict[str, Any]] = []
    for el in work:
        el_id = str(el["id"])
        if el_id in area_dropped:
            continue
        if el.get("parent_id") in area_dropped:
            el["parent_id"] = _nearest_kept_ancestor(el.get("parent_id"))
        after_area.append(el)

    # Step 2: depth pruning (root has depth 0, matching ir/tree.py:tree_depth)
    by_id: dict[str, dict[str, Any]] = {str(el["id"]): el for el in after_area}

    def _depth(el_id: str) -> int:
        depth = 0
        seen: set[str] = {el_id}
        cur = by_id.get(el_id)
        while cur is not None and cur.get("parent_id") is not None:
            pid = str(cur["parent_id"])
            if pid in seen or pid not in by_id:
                break
            seen.add(pid)
            depth += 1
            cur = by_id[pid]
        return depth

    pruned: list[dict[str, Any]] = []
    for el in after_area:
        if el.get("parent_id") is None or el.get("type") == "page":
            pruned.append(el)
            continue
        if _depth(str(el["id"])) <= max_depth:
            pruned.append(el)

    return pruned


def postprocess_elements(
    elements: list[dict[str, Any]],
    unassigned_ocr: list[OCRBox] | None = None,
    config: AppConfig | None = None,
) -> list[dict[str, Any]]:
    """Run F-040 (class-wise NMS + spatial fallback) followed by F-041 (area & depth pruning)."""
    cfg = config or AppConfig()
    after_nms = apply_classwise_nms(elements, config=cfg)
    after_fallback = apply_spatial_fallback(after_nms, unassigned_ocr or [], config=cfg)
    return prune_ir_elements(after_fallback, config=cfg)
