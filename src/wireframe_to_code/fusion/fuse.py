"""OCR-to-element IoA assignment, confidence conflict resolution, and uncertainty marking (F-031–F-033)."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from wireframe_to_code.config import AppConfig
from wireframe_to_code.ir.models import BBox
from wireframe_to_code.ocr.models import OCRBox

_TIE_EPS = 1e-6
_NON_TEXT_CONTAINER_TYPES = frozenset({"page", "card", "list"})


@dataclass(frozen=True)
class FusionDetail:
    """Per-element record of how LLM and OCR text were fused (for previews and diagnostics)."""

    element_id: str
    element_type: str
    llm_label: str | None
    llm_confidence: float | None
    ocr_text: str | None
    ocr_confidence: float | None
    chosen_label: str | None
    source: str  # "agreed" | "ocr" | "llm" | "none"
    uncertain: bool


@dataclass
class FusionOutput:
    """Fused element dicts plus unassigned OCR boxes (for spatial fallback) and details."""

    elements: list[dict[str, Any]]
    unassigned_ocr: list[OCRBox] = field(default_factory=list)
    details: list[FusionDetail] = field(default_factory=list)


def _to_bbox(raw: Any) -> BBox:
    if isinstance(raw, BBox):
        return raw
    return BBox.model_validate(raw)


def _normalize_text(text: str | None) -> str:
    if text is None:
        return ""
    return " ".join(text.strip().split()).casefold()


def _clean_text(text: Any) -> str | None:
    if text is None:
        return None
    cleaned = " ".join(str(text).strip().split())
    return cleaned or None


def intersection_over_area(ocr_bbox: BBox, element_bbox: BBox) -> float:
    """Compute intersection(ocr, element) / area(ocr) in [0, 1] (F-031)."""
    if ocr_bbox.area <= 0.0:
        return 0.0
    return ocr_bbox.intersection_area(element_bbox) / ocr_bbox.area


def _sort_reading_order(boxes: list[OCRBox]) -> list[OCRBox]:
    """Sort OCR boxes assigned to one element in top-to-bottom, left-to-right reading order."""
    if len(boxes) <= 1:
        return list(boxes)
    # Cluster vertically overlapping boxes into lines, then sort lines top->bottom and items left->right.
    ordered = sorted(boxes, key=lambda b: (b.bbox.y + b.bbox.h / 2.0, b.bbox.x))
    lines: list[list[OCRBox]] = []
    for box in ordered:
        cy = box.bbox.y + box.bbox.h / 2.0
        placed = False
        for line in lines:
            ref = line[0]
            ref_top, ref_bot = ref.bbox.y, ref.bbox.y2
            if ref_top <= cy <= ref_bot or (box.bbox.y <= ref.bbox.y + ref.bbox.h / 2.0 <= box.bbox.y2):
                line.append(box)
                placed = True
                break
        if not placed:
            lines.append([box])
    lines.sort(key=lambda ln: min(b.bbox.y for b in ln))
    result: list[OCRBox] = []
    for line in lines:
        line.sort(key=lambda b: b.bbox.x)
        result.extend(line)
    return result


def assign_ocr_to_elements(
    elements: list[dict[str, Any]],
    ocr_boxes: list[OCRBox],
    overlap_threshold: float,
) -> tuple[dict[str, list[OCRBox]], list[OCRBox]]:
    """Assign each OCR box to the leaf/text-bearing element with highest IoA >= threshold (F-031).

    Non-leaf container elements (any element that has children in ``elements``, plus
    structural container types ``page``, ``card``, ``list``) are excluded so parent
    containers cannot steal OCR boxes from their leaf children. On IoA ties, the
    smallest-area element wins. Unassigned boxes remain available for spatial fallback (F-040).
    """
    parent_ids = {
        str(el["parent_id"])
        for el in elements
        if el.get("parent_id") is not None
    }

    candidates: list[tuple[str, BBox]] = []
    for el in elements:
        el_type = str(el.get("type", ""))
        el_id = str(el.get("id", ""))
        if not el_id or "bbox" not in el:
            continue
        if el_type in _NON_TEXT_CONTAINER_TYPES or el_id in parent_ids:
            continue
        candidates.append((el_id, _to_bbox(el["bbox"])))

    assigned: dict[str, list[OCRBox]] = {}
    unassigned: list[OCRBox] = []

    for ocr in ocr_boxes:
        best_id: str | None = None
        best_ioa = -1.0
        best_area = float("inf")

        for el_id, el_bbox in candidates:
            ioa = intersection_over_area(ocr.bbox, el_bbox)
            if ioa < overlap_threshold:
                continue
            if (
                ioa > best_ioa + _TIE_EPS
                or (abs(ioa - best_ioa) <= _TIE_EPS and el_bbox.area < best_area - _TIE_EPS)
            ):
                best_id = el_id
                best_ioa = ioa
                best_area = el_bbox.area

        if best_id is not None:
            assigned.setdefault(best_id, []).append(ocr)
        else:
            unassigned.append(ocr)

    return assigned, unassigned


def resolve_label(
    llm_label: str | None,
    llm_confidence: float | None,
    ocr_text: str | None,
    ocr_confidence: float | None,
    config: AppConfig,
) -> tuple[str | None, bool, str]:
    """Resolve final label and ``uncertain`` flag from LLM and OCR channels (F-032, F-033).

    Returns ``(chosen_label, uncertain, source)``.
    """
    f_cfg = config.ocr_fusion
    low_ocr = f_cfg.low_ocr_confidence
    low_llm = f_cfg.low_llm_confidence

    if llm_label is None and ocr_text is None:
        return None, False, "none"

    if ocr_text is None:
        eff_llm = f_cfg.default_llm_confidence if llm_confidence is None else llm_confidence
        return llm_label, eff_llm < low_llm, "llm"

    if llm_label is None:
        eff_ocr = 0.0 if ocr_confidence is None else ocr_confidence
        return ocr_text, eff_ocr < low_ocr, "ocr"

    eff_llm = f_cfg.default_llm_confidence if llm_confidence is None else llm_confidence
    eff_ocr = 0.0 if ocr_confidence is None else ocr_confidence

    # Agreement (case- and whitespace-insensitive)
    if _normalize_text(llm_label) == _normalize_text(ocr_text):
        both_low = eff_ocr < low_ocr and eff_llm < low_llm
        chosen = ocr_text if eff_ocr > eff_llm else llm_label
        return chosen, both_low, "agreed"

    # Disagreement: choose by confidence (F-032); mark uncertain if both are low (F-033)
    ocr_low = eff_ocr < low_ocr
    llm_low = eff_llm < low_llm

    if ocr_low and llm_low:
        if eff_ocr > eff_llm:
            return ocr_text, True, "ocr"
        return llm_label, True, "llm"

    if not ocr_low and llm_low:
        return ocr_text, False, "ocr"

    if ocr_low and not llm_low:
        return llm_label, False, "llm"

    # Both confident yet disagree: pick higher confidence (LLM wins exact ties)
    if eff_ocr > eff_llm:
        return ocr_text, False, "ocr"
    return llm_label, False, "llm"


def fuse_ocr_and_draft(
    draft_elements: list[dict[str, Any]],
    ocr_items: list[dict[str, Any]] | list[OCRBox],
    config: AppConfig | None = None,
) -> FusionOutput:
    """Fuse OCR text detections onto draft elements with confidence resolution (F-031–F-033)."""
    cfg = config or AppConfig()
    ocr_boxes = [
        item if isinstance(item, OCRBox) else OCRBox.model_validate(item)
        for item in ocr_items
    ]
    assigned_map, unassigned = assign_ocr_to_elements(
        draft_elements,
        ocr_boxes,
        overlap_threshold=cfg.ocr_fusion.ocr_overlap_threshold,
    )

    fused: list[dict[str, Any]] = []
    details: list[FusionDetail] = []

    for raw_el in draft_elements:
        el = copy.deepcopy(raw_el)
        el_id = str(el.get("id", ""))
        el_type = str(el.get("type", ""))

        raw_llm_conf = el.pop("llm_confidence", None)
        llm_conf = (
            max(0.0, min(1.0, float(raw_llm_conf)))
            if raw_llm_conf is not None
            else None
        )
        llm_label = _clean_text(el.get("label"))

        matched_boxes = _sort_reading_order(assigned_map.get(el_id, []))
        if matched_boxes:
            ocr_text: str | None = " ".join(b.text for b in matched_boxes)
            ocr_conf: float | None = sum(b.confidence for b in matched_boxes) / len(matched_boxes)
        else:
            ocr_text = None
            ocr_conf = None

        chosen_label, uncertain, source = resolve_label(
            llm_label=llm_label,
            llm_confidence=llm_conf,
            ocr_text=ocr_text,
            ocr_confidence=ocr_conf,
            config=cfg,
        )

        el["label"] = chosen_label
        el["uncertain"] = uncertain
        el["ocr_confidence"] = round(ocr_conf, 4) if ocr_conf is not None else None
        fused.append(el)

        if llm_label is not None or ocr_text is not None:
            details.append(
                FusionDetail(
                    element_id=el_id,
                    element_type=el_type,
                    llm_label=llm_label,
                    llm_confidence=(
                        llm_conf
                        if llm_conf is not None
                        else (cfg.ocr_fusion.default_llm_confidence if llm_label is not None else None)
                    ),
                    ocr_text=ocr_text,
                    ocr_confidence=el["ocr_confidence"],
                    chosen_label=chosen_label,
                    source=source,
                    uncertain=uncertain,
                )
            )

    return FusionOutput(elements=fused, unassigned_ocr=unassigned, details=details)


def extract_uncertain_labels(ir_data: dict[str, Any]) -> list[str]:
    """Return human-readable ``<id>: <label>`` entries for every uncertain IR element (F-033)."""
    elements = ir_data.get("elements")
    if not isinstance(elements, list):
        return []
    flagged: list[str] = []
    for el in elements:
        if isinstance(el, dict) and el.get("uncertain"):
            el_id = str(el.get("id", "?"))
            label = el.get("label") or ""
            flagged.append(f"{el_id}: {label}" if label else el_id)
    return flagged
