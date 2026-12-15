"""Zero-LLM deterministic IR and rule-table fixes for known WCAG axe rules (F-091)."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, Field

from wireframe_to_code.a11y.rules import DECORATIVE_TAGS
from wireframe_to_code.config import AppConfig
from wireframe_to_code.ir.models import IR
from wireframe_to_code.ir.validate import validate_ir
from wireframe_to_code.repair.diagnosis import DefectCause, DiagnosisReport


class DeterministicFixResult(BaseModel):
    """Outcome of zero-LLM deterministic repairs prior to any LLM budget expenditure."""

    applied: bool = False
    ir: dict[str, Any]
    config_overrides: dict[str, Any] = Field(default_factory=dict)
    affected_ids: list[str] = Field(default_factory=list)
    actions: list[str] = Field(default_factory=list)


def _humanize_identifier(raw: str, fallback: str) -> str:
    cleaned = raw.replace("-", " ").replace("_", " ").strip()
    for suffix in (" input", " img", " image", " field"):
        if cleaned.lower().endswith(suffix) and len(cleaned) > len(suffix):
            cleaned = cleaned[: -len(suffix)].strip()
    if not cleaned:
        return fallback
    return cleaned[:1].upper() + cleaned[1:]


def _extract_bbox_dict(raw: Any) -> dict[str, float] | None:
    if isinstance(raw, Mapping) and all(k in raw for k in ("x", "y", "w", "h")):
        return {
            "x": float(raw["x"]),
            "y": float(raw["y"]),
            "w": float(raw["w"]),
            "h": float(raw["h"]),
        }
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) == 4:
        return {
            "x": float(raw[0]),
            "y": float(raw[1]),
            "w": float(raw[2]),
            "h": float(raw[3]),
        }
    return None


def _unique_element_id(base: str, existing: set[str]) -> str:
    if base not in existing:
        return base
    idx = 2
    while f"{base}_{idx}" in existing:
        idx += 1
    return f"{base}_{idx}"


def apply_deterministic_fixes(
    ir: Mapping[str, Any],
    diagnosis: DiagnosisReport,
    config: AppConfig | None = None,
) -> DeterministicFixResult:
    """Apply zero-LLM deterministic IR/rule fixes for missing alt, unlabeled input, and contrast (F-091)."""
    cfg = config or AppConfig()
    ir_copy: dict[str, Any] = copy.deepcopy(dict(ir))
    raw_elements = ir_copy.get("elements")
    if not isinstance(raw_elements, Sequence) or isinstance(raw_elements, (str, bytes)):
        return DeterministicFixResult(applied=False, ir=ir_copy)

    elements: list[dict[str, Any]] = [dict(el) for el in raw_elements if isinstance(el, Mapping)]
    ir_copy["elements"] = elements
    by_id: dict[str, dict[str, Any]] = {
        str(el["id"]): el for el in elements if isinstance(el.get("id"), str)
    }

    affected_ids: list[str] = []
    actions: list[str] = []
    config_overrides: dict[str, Any] = {}

    def _mark_affected(eid: str) -> None:
        if eid and eid not in affected_ids:
            affected_ids.append(eid)

    det_defects = [d for d in diagnosis.defects if d.deterministic]
    if not det_defects:
        return DeterministicFixResult(applied=False, ir=ir_copy)

    # 1. Missing alt text on images (F-091: image-alt, role-img-alt, input-image-alt, svg-img-alt).
    alt_defects = [
        d for d in det_defects if d.cause == DefectCause.DETERMINISTIC_A11Y_MISSING_ALT
    ]
    if alt_defects:
        target_img_ids: list[str] = []
        for d in alt_defects:
            for eid in d.element_ids:
                if eid in by_id and by_id[eid].get("type") == "image" and eid not in target_img_ids:
                    target_img_ids.append(eid)
        if not target_img_ids:
            for el in elements:
                if el.get("type") == "image":
                    eid = str(el.get("id", ""))
                    has_kids = any(c.get("parent_id") == eid for c in elements)
                    has_label = bool(str(el.get("label") or "").strip())
                    is_dec = str(el.get("functional_tag") or "") in DECORATIVE_TAGS
                    if eid and (has_kids or (not has_label and not is_dec)):
                        target_img_ids.append(eid)

        for img_id in target_img_ids:
            img_el = by_id[img_id]
            ftag = str(img_el.get("functional_tag") or "").strip()

            # Reparent accidental child elements out of <img> if geometrically valid.
            img_children = [c for c in elements if c.get("parent_id") == img_id]
            if img_children and img_el.get("parent_id") is not None:
                trial_ir = copy.deepcopy(ir_copy)
                for c in trial_ir["elements"]:
                    if c.get("parent_id") == img_id:
                        c["parent_id"] = img_el["parent_id"]
                if isinstance(validate_ir(trial_ir, cfg.ir_validation), IR):
                    ir_copy = trial_ir
                    elements = ir_copy["elements"]
                    by_id = {str(el["id"]): el for el in elements if isinstance(el.get("id"), str)}
                    img_el = by_id[img_id]

            if ftag in DECORATIVE_TAGS:
                img_el["functional_tag"] = "decorative"
                img_el["label"] = None
                _mark_affected(img_id)
                actions.append(f"missing_alt:{img_id}->decorative_empty_alt")
            else:
                cur_label = str(img_el.get("label") or "").strip()
                if not cur_label:
                    derived_alt = _humanize_identifier(ftag or img_id, "Image placeholder")
                    img_el["label"] = derived_alt
                    if not ftag:
                        img_el["functional_tag"] = "content_image"
                    _mark_affected(img_id)
                    actions.append(f"missing_alt:{img_id}->alt={derived_alt!r}")

    # 2. Unlabeled form inputs (F-091: label, select-name, aria-input-field-name, form-field-multiple-labels).
    label_defects = [
        d for d in det_defects if d.cause == DefectCause.DETERMINISTIC_A11Y_UNLABELED_INPUT
    ]
    if label_defects:
        multiple_label_rules = {
            eid
            for d in label_defects
            if d.rule_id == "form-field-multiple-labels"
            for eid in d.element_ids
        }
        target_inp_ids: list[str] = []
        for d in label_defects:
            for eid in d.element_ids:
                if eid in by_id and by_id[eid].get("type") == "input" and eid not in target_inp_ids:
                    target_inp_ids.append(eid)
        if not target_inp_ids:
            for el in elements:
                if el.get("type") == "input":
                    eid = str(el.get("id", ""))
                    parent = el.get("parent_id")
                    has_sibling_label = any(
                        sib.get("type") == "label" and sib.get("parent_id") == parent
                        for sib in elements
                    )
                    if eid and (not has_sibling_label or not str(el.get("label") or "").strip()):
                        target_inp_ids.append(eid)

        for inp_id in target_inp_ids:
            inp_el = by_id[inp_id]
            parent_id = inp_el.get("parent_id")
            ftag = str(inp_el.get("functional_tag") or "").strip()
            cur_label = str(inp_el.get("label") or "").strip()
            derived_label = cur_label or _humanize_identifier(ftag or inp_id, "Input field")

            if inp_id in multiple_label_rules:
                sib_labels = [
                    el
                    for el in elements
                    if el.get("type") == "label" and el.get("parent_id") == parent_id
                ]
                for extra_lb in sib_labels[1:]:
                    extra_lb["type"] = "text"
                    _mark_affected(str(extra_lb.get("id", "")))
                inp_el["label"] = derived_label
                _mark_affected(inp_id)
                actions.append(f"multiple_labels:{inp_id}->deduplicated")
                continue

            # Ensure the input itself always has an explicit non-empty label.
            inp_el["label"] = derived_label
            _mark_affected(inp_id)

            has_unbound_sibling_label = any(
                sib.get("type") == "label"
                and sib.get("parent_id") == parent_id
                and bool(str(sib.get("label") or "").strip())
                for sib in elements
            )
            bbox = _extract_bbox_dict(inp_el.get("bbox"))
            inserted_bound_label = False

            # Insert a preceding bound <label> element inside inp's vertical footprint if valid.
            if not has_unbound_sibling_label and bbox is not None and parent_id is not None:
                lb_h = round(bbox["h"] * 0.35, 6)
                in_y = round(bbox["y"] + bbox["h"] * 0.40, 6)
                in_h = round(bbox["h"] * 0.60, 6)
                min_area = cfg.ir_validation.min_box_area_ratio
                if lb_h > 0 and in_h > 0 and (bbox["w"] * lb_h) >= min_area and (bbox["w"] * in_h) >= min_area:
                    new_lb_id = _unique_element_id(f"{inp_id}_label", set(by_id.keys()))
                    trial_ir = copy.deepcopy(ir_copy)
                    trial_els = trial_ir["elements"]
                    inp_idx = next(
                        i for i, item in enumerate(trial_els) if item.get("id") == inp_id
                    )
                    trial_els[inp_idx]["bbox"] = {
                        "x": bbox["x"],
                        "y": in_y,
                        "w": bbox["w"],
                        "h": in_h,
                    }
                    trial_els.insert(
                        inp_idx,
                        {
                            "id": new_lb_id,
                            "type": "label",
                            "bbox": {
                                "x": bbox["x"],
                                "y": bbox["y"],
                                "w": bbox["w"],
                                "h": lb_h,
                            },
                            "parent_id": parent_id,
                            "label": derived_label,
                            "functional_tag": "input_label",
                            "uncertain": False,
                            "ocr_confidence": None,
                        },
                    )
                    if isinstance(validate_ir(trial_ir, cfg.ir_validation), IR):
                        ir_copy = trial_ir
                        elements = ir_copy["elements"]
                        by_id = {
                            str(el["id"]): el for el in elements if isinstance(el.get("id"), str)
                        }
                        _mark_affected(new_lb_id)
                        actions.append(f"unlabeled_input:{inp_id}->inserted_label:{new_lb_id}")
                        inserted_bound_label = True

            if not inserted_bound_label:
                actions.append(f"unlabeled_input:{inp_id}->label={derived_label!r}")

    # 3. Insufficient colour contrast (F-091: color-contrast, color-contrast-enhanced, link-in-text-block).
    contrast_defects = [
        d for d in det_defects if d.cause == DefectCause.DETERMINISTIC_A11Y_CONTRAST
    ]
    if contrast_defects:
        if not cfg.a11y.high_contrast_mode or cfg.a11y.dark_landmarks:
            config_overrides["a11y"] = {
                "high_contrast_mode": True,
                "dark_landmarks": False,
            }
            for d in contrast_defects:
                for eid in d.element_ids:
                    _mark_affected(eid)
            actions.append("contrast:a11y.high_contrast_mode=True,dark_landmarks=False")

    return DeterministicFixResult(
        applied=bool(actions),
        ir=ir_copy,
        config_overrides=config_overrides,
        affected_ids=affected_ids,
        actions=actions,
    )
