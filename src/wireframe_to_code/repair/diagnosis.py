"""Defect-to-cause mapping from ValidationReport findings (F-090)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from wireframe_to_code.config import AppConfig
from wireframe_to_code.pipeline.contracts import ValidationReport

_DATA_IR_ID_RE = re.compile(r'data-ir-id="([^"]+)"')
_INPUT_DOM_ID_RE = re.compile(r'(?:id|for|#in-)="?(?:in-)?([A-Za-z0-9_-]+)"?')


class DefectCause(str, Enum):
    """Localized root-cause categories mapped from ValidationReport findings (F-090)."""

    COMPILE_ERROR = "compile_error"
    ELEMENT_PERCEPTION_OR_PLANNING = "element_perception_or_planning"
    PERCEPTION_WRONG_ELEMENT_TYPE = "perception_wrong_element_type"
    VISUAL_LAYOUT_MISMATCH = "visual_layout_mismatch"
    DOM_STRUCTURE_DRIFT = "dom_structure_drift"
    DETERMINISTIC_A11Y_MISSING_ALT = "deterministic_a11y_missing_alt"
    DETERMINISTIC_A11Y_UNLABELED_INPUT = "deterministic_a11y_unlabeled_input"
    DETERMINISTIC_A11Y_CONTRAST = "deterministic_a11y_contrast"
    LLM_REPAIRABLE_A11Y = "llm_repairable_a11y"


# Explicit rule-to-cause mapping table for WCAG axe-core violations (F-090, F-091).
AXE_RULE_CAUSE_TABLE: dict[str, DefectCause] = {
    "image-alt": DefectCause.DETERMINISTIC_A11Y_MISSING_ALT,
    "role-img-alt": DefectCause.DETERMINISTIC_A11Y_MISSING_ALT,
    "input-image-alt": DefectCause.DETERMINISTIC_A11Y_MISSING_ALT,
    "svg-img-alt": DefectCause.DETERMINISTIC_A11Y_MISSING_ALT,
    "label": DefectCause.DETERMINISTIC_A11Y_UNLABELED_INPUT,
    "select-name": DefectCause.DETERMINISTIC_A11Y_UNLABELED_INPUT,
    "aria-input-field-name": DefectCause.DETERMINISTIC_A11Y_UNLABELED_INPUT,
    "form-field-multiple-labels": DefectCause.DETERMINISTIC_A11Y_UNLABELED_INPUT,
    "color-contrast": DefectCause.DETERMINISTIC_A11Y_CONTRAST,
    "color-contrast-enhanced": DefectCause.DETERMINISTIC_A11Y_CONTRAST,
    "link-in-text-block": DefectCause.DETERMINISTIC_A11Y_CONTRAST,
}

DETERMINISTIC_CAUSES: frozenset[DefectCause] = frozenset(
    {
        DefectCause.DETERMINISTIC_A11Y_MISSING_ALT,
        DefectCause.DETERMINISTIC_A11Y_UNLABELED_INPUT,
        DefectCause.DETERMINISTIC_A11Y_CONTRAST,
    }
)


class DiagnosedDefect(BaseModel):
    """Single localized defect mapped to its root cause and repair strategy."""

    cause: DefectCause
    deterministic: bool
    element_ids: list[str] = Field(default_factory=list)
    rule_id: str | None = None
    severity: str = "moderate"
    summary: str
    details: dict[str, Any] = Field(default_factory=dict)


class DiagnosisReport(BaseModel):
    """Complete localized diagnosis produced from a ValidationReport (F-090)."""

    passed: bool
    defects: list[DiagnosedDefect] = Field(default_factory=list)
    localized_element_ids: list[str] = Field(default_factory=list)
    has_deterministic_fixes: bool = False
    has_llm_repairable_defects: bool = False


def _extract_axe_element_ids(
    violation: Mapping[str, Any],
    known_ir_ids: set[str],
) -> list[str]:
    found: list[str] = []

    def _add(candidate: str | None) -> None:
        if candidate and candidate in known_ir_ids and candidate not in found:
            found.append(candidate)

    nodes = violation.get("nodes")
    if isinstance(nodes, Sequence) and not isinstance(nodes, (str, bytes)):
        for node in nodes:
            if not isinstance(node, Mapping):
                continue
            raw_ir_id = node.get("ir_id")
            if isinstance(raw_ir_id, str) and raw_ir_id:
                if not known_ir_ids or raw_ir_id in known_ir_ids:
                    if raw_ir_id not in found:
                        found.append(raw_ir_id)
            html = str(node.get("html") or "")
            for match in _DATA_IR_ID_RE.findall(html):
                if not known_ir_ids or match in known_ir_ids:
                    if match not in found:
                        found.append(match)
            for match in _INPUT_DOM_ID_RE.findall(html):
                _add(match)
            targets = node.get("target")
            if isinstance(targets, Sequence) and not isinstance(targets, (str, bytes)):
                for tgt in targets:
                    if isinstance(tgt, str) and tgt.startswith("#in-"):
                        _add(tgt.removeprefix("#in-"))

    return found


def diagnose(
    report: ValidationReport,
    ir: Mapping[str, Any],
    config: AppConfig | None = None,
) -> DiagnosisReport:
    """Map ValidationReport defects to localized causes (F-090)."""
    if report.passed:
        return DiagnosisReport(passed=True)

    cfg = config or AppConfig()
    val_cfg = cfg.validation

    raw_elements = ir.get("elements")
    element_types: dict[str, str] = {}
    if isinstance(raw_elements, Sequence) and not isinstance(raw_elements, (str, bytes)):
        for el in raw_elements:
            if isinstance(el, Mapping) and isinstance(el.get("id"), str):
                element_types[el["id"]] = str(el.get("type", ""))
    known_ir_ids = set(element_types.keys())

    defects: list[DiagnosedDefect] = []

    if not report.compile_ok:
        defects.append(
            DiagnosedDefect(
                cause=DefectCause.COMPILE_ERROR,
                deterministic=False,
                severity="critical",
                summary=(
                    f"TypeScript/runtime compile failed with "
                    f"{len(report.compile_diagnostics)} diagnostic(s)."
                ),
                details={"diagnostics": list(report.compile_diagnostics[:5])},
            )
        )

    # 1. Accessibility violations -> deterministic known rules vs LLM-repairable rules.
    seen_axe_keys: set[tuple[str, tuple[str, ...]]] = set()
    for violation in report.axe_violations:
        if not isinstance(violation, Mapping):
            continue
        rule_id = str(violation.get("id") or "unknown")
        el_ids = _extract_axe_element_ids(violation, known_ir_ids)
        dedup_key = (rule_id, tuple(el_ids))
        if dedup_key in seen_axe_keys:
            continue
        seen_axe_keys.add(dedup_key)

        cause = AXE_RULE_CAUSE_TABLE.get(rule_id, DefectCause.LLM_REPAIRABLE_A11Y)
        is_det = cause in DETERMINISTIC_CAUSES
        impact = str(violation.get("impact") or "moderate")
        desc = str(violation.get("help") or violation.get("description") or rule_id)
        defects.append(
            DiagnosedDefect(
                cause=cause,
                deterministic=is_det,
                element_ids=el_ids,
                rule_id=rule_id,
                severity=impact,
                summary=f"axe-core '{rule_id}' ({impact}): {desc}",
                details={"node_count": int(violation.get("node_count") or 1)},
            )
        )

    # 2. Per-element IoU drift -> perception or planning error on specific element(s) (F-090).
    low_iou_elements: list[str] = []
    for el_id, iou_val in report.iou_table.items():
        if element_types.get(el_id) == "page":
            continue
        if float(iou_val) < val_cfg.min_iou:
            low_iou_elements.append(el_id)
            defects.append(
                DiagnosedDefect(
                    cause=DefectCause.ELEMENT_PERCEPTION_OR_PLANNING,
                    deterministic=False,
                    element_ids=[el_id],
                    severity="serious",
                    summary=(
                        f"Element '{el_id}' ({element_types.get(el_id, 'unknown')}) has low IoU "
                        f"{float(iou_val):.4f} < min_iou={val_cfg.min_iou:.4f} "
                        "(perception bbox/type or layout planning error)."
                    ),
                    details={
                        "iou": float(iou_val),
                        "min_iou": val_cfg.min_iou,
                        "element_type": element_types.get(el_id),
                    },
                )
            )

    if (
        not low_iou_elements
        and report.mean_iou is not None
        and report.mean_iou < val_cfg.min_iou
    ):
        defects.append(
            DiagnosedDefect(
                cause=DefectCause.ELEMENT_PERCEPTION_OR_PLANNING,
                deterministic=False,
                severity="serious",
                summary=(
                    f"Overall mean_iou={report.mean_iou:.4f} < min_iou={val_cfg.min_iou:.4f}."
                ),
                details={"mean_iou": report.mean_iou, "min_iou": val_cfg.min_iou},
            )
        )

    # 3. Visual alignment vs IoU pairing (F-090):
    #    High IoU + Low CLIP -> perception error (e.g. wrong element type, since synthesis matched IR).
    high_iou = (
        report.mean_iou is not None
        and report.mean_iou >= val_cfg.min_iou
        and not low_iou_elements
    )
    clip_failed = report.clip_score is not None and report.clip_score < val_cfg.min_clip
    ssim_failed = report.ssim_score is not None and report.ssim_score < val_cfg.min_ssim

    if clip_failed and high_iou:
        defects.append(
            DiagnosedDefect(
                cause=DefectCause.PERCEPTION_WRONG_ELEMENT_TYPE,
                deterministic=False,
                severity="serious",
                summary=(
                    f"Low CLIP similarity ({report.clip_score:.4f} < {val_cfg.min_clip:.4f}) "
                    f"despite high IoU ({report.mean_iou:.4f} >= {val_cfg.min_iou:.4f}): "
                    "perception likely assigned wrong element type(s) or missed sketch conventions."
                ),
                details={
                    "clip_score": report.clip_score,
                    "min_clip": val_cfg.min_clip,
                    "mean_iou": report.mean_iou,
                },
            )
        )
    elif clip_failed or ssim_failed:
        defects.append(
            DiagnosedDefect(
                cause=DefectCause.VISUAL_LAYOUT_MISMATCH,
                deterministic=False,
                severity="moderate",
                summary=(
                    f"Visual alignment below threshold "
                    f"(clip={report.clip_score}, ssim={report.ssim_score})."
                ),
                details={
                    "clip_score": report.clip_score,
                    "min_clip": val_cfg.min_clip,
                    "ssim_score": report.ssim_score,
                    "min_ssim": val_cfg.min_ssim,
                },
            )
        )

    # 4. DOM similarity drift against planner/a11y tree.
    if report.dom_similarity is not None and report.dom_similarity < val_cfg.min_dom_similarity:
        defects.append(
            DiagnosedDefect(
                cause=DefectCause.DOM_STRUCTURE_DRIFT,
                deterministic=False,
                severity="moderate",
                summary=(
                    f"DOM similarity {report.dom_similarity:.4f} < "
                    f"min_dom_similarity={val_cfg.min_dom_similarity:.4f}."
                ),
                details={
                    "dom_similarity": report.dom_similarity,
                    "min_dom_similarity": val_cfg.min_dom_similarity,
                },
            )
        )

    localized_ids: list[str] = []
    for d in defects:
        for eid in d.element_ids:
            if eid != "page" and element_types.get(eid) != "page" and eid not in localized_ids:
                localized_ids.append(eid)

    return DiagnosisReport(
        passed=False,
        defects=defects,
        localized_element_ids=localized_ids,
        has_deterministic_fixes=any(d.deterministic for d in defects),
        has_llm_repairable_defects=any(not d.deterministic for d in defects),
    )
