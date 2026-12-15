"""Three-condition patch acceptance gate and deterministic re-synthesis (F-093 – F-095)."""

from __future__ import annotations

import copy
import time
from collections.abc import Iterable, Mapping
from typing import Any, Literal

from lxml import etree
from pydantic import BaseModel, Field

from wireframe_to_code.config import AppConfig
from wireframe_to_code.pipeline.contracts import (
    A11yStage,
    CandidateIR,
    EmittedComponent,
    EmitterStage,
    IRValidatorStage,
    LayoutPlannerStage,
    PreprocessedImage,
    StageTrace,
    ValidationReport,
    ValidatorStage,
)
from wireframe_to_code.validation.structure import compute_dom_similarity, resolve_reference_dom

GateFailureCondition = Literal[
    "schema_validation",
    "score_improvement",
    "unaffected_dom_similarity",
]


class GateDecision(BaseModel):
    """Detailed outcome of evaluating one candidate IR through the 3-condition acceptance gate."""

    accepted: bool
    label: str = "candidate"
    failed_condition: GateFailureCondition | None = None
    reason: str = ""
    schema_valid: bool = False
    score_improved: bool = False
    unaffected_dom_ok: bool = False
    unaffected_dom_similarity: float | None = None
    min_unaffected_dom_similarity: float | None = None
    before_axe_score: float | None = None
    after_axe_score: float | None = None
    before_layout_error: float | None = None
    after_layout_error: float | None = None
    ir_error_report: dict[str, Any] | None = None
    ir: dict[str, Any] | None = None
    component: EmittedComponent | None = None
    report: ValidationReport | None = None
    stage_traces: list[StageTrace] = Field(default_factory=list)


def _prune_affected_and_unwrap_synthetic(xml_text: str, affected_set: set[str]) -> str:
    """Remove affected subtrees by ``data-ir-id`` and unwrap anonymous layout-only ``div`` wrappers."""
    if not xml_text.strip():
        return ""
    root = etree.fromstring(xml_text.encode("utf-8"))
    root_copy = copy.deepcopy(root)

    if affected_set:
        to_remove: list[etree._Element] = []
        for node in root_copy.iter():
            if node is root_copy:
                continue
            ir_id = node.get("data-ir-id")
            if ir_id is not None and ir_id in affected_set:
                to_remove.append(node)
        for node in to_remove:
            parent = node.getparent()
            if parent is not None:
                parent.remove(node)

    # Unwrap anonymous layout grouping divs (data-synthetic="true" without semantic landmark role)
    # so local row/band splits caused by fixing an affected element do not penalize untouched siblings.
    changed = True
    while changed:
        changed = False
        for node in list(root_copy.iter()):
            if node is root_copy:
                continue
            tag = etree.QName(node.tag).localname if isinstance(node.tag, str) else ""
            if (
                tag == "div"
                and node.get("data-synthetic") == "true"
                and node.get("data-ir-id") is None
            ):
                parent = node.getparent()
                if parent is not None:
                    idx = parent.index(node)
                    for offset, child in enumerate(list(node)):
                        parent.insert(idx + offset, child)
                    parent.remove(node)
                    changed = True
                    break

    return etree.tostring(root_copy, encoding="unicode")


def compute_unaffected_dom_similarity(
    before_dom_xml: str,
    after_dom_xml: str,
    affected_ids: Iterable[str] = (),
) -> float:
    """Compute Sørensen–Dice DOM similarity in [0, 1] over subtrees outside ``affected_ids`` (F-093 iii)."""
    if not before_dom_xml.strip() and not after_dom_xml.strip():
        return 1.0
    if not before_dom_xml.strip() or not after_dom_xml.strip():
        return 0.0

    affected_set = {str(eid) for eid in affected_ids if eid}
    try:
        pruned_before = _prune_affected_and_unwrap_synthetic(before_dom_xml, affected_set)
        pruned_after = _prune_affected_and_unwrap_synthetic(after_dom_xml, affected_set)
    except etree.XMLSyntaxError:
        return 0.0

    return compute_dom_similarity(pruned_after, pruned_before)


def evaluate_acceptance_gate(
    *,
    baseline_ir: Mapping[str, Any],
    baseline_component: EmittedComponent,
    baseline_report: ValidationReport,
    baseline_config: AppConfig,
    candidate_ir: dict[str, Any],
    candidate_config: AppConfig,
    image: PreprocessedImage,
    affected_ids: Iterable[str],
    ir_validator: IRValidatorStage,
    layout_planner: LayoutPlannerStage,
    a11y: A11yStage,
    emitter: EmitterStage,
    validator: ValidatorStage,
    label: str = "patch",
) -> GateDecision:
    """Evaluate a candidate IR against all 3 acceptance-gate conditions and re-synthesize (F-093–F-095)."""
    traces: list[StageTrace] = []
    before_axe = baseline_report.axe_score
    before_layout_err = (
        round(1.0 - baseline_report.mean_iou, 6)
        if baseline_report.mean_iou is not None
        else None
    )
    min_unaffected = candidate_config.validation.min_unaffected_dom_similarity

    # Condition (i): Pydantic schema + structural + geometric IR validation (validate_ir).
    t0 = time.perf_counter()
    ir_check = ir_validator.run(CandidateIR(data=candidate_ir), candidate_config)
    traces.append(
        StageTrace(
            stage=f"ir_validator_{label}",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            status="ok" if ir_check.valid else "failed",
            details={"valid": ir_check.valid},
        )
    )
    if not ir_check.valid or ir_check.ir is None:
        return GateDecision(
            accepted=False,
            label=label,
            failed_condition="schema_validation",
            reason="Candidate IR failed schema/geometric validation (condition i).",
            schema_valid=False,
            before_axe_score=before_axe,
            before_layout_error=before_layout_err,
            min_unaffected_dom_similarity=min_unaffected,
            ir_error_report=ir_check.error_report,
            stage_traces=traces,
        )

    validated_ir = ir_check.ir

    # Re-synthesize candidate IR through deterministic pipeline: layout -> a11y -> emitter -> validator (F-095).
    t0 = time.perf_counter()
    layout_dom = layout_planner.run(validated_ir, candidate_config)
    traces.append(
        StageTrace(
            stage=f"layout_planner_{label}",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )
    )

    t0 = time.perf_counter()
    accessible_dom = a11y.run(layout_dom, candidate_config)
    traces.append(
        StageTrace(
            stage=f"a11y_{label}",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )
    )

    t0 = time.perf_counter()
    cand_component = emitter.run(accessible_dom, validated_ir, candidate_config)
    traces.append(
        StageTrace(
            stage=f"emitter_{label}",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )
    )

    t0 = time.perf_counter()
    cand_report = validator.run(cand_component, validated_ir, image, candidate_config)
    traces.append(
        StageTrace(
            stage=f"validator_{label}",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            status="ok" if cand_report.passed else "failed",
            details={"passed": cand_report.passed},
        )
    )

    after_axe = cand_report.axe_score
    after_layout_err = (
        round(1.0 - cand_report.mean_iou, 6)
        if cand_report.mean_iou is not None
        else None
    )

    # Condition (ii): Must compile and strictly reduce weighted violation score or layout error.
    if not cand_report.compile_ok:
        return GateDecision(
            accepted=False,
            label=label,
            failed_condition="score_improvement",
            reason="Re-synthesized candidate failed TypeScript/runtime compilation (condition ii).",
            schema_valid=True,
            score_improved=False,
            before_axe_score=before_axe,
            after_axe_score=after_axe,
            before_layout_error=before_layout_err,
            after_layout_error=after_layout_err,
            min_unaffected_dom_similarity=min_unaffected,
            stage_traces=traces,
        )

    eps = candidate_config.repair.score_improvement_epsilon
    compile_recovered = (not baseline_report.compile_ok) and cand_report.compile_ok
    axe_reduced = (
        before_axe is not None
        and after_axe is not None
        and after_axe < before_axe - eps
    )
    layout_reduced = (
        before_layout_err is not None
        and after_layout_err is not None
        and after_layout_err < before_layout_err - eps
    )

    # When axe and IoU already passed on baseline and ONLY visual alignment (CLIP/SSIM) failed
    # (F-090 perception_wrong_element_type), accept a strict visual-error reduction that preserves axe & IoU.
    val_cfg = candidate_config.validation
    baseline_axe_ok = before_axe is not None and before_axe <= val_cfg.max_axe_score
    baseline_iou_ok = (
        baseline_report.mean_iou is not None and baseline_report.mean_iou >= val_cfg.min_iou
    )
    cand_axe_ok = after_axe is not None and after_axe <= val_cfg.max_axe_score
    cand_iou_ok = cand_report.mean_iou is not None and cand_report.mean_iou >= val_cfg.min_iou
    visual_only_reduced = False
    if baseline_axe_ok and baseline_iou_ok and cand_axe_ok and cand_iou_ok:
        clip_improved = (
            baseline_report.clip_score is not None
            and baseline_report.clip_score < val_cfg.min_clip
            and cand_report.clip_score is not None
            and cand_report.clip_score > baseline_report.clip_score + eps
        )
        ssim_improved = (
            baseline_report.ssim_score is not None
            and baseline_report.ssim_score < val_cfg.min_ssim
            and cand_report.ssim_score is not None
            and cand_report.ssim_score > baseline_report.ssim_score + eps
        )
        visual_only_reduced = clip_improved or ssim_improved

    score_improved = bool(compile_recovered or axe_reduced or layout_reduced or visual_only_reduced)
    if not score_improved:
        return GateDecision(
            accepted=False,
            label=label,
            failed_condition="score_improvement",
            reason=(
                f"Candidate did not strictly reduce axe_score ({before_axe} -> {after_axe}) "
                f"or layout_error ({before_layout_err} -> {after_layout_err}) (condition ii)."
            ),
            schema_valid=True,
            score_improved=False,
            before_axe_score=before_axe,
            after_axe_score=after_axe,
            before_layout_error=before_layout_err,
            after_layout_error=after_layout_err,
            min_unaffected_dom_similarity=min_unaffected,
            stage_traces=traces,
        )

    # Condition (iii): DOM similarity on unaffected subtrees stays >= min_unaffected_dom_similarity.
    before_dom_xml = (
        resolve_reference_dom(baseline_component, baseline_ir, baseline_config)
        or accessible_dom.xml_tree
    )
    after_dom_xml = (
        cand_component.accessible_dom_xml
        or accessible_dom.xml_tree
    )
    unaffected_sim = compute_unaffected_dom_similarity(
        before_dom_xml,
        after_dom_xml,
        affected_ids,
    )
    unaffected_ok = unaffected_sim >= min_unaffected
    if not unaffected_ok:
        return GateDecision(
            accepted=False,
            label=label,
            failed_condition="unaffected_dom_similarity",
            reason=(
                f"Unaffected subtree DOM similarity {unaffected_sim:.4f} < "
                f"min_unaffected_dom_similarity={min_unaffected:.4f} (condition iii)."
            ),
            schema_valid=True,
            score_improved=True,
            unaffected_dom_ok=False,
            unaffected_dom_similarity=unaffected_sim,
            min_unaffected_dom_similarity=min_unaffected,
            before_axe_score=before_axe,
            after_axe_score=after_axe,
            before_layout_error=before_layout_err,
            after_layout_error=after_layout_err,
            stage_traces=traces,
        )

    return GateDecision(
        accepted=True,
        label=label,
        reason="Accepted: passed validate_ir, improved score, and preserved unaffected DOM subtrees.",
        schema_valid=True,
        score_improved=True,
        unaffected_dom_ok=True,
        unaffected_dom_similarity=unaffected_sim,
        min_unaffected_dom_similarity=min_unaffected,
        before_axe_score=before_axe,
        after_axe_score=after_axe,
        before_layout_error=before_layout_err,
        after_layout_error=after_layout_err,
        ir=validated_ir,
        component=cand_component,
        report=cand_report,
        stage_traces=traces,
    )
