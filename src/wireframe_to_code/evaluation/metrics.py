"""Four-pillar evaluation metrics, GT IR agreement, and repeated-run aggregation (F-125–F-128, F-133, Q#18)."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field
from scipy.optimize import linear_sum_assignment

from wireframe_to_code.evaluation.dataset import SketchRecord
from wireframe_to_code.evaluation.lighthouse import LighthouseResult
from wireframe_to_code.pipeline.contracts import PipelineResult
from wireframe_to_code.validation.structure import bbox_iou


class IRAgreementMetrics(BaseModel):
    """Fine-grained block, text, and position agreement against ground-truth IR (F-125, Q#18)."""

    gt_count: int = Field(ge=0)
    pred_count: int = Field(ge=0)
    matched_count: int = Field(ge=0)
    block_precision: float = Field(ge=0.0, le=1.0)
    block_recall: float = Field(ge=0.0, le=1.0)
    block_f1: float = Field(ge=0.0, le=1.0)
    type_accuracy: float = Field(ge=0.0, le=1.0)
    type_matched_f1: float = Field(ge=0.0, le=1.0)
    parent_type_agreement: float = Field(ge=0.0, le=1.0)
    text_edit_similarity: float = Field(ge=0.0, le=1.0)
    text_exact_match: float = Field(ge=0.0, le=1.0)
    position_mean_iou: float = Field(ge=0.0, le=1.0)
    position_f1_iou_05: float = Field(ge=0.0, le=1.0)
    position_center_accuracy: float = Field(ge=0.0, le=1.0)


class Pillar1VisualMetrics(BaseModel):
    """Pillar 1: visual and layout fidelity (F-125; colour metric omitted per spec)."""

    clip_score: float | None = None
    ssim_score: float | None = None
    ir_mean_iou: float | None = None
    gt_agreement: IRAgreementMetrics | None = None


class Pillar2EngineeringMetrics(BaseModel):
    """Pillar 2: engineering reliability (F-126)."""

    compile_ok: bool = False
    dom_similarity: float | None = None
    validation_passed: bool = False


class Pillar3AccessibilityMetrics(BaseModel):
    """Pillar 3: accessibility metrics + independent cross-check auditor (F-127)."""

    axe_score: float | None = None
    has_axe_violation: bool = False
    axe_violation_count: int = Field(default=0, ge=0)
    lighthouse_score: float | None = None
    independent_auditor: str = "none"
    wcag_automated_count: int = Field(default=0, ge=0)
    wcag_manual_review_count: int = Field(default=0, ge=0)


class Pillar4EfficiencyMetrics(BaseModel):
    """Pillar 4: latency, per-stage timings, semantic calls, tokens, and failovers (F-128)."""

    total_duration_ms: float | None = None
    stage_durations_ms: dict[str, float] = Field(default_factory=dict)
    semantic_calls_used: int = Field(default=0, ge=0)
    total_failovers: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    serving_models: list[str] = Field(default_factory=list)
    pinned_model: str | None = None


class SketchRunMetrics(BaseModel):
    """Complete 4-pillar evaluation metrics for one sketch/variant/repeat run."""

    sketch_id: str
    split: Literal["dev", "test"]
    page_type: str
    difficulty: str
    variant: str
    repeat_index: int = Field(ge=1)
    status: Literal["ok", "error"] = "ok"
    outcome: Literal["accepted", "fallback", "error"] = "accepted"
    error: str | None = None
    pillar1_visual: Pillar1VisualMetrics = Field(default_factory=Pillar1VisualMetrics)
    pillar2_engineering: Pillar2EngineeringMetrics = Field(default_factory=Pillar2EngineeringMetrics)
    pillar3_accessibility: Pillar3AccessibilityMetrics = Field(
        default_factory=Pillar3AccessibilityMetrics
    )
    pillar4_efficiency: Pillar4EfficiencyMetrics = Field(default_factory=Pillar4EfficiencyMetrics)


class MetricSpread(BaseModel):
    """Mean and standard-deviation summary across repeated runs (F-133)."""

    n: int = Field(ge=0)
    mean: float | None = None
    std: float | None = None
    min: float | None = None
    max: float | None = None


def _bbox_tuple(raw_bbox: Any) -> tuple[float, float, float, float]:
    if isinstance(raw_bbox, Mapping):
        return (
            float(raw_bbox["x"]),
            float(raw_bbox["y"]),
            float(raw_bbox["w"]),
            float(raw_bbox["h"]),
        )
    if isinstance(raw_bbox, Sequence) and len(raw_bbox) == 4:
        return (float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3]))
    raise ValueError(f"Unsupported bbox format: {raw_bbox!r}")


def _normalize_label(text: Any) -> str:
    if text is None:
        return ""
    cleaned = str(text).replace("|", " ").casefold()
    return re.sub(r"\s+", " ", cleaned).strip()


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        curr = [i]
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def text_similarity(pred_text: Any, gt_text: Any) -> float:
    """Normalized edit similarity in [0, 1] after whitespace/pipe/case normalization."""
    a = _normalize_label(pred_text)
    b = _normalize_label(gt_text)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    dist = _levenshtein(a, b)
    return round(max(0.0, 1.0 - dist / max(len(a), len(b))), 6)


def _center_accuracy(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float]) -> float:
    cx1, cy1 = b1[0] + b1[2] / 2.0, b1[1] + b1[3] / 2.0
    cx2, cy2 = b2[0] + b2[2] / 2.0, b2[1] + b2[3] / 2.0
    dist = math.hypot(cx1 - cx2, cy1 - cy2)
    return max(0.0, 1.0 - min(1.0, dist / math.sqrt(2.0)))


def _non_page_elements(ir: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    raw_els = [el for el in (ir.get("elements") or []) if isinstance(el, Mapping)]
    id_to_type = {str(el.get("id", "")): str(el.get("type", "")) for el in raw_els}
    filtered = [dict(el) for el in raw_els if str(el.get("type", "")) != "page"]
    return filtered, id_to_type


def compute_ir_agreement(
    pred_ir: Mapping[str, Any],
    gt_ir: Mapping[str, Any],
    *,
    match_iou_threshold: float = 0.30,
) -> IRAgreementMetrics:
    """Compute block, text, and position agreement between predicted IR and GT IR (F-125, Q#18)."""
    pred_els, pred_types = _non_page_elements(pred_ir)
    gt_els, gt_types = _non_page_elements(gt_ir)

    n_pred = len(pred_els)
    n_gt = len(gt_els)
    if n_pred == 0 and n_gt == 0:
        return IRAgreementMetrics(
            gt_count=0,
            pred_count=0,
            matched_count=0,
            block_precision=1.0,
            block_recall=1.0,
            block_f1=1.0,
            type_accuracy=1.0,
            type_matched_f1=1.0,
            parent_type_agreement=1.0,
            text_edit_similarity=1.0,
            text_exact_match=1.0,
            position_mean_iou=1.0,
            position_f1_iou_05=1.0,
            position_center_accuracy=1.0,
        )
    if n_pred == 0 or n_gt == 0:
        return IRAgreementMetrics(
            gt_count=n_gt,
            pred_count=n_pred,
            matched_count=0,
            block_precision=0.0,
            block_recall=0.0,
            block_f1=0.0,
            type_accuracy=0.0,
            type_matched_f1=0.0,
            parent_type_agreement=0.0,
            text_edit_similarity=0.0,
            text_exact_match=0.0,
            position_mean_iou=0.0,
            position_f1_iou_05=0.0,
            position_center_accuracy=0.0,
        )

    pred_boxes = [_bbox_tuple(el["bbox"]) for el in pred_els]
    gt_boxes = [_bbox_tuple(el["bbox"]) for el in gt_els]

    iou_matrix = np.zeros((n_pred, n_gt), dtype=np.float64)
    cost_matrix = np.zeros((n_pred, n_gt), dtype=np.float64)
    for i, p_el in enumerate(pred_els):
        p_type = str(p_el.get("type", ""))
        for j, g_el in enumerate(gt_els):
            iou = bbox_iou(pred_boxes[i], gt_boxes[j])
            iou_matrix[i, j] = iou
            type_bonus = 0.05 if p_type == str(g_el.get("type", "")) else 0.0
            cost_matrix[i, j] = -(iou + type_bonus)

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    matched: list[tuple[int, int, float]] = []
    for i, j in zip(row_ind.tolist(), col_ind.tolist()):
        iou = float(iou_matrix[i, j])
        if iou >= match_iou_threshold:
            matched.append((i, j, iou))

    m_count = len(matched)
    precision = m_count / n_pred
    recall = m_count / n_gt
    block_f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    if m_count == 0:
        return IRAgreementMetrics(
            gt_count=n_gt,
            pred_count=n_pred,
            matched_count=0,
            block_precision=round(precision, 6),
            block_recall=round(recall, 6),
            block_f1=round(block_f1, 6),
            type_accuracy=0.0,
            type_matched_f1=0.0,
            parent_type_agreement=0.0,
            text_edit_similarity=0.0,
            text_exact_match=0.0,
            position_mean_iou=0.0,
            position_f1_iou_05=0.0,
            position_center_accuracy=0.0,
        )

    type_ok = 0
    parent_ok = 0
    iou_05_ok = 0
    center_accs: list[float] = []
    text_sims: list[float] = []
    text_exacts: list[float] = []

    for i, j, iou in matched:
        p_el = pred_els[i]
        g_el = gt_els[j]
        if str(p_el.get("type", "")) == str(g_el.get("type", "")):
            type_ok += 1

        p_parent_id = p_el.get("parent_id", p_el.get("parent"))
        g_parent_id = g_el.get("parent_id", g_el.get("parent"))
        p_parent_type = pred_types.get(str(p_parent_id), "<none>") if p_parent_id is not None else "<none>"
        g_parent_type = gt_types.get(str(g_parent_id), "<none>") if g_parent_id is not None else "<none>"
        if p_parent_type == g_parent_type:
            parent_ok += 1

        if iou >= 0.50:
            iou_05_ok += 1
        center_accs.append(_center_accuracy(pred_boxes[i], gt_boxes[j]))

        p_lbl = _normalize_label(p_el.get("label", p_el.get("text")))
        g_lbl = _normalize_label(g_el.get("label", g_el.get("text")))
        if p_lbl or g_lbl:
            text_sims.append(text_similarity(p_lbl, g_lbl))
            text_exacts.append(1.0 if p_lbl == g_lbl else 0.0)

    type_prec = type_ok / n_pred
    type_rec = type_ok / n_gt
    type_f1 = (2.0 * type_prec * type_rec / (type_prec + type_rec)) if (type_prec + type_rec) > 0 else 0.0

    p05_prec = iou_05_ok / n_pred
    p05_rec = iou_05_ok / n_gt
    p05_f1 = (2.0 * p05_prec * p05_rec / (p05_prec + p05_rec)) if (p05_prec + p05_rec) > 0 else 0.0

    return IRAgreementMetrics(
        gt_count=n_gt,
        pred_count=n_pred,
        matched_count=m_count,
        block_precision=round(precision, 6),
        block_recall=round(recall, 6),
        block_f1=round(block_f1, 6),
        type_accuracy=round(type_ok / m_count, 6),
        type_matched_f1=round(type_f1, 6),
        parent_type_agreement=round(parent_ok / m_count, 6),
        text_edit_similarity=round(sum(text_sims) / len(text_sims), 6) if text_sims else 1.0,
        text_exact_match=round(sum(text_exacts) / len(text_exacts), 6) if text_exacts else 1.0,
        position_mean_iou=round(sum(iou for _, _, iou in matched) / m_count, 6),
        position_f1_iou_05=round(p05_f1, 6),
        position_center_accuracy=round(sum(center_accs) / len(center_accs), 6),
    )


def compute_run_metrics(
    *,
    record: SketchRecord,
    variant: str,
    repeat_index: int,
    result: PipelineResult,
    gt_ir: Mapping[str, Any] | None = None,
    lighthouse: LighthouseResult | None = None,
) -> SketchRunMetrics:
    """Extract all four evaluation pillars from a single ``PipelineResult``."""
    rep = result.validation_report
    gt_agree = (
        compute_ir_agreement(result.ir, gt_ir)
        if result.ir is not None and gt_ir is not None
        else None
    )

    stage_durations: dict[str, float] = {}
    for trace in rep.stage_timings or result.stage_traces:
        stage_durations[trace.stage] = round(
            stage_durations.get(trace.stage, 0.0) + float(trace.duration_ms), 3
        )

    serving_models = [c.serving_model_id for c in rep.model_calls] or [
        c.serving_model_id for c in result.call_records
    ]
    total_failovers = sum(c.failover_count for c in rep.model_calls) if rep.model_calls else sum(
        c.failover_count for c in result.call_records
    )

    lh_score = (
        lighthouse.accessibility_score
        if lighthouse is not None and lighthouse.available
        else None
    )
    auditor_name = lighthouse.auditor if (lighthouse is not None and lighthouse.available) else "none"

    return SketchRunMetrics(
        sketch_id=record.sketch_id,
        split=record.split,
        page_type=record.page_type,
        difficulty=record.difficulty,
        variant=variant,
        repeat_index=repeat_index,
        status="ok",
        outcome=result.outcome,
        error=None,
        pillar1_visual=Pillar1VisualMetrics(
            clip_score=rep.clip_score,
            ssim_score=rep.ssim_score,
            ir_mean_iou=rep.mean_iou if result.ir is not None else None,
            gt_agreement=gt_agree,
        ),
        pillar2_engineering=Pillar2EngineeringMetrics(
            compile_ok=rep.compile_ok,
            dom_similarity=rep.dom_similarity if result.ir is not None else None,
            validation_passed=rep.passed,
        ),
        pillar3_accessibility=Pillar3AccessibilityMetrics(
            axe_score=rep.axe_score,
            has_axe_violation=bool(rep.axe_violations),
            axe_violation_count=len(rep.axe_violations),
            lighthouse_score=lh_score,
            independent_auditor=auditor_name,
            wcag_automated_count=len(rep.wcag_coverage.automated_criteria),
            wcag_manual_review_count=len(rep.wcag_coverage.manual_review_criteria),
        ),
        pillar4_efficiency=Pillar4EfficiencyMetrics(
            total_duration_ms=rep.total_duration_ms,
            stage_durations_ms=stage_durations,
            semantic_calls_used=result.semantic_calls_used,
            total_failovers=total_failovers,
            input_tokens=rep.token_usage.input_tokens,
            output_tokens=rep.token_usage.output_tokens,
            total_tokens=rep.token_usage.total_tokens,
            serving_models=serving_models,
            pinned_model=rep.pinned_model,
        ),
    )


def _spread(values: Sequence[float | int | None]) -> MetricSpread:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return MetricSpread(n=0)
    mean_v = float(np.mean(clean))
    std_v = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
    return MetricSpread(
        n=len(clean),
        mean=round(mean_v, 6),
        std=round(std_v, 6),
        min=round(min(clean), 6),
        max=round(max(clean), 6),
    )


def _summarize_group(runs: Sequence[SketchRunMetrics]) -> dict[str, Any]:
    total = len(runs)
    ok_runs = [r for r in runs if r.status == "ok"]
    n_ok = len(ok_runs)

    compiled = [r for r in ok_runs if r.pillar2_engineering.compile_ok]
    passed = [r for r in ok_runs if r.pillar2_engineering.validation_passed]
    axe_viol_pages = [r for r in compiled if r.pillar3_accessibility.has_axe_violation]
    auditors = sorted(
        {
            r.pillar3_accessibility.independent_auditor
            for r in ok_runs
            if r.pillar3_accessibility.independent_auditor != "none"
        }
    )

    stage_keys = sorted({k for r in ok_runs for k in r.pillar4_efficiency.stage_durations_ms})
    stage_timings_spread = {
        k: _spread([r.pillar4_efficiency.stage_durations_ms.get(k) for r in ok_runs]).model_dump(
            mode="json"
        )
        for k in stage_keys
    }

    return {
        "total_runs": total,
        "ok_runs": n_ok,
        "error_runs": total - n_ok,
        "pillar1_visual": {
            "clip_score": _spread([r.pillar1_visual.clip_score for r in ok_runs]).model_dump(mode="json"),
            "ssim_score": _spread([r.pillar1_visual.ssim_score for r in ok_runs]).model_dump(mode="json"),
            "ir_mean_iou": _spread([r.pillar1_visual.ir_mean_iou for r in ok_runs]).model_dump(mode="json"),
            "block_f1": _spread(
                [r.pillar1_visual.gt_agreement.block_f1 for r in ok_runs if r.pillar1_visual.gt_agreement]
            ).model_dump(mode="json"),
            "type_accuracy": _spread(
                [r.pillar1_visual.gt_agreement.type_accuracy for r in ok_runs if r.pillar1_visual.gt_agreement]
            ).model_dump(mode="json"),
            "type_matched_f1": _spread(
                [r.pillar1_visual.gt_agreement.type_matched_f1 for r in ok_runs if r.pillar1_visual.gt_agreement]
            ).model_dump(mode="json"),
            "parent_type_agreement": _spread(
                [
                    r.pillar1_visual.gt_agreement.parent_type_agreement
                    for r in ok_runs
                    if r.pillar1_visual.gt_agreement
                ]
            ).model_dump(mode="json"),
            "text_edit_similarity": _spread(
                [
                    r.pillar1_visual.gt_agreement.text_edit_similarity
                    for r in ok_runs
                    if r.pillar1_visual.gt_agreement
                ]
            ).model_dump(mode="json"),
            "text_exact_match": _spread(
                [r.pillar1_visual.gt_agreement.text_exact_match for r in ok_runs if r.pillar1_visual.gt_agreement]
            ).model_dump(mode="json"),
            "position_mean_iou": _spread(
                [r.pillar1_visual.gt_agreement.position_mean_iou for r in ok_runs if r.pillar1_visual.gt_agreement]
            ).model_dump(mode="json"),
            "position_center_accuracy": _spread(
                [
                    r.pillar1_visual.gt_agreement.position_center_accuracy
                    for r in ok_runs
                    if r.pillar1_visual.gt_agreement
                ]
            ).model_dump(mode="json"),
        },
        "pillar2_engineering": {
            "compile_success_rate": round(len(compiled) / total, 6) if total > 0 else 0.0,
            "validation_pass_rate": round(len(passed) / total, 6) if total > 0 else 0.0,
            "dom_similarity": _spread([r.pillar2_engineering.dom_similarity for r in ok_runs]).model_dump(
                mode="json"
            ),
        },
        "pillar3_accessibility": {
            "axe_score": _spread([r.pillar3_accessibility.axe_score for r in ok_runs]).model_dump(mode="json"),
            "pages_with_violation_share": round(len(axe_viol_pages) / len(compiled), 6)
            if compiled
            else None,
            "lighthouse_score": _spread(
                [r.pillar3_accessibility.lighthouse_score for r in ok_runs]
            ).model_dump(mode="json"),
            "independent_auditor": auditors[0] if auditors else "none",
        },
        "pillar4_efficiency": {
            "total_duration_ms": _spread(
                [r.pillar4_efficiency.total_duration_ms for r in ok_runs]
            ).model_dump(mode="json"),
            "semantic_calls_used": _spread(
                [r.pillar4_efficiency.semantic_calls_used for r in ok_runs]
            ).model_dump(mode="json"),
            "total_failovers": _spread(
                [r.pillar4_efficiency.total_failovers for r in ok_runs]
            ).model_dump(mode="json"),
            "total_tokens": _spread([r.pillar4_efficiency.total_tokens for r in ok_runs]).model_dump(
                mode="json"
            ),
            "stage_durations_ms": stage_timings_spread,
        },
    }


def aggregate_run_metrics(runs: Sequence[SketchRunMetrics]) -> dict[str, Any]:
    """Aggregate per-variant, per-sketch (repeat spread), and per-page-type summaries (F-125–F-133)."""
    by_variant: dict[str, list[SketchRunMetrics]] = {}
    for run in runs:
        by_variant.setdefault(run.variant, []).append(run)

    variants_summary: dict[str, Any] = {}
    for variant, v_runs in by_variant.items():
        per_sketch_groups: dict[str, list[SketchRunMetrics]] = {}
        per_type_groups: dict[str, list[SketchRunMetrics]] = {}
        for r in v_runs:
            per_sketch_groups.setdefault(r.sketch_id, []).append(r)
            per_type_groups.setdefault(r.page_type, []).append(r)

        variants_summary[variant] = {
            "overall": _summarize_group(v_runs),
            "per_sketch": {
                sid: _summarize_group(s_runs) for sid, s_runs in sorted(per_sketch_groups.items())
            },
            "per_page_type": {
                ptype: _summarize_group(p_runs) for ptype, p_runs in sorted(per_type_groups.items())
            },
        }

    return {
        "total_runs": len(runs),
        "variants": variants_summary,
    }
