"""Dev-only threshold calibration sweep for Q#2, Q#7, Q#9, and Q#10 (F-122, F-123)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wireframe_to_code.config import AppConfig, IRValidationConfig
from wireframe_to_code.evaluation.dataset import (
    DEFAULT_DATA_DIR,
    REPO_ROOT,
    SketchRecord,
    load_dataset,
    load_gt_ir,
)
from wireframe_to_code.fusion.fuse import fuse_ocr_and_draft
from wireframe_to_code.fusion.postprocess import prune_ir_elements
from wireframe_to_code.ir.models import IR
from wireframe_to_code.ir.tree import tree_depth
from wireframe_to_code.ir.validate import validate_ir

DEFAULT_CALIBRATION_DIR = REPO_ROOT / "src" / "reviews" / "p12_calibration"


def _sweep_q2(
    gt_irs: Sequence[tuple[str, dict[str, Any]]],
    base_cfg: AppConfig,
) -> dict[str, Any]:
    base_ir_cfg = base_cfg.ir_validation
    area_candidates = [0.0005, 0.001, 0.002, 0.005, 0.01]
    depth_candidates = [3, 4, 5, 6]
    containment_candidates = [0.01, 0.02, 0.03, 0.05, 0.08]
    overlap_candidates = [0.05, 0.10, 0.15, 0.25, 0.35]

    total_elements = sum(max(0, len(ir["elements"]) - 1) for _, ir in gt_irs)

    area_rows: list[dict[str, Any]] = []
    for min_area in area_candidates:
        sweep_cfg = base_cfg.with_overrides({"ir_validation": {"min_box_area_ratio": min_area}})
        kept = 0
        for _, ir in gt_irs:
            kept_els = prune_ir_elements(ir["elements"], config=sweep_cfg)
            kept += max(0, len(kept_els) - 1)
        retention = kept / total_elements if total_elements > 0 else 1.0
        area_rows.append({"value": min_area, "retained_elements": kept, "retention_rate": round(retention, 4)})

    depth_rows: list[dict[str, Any]] = []
    for max_d in depth_candidates:
        sweep_cfg = base_cfg.with_overrides({"ir_validation": {"max_tree_depth": max_d}})
        kept = 0
        for _, ir in gt_irs:
            kept_els = prune_ir_elements(ir["elements"], config=sweep_cfg)
            kept += max(0, len(kept_els) - 1)
        retention = kept / total_elements if total_elements > 0 else 1.0
        depth_rows.append({"value": max_d, "retained_elements": kept, "retention_rate": round(retention, 4)})

    containment_rows: list[dict[str, Any]] = []
    for tol in containment_candidates:
        cfg = base_ir_cfg.model_copy(update={"parent_containment_tolerance": tol})
        passed = sum(1 for _, ir in gt_irs if isinstance(validate_ir(ir, cfg), IR))
        containment_rows.append(
            {"value": tol, "valid_count": passed, "pass_rate": round(passed / max(1, len(gt_irs)), 4)}
        )

    overlap_rows: list[dict[str, Any]] = []
    for thresh in overlap_candidates:
        cfg = base_ir_cfg.model_copy(update={"sibling_overlap_threshold": thresh})
        passed = sum(1 for _, ir in gt_irs if isinstance(validate_ir(ir, cfg), IR))
        overlap_rows.append(
            {"value": thresh, "valid_count": passed, "pass_rate": round(passed / max(1, len(gt_irs)), 4)}
        )

    # Recommend smallest tolerances achieving maximal GT pass/retention without being overly permissive.
    rec_area = max((r["value"] for r in area_rows if r["retention_rate"] >= 0.99), default=base_ir_cfg.min_box_area_ratio)
    observed_max_depth = max(
        (tree_depth(IR.model_validate(ir)) if isinstance(validate_ir(ir, base_ir_cfg), IR) else 4 for _, ir in gt_irs),
        default=4,
    )
    rec_depth = min((r["value"] for r in depth_rows if r["retention_rate"] >= 0.99 and r["value"] >= min(observed_max_depth, 4)), default=base_ir_cfg.max_tree_depth)
    rec_tol = min((r["value"] for r in containment_rows if r["pass_rate"] == max(x["pass_rate"] for x in containment_rows)), default=base_ir_cfg.parent_containment_tolerance)
    rec_ov = min((r["value"] for r in overlap_rows if r["pass_rate"] == max(x["pass_rate"] for x in overlap_rows)), default=base_ir_cfg.sibling_overlap_threshold)

    return {
        "min_box_area_ratio": area_rows,
        "max_tree_depth": depth_rows,
        "parent_containment_tolerance": containment_rows,
        "sibling_overlap_threshold": overlap_rows,
        "recommended": {
            "min_box_area_ratio": rec_area,
            "max_tree_depth": rec_depth,
            "parent_containment_tolerance": rec_tol,
            "sibling_overlap_threshold": rec_ov,
        },
    }


def _collect_dev_batch_reports(
    dev_batch_dir: Path | None,
    dev_ids: set[str],
) -> list[dict[str, Any]]:
    if dev_batch_dir is None or not dev_batch_dir.exists():
        return []
    reports: list[dict[str, Any]] = []
    for report_path in sorted(dev_batch_dir.rglob("defect_report.json")):
        parts = report_path.parts
        sketch_id = next((p for p in parts if p in dev_ids), None)
        if sketch_id is None:
            continue
        data = json.loads(report_path.read_text(encoding="utf-8"))
        data["_sketch_id"] = sketch_id
        data["_path"] = str(report_path)
        ir_path = report_path.parent / "ir.json"
        if ir_path.is_file():
            data["_ir"] = json.loads(ir_path.read_text(encoding="utf-8"))
        reports.append(data)
    return reports


def _sweep_q7(
    gt_irs: Sequence[tuple[str, dict[str, Any]]],
    base_cfg: AppConfig,
    fusion_samples: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    low_ocr_candidates = [0.35, 0.50, 0.65]
    default_llm_candidates = [0.70, 0.85, 0.90]
    low_llm_candidates = [0.45, 0.60, 0.75]

    rows: list[dict[str, Any]] = []
    samples = list(fusion_samples or [])
    if not samples:
        # Derive synthetic OCR disagreement stress fixtures from dev GT labels (no test data).
        for sid, ir in gt_irs:
            labeled = [el for el in ir["elements"] if el.get("label")]
            if not labeled:
                continue
            ocr_items = [
                {
                    "text": el["label"],
                    "bbox": el["bbox"],
                    "confidence": 0.75,
                }
                for el in labeled
            ]
            samples.append({"sketch_id": sid, "elements": ir["elements"], "ocr_items": ocr_items})

    for low_ocr in low_ocr_candidates:
        for default_llm in default_llm_candidates:
            for low_llm in low_llm_candidates:
                if low_llm > default_llm:
                    continue
                cfg = base_cfg.with_overrides(
                    {
                        "ocr_fusion": {
                            "low_ocr_confidence": low_ocr,
                            "low_llm_confidence": low_llm,
                            "default_llm_confidence": default_llm,
                        }
                    }
                )
                total_labeled = 0
                uncertain_count = 0
                exact_preserved = 0
                for sample in samples:
                    els = sample["elements"]
                    ocr_items = sample.get("ocr_items") or []
                    fused = fuse_ocr_and_draft(els, ocr_items, cfg)
                    gt_by_id = {str(e["id"]): e.get("label") for e in els if e.get("label")}
                    for f_el in fused.elements:
                        eid = str(f_el["id"])
                        if eid in gt_by_id:
                            total_labeled += 1
                            if f_el.get("uncertain"):
                                uncertain_count += 1
                            if f_el.get("label") == gt_by_id[eid]:
                                exact_preserved += 1
                rows.append(
                    {
                        "low_ocr_confidence": low_ocr,
                        "low_llm_confidence": low_llm,
                        "default_llm_confidence": default_llm,
                        "label_preservation_rate": round(exact_preserved / max(1, total_labeled), 4),
                        "uncertain_rate": round(uncertain_count / max(1, total_labeled), 4),
                    }
                )

    best = max(
        rows,
        key=lambda r: (r["label_preservation_rate"], -r["uncertain_rate"]),
        default={
            "low_ocr_confidence": base_cfg.ocr_fusion.low_ocr_confidence,
            "low_llm_confidence": base_cfg.ocr_fusion.low_llm_confidence,
            "default_llm_confidence": base_cfg.ocr_fusion.default_llm_confidence,
        },
    )
    return {
        "candidates": rows,
        "recommended": {
            "low_ocr_confidence": best["low_ocr_confidence"],
            "low_llm_confidence": best["low_llm_confidence"],
            "default_llm_confidence": best["default_llm_confidence"],
        },
    }


def _sweep_q9_q10(
    reports: Sequence[Mapping[str, Any]],
    base_cfg: AppConfig,
) -> dict[str, Any]:
    max_axe_candidates = [0.0, 0.02, 0.05, 0.10]
    min_iou_candidates = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
    min_clip_candidates = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
    min_ssim_candidates = [0.40, 0.45, 0.50, 0.55, 0.60]

    total = len(reports)
    axe_rows: list[dict[str, Any]] = []
    for max_axe in max_axe_candidates:
        passed = sum(
            1
            for r in reports
            if r.get("axe_score") is not None and float(r["axe_score"]) <= max_axe
        )
        axe_rows.append(
            {"value": max_axe, "pass_count": passed, "pass_rate": round(passed / max(1, total), 4)}
        )

    iou_rows: list[dict[str, Any]] = []
    for min_iou in min_iou_candidates:
        passed = sum(
            1
            for r in reports
            if r.get("mean_iou") is not None and float(r["mean_iou"]) >= min_iou
        )
        iou_rows.append(
            {"value": min_iou, "pass_count": passed, "pass_rate": round(passed / max(1, total), 4)}
        )

    clip_rows: list[dict[str, Any]] = []
    for min_clip in min_clip_candidates:
        passed = sum(
            1
            for r in reports
            if r.get("clip_score") is not None and float(r["clip_score"]) >= min_clip
        )
        clip_rows.append(
            {"value": min_clip, "pass_count": passed, "pass_rate": round(passed / max(1, total), 4)}
        )

    ssim_rows: list[dict[str, Any]] = []
    for min_ssim in min_ssim_candidates:
        passed = sum(
            1
            for r in reports
            if r.get("ssim_score") is not None and float(r["ssim_score"]) >= min_ssim
        )
        ssim_rows.append(
            {"value": min_ssim, "pass_count": passed, "pass_rate": round(passed / max(1, total), 4)}
        )

    rec_iou = base_cfg.validation.min_iou
    rec_clip = base_cfg.validation.min_clip
    rec_ssim = base_cfg.validation.min_ssim
    if total > 0:
        viable_iou = [row["value"] for row in iou_rows if row["pass_rate"] >= 0.50]
        if viable_iou:
            rec_iou = max(viable_iou)
        viable_clip = [row["value"] for row in clip_rows if row["pass_rate"] >= 0.65]
        if viable_clip:
            rec_clip = max(viable_clip)
        viable_ssim = [row["value"] for row in ssim_rows if row["pass_rate"] >= 0.65]
        if viable_ssim:
            rec_ssim = max(viable_ssim)

    per_sketch: list[dict[str, Any]] = []
    borderline: list[dict[str, Any]] = []
    val = base_cfg.validation
    for r in sorted(reports, key=lambda row: str(row.get("_sketch_id") or "")):
        iou = r.get("mean_iou")
        clip = r.get("clip_score")
        ssim = r.get("ssim_score")
        axe = r.get("axe_score")
        dom = r.get("dom_similarity")
        uncertain = r.get("uncertain_labels") or []
        issues = r.get("residual_issues") or []
        per_sketch.append(
            {
                "sketch_id": r.get("_sketch_id"),
                "compile_ok": bool(r.get("compile_ok")),
                "axe_score": axe,
                "mean_iou": iou,
                "dom_similarity": dom,
                "clip_score": clip,
                "ssim_score": ssim,
                "uncertain_count": len(uncertain),
                "passed": bool(r.get("passed")),
                "residual_issues": list(issues),
            }
        )
        if any(
            v is not None and (abs(float(v) - base_t) <= 0.10 or abs(float(v) - rec_t) <= 0.10)
            for v, base_t, rec_t in (
                (iou, val.min_iou, rec_iou),
                (clip, val.min_clip, rec_clip),
                (ssim, val.min_ssim, rec_ssim),
            )
        ):
            borderline.append(
                {
                    "sketch_id": r.get("_sketch_id"),
                    "mean_iou": iou,
                    "clip_score": clip,
                    "ssim_score": ssim,
                    "axe_score": axe,
                    "passed": r.get("passed"),
                }
            )

    return {
        "report_count": total,
        "per_sketch": per_sketch,
        "q9_max_axe_score": axe_rows,
        "q10_min_iou": iou_rows,
        "q10_min_clip": clip_rows,
        "q10_min_ssim": ssim_rows,
        "borderline_cases": borderline,
        "recommended": {
            "max_axe_score": base_cfg.validation.max_axe_score,
            "min_iou": rec_iou,
            "min_clip": rec_clip,
            "min_ssim": rec_ssim,
            "min_unaffected_dom_similarity": base_cfg.validation.min_unaffected_dom_similarity,
        },
    }


def _plot_calibration_curves(
    q2: Mapping[str, Any],
    q9_q10: Mapping[str, Any],
    output_dir: Path,
) -> dict[str, str]:
    plots: dict[str, str] = {}

    # Q#2 plot
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), dpi=150)
    axes[0].plot(
        [r["value"] for r in q2["min_box_area_ratio"]],
        [r["retention_rate"] for r in q2["min_box_area_ratio"]],
        marker="o",
    )
    axes[0].set_title("Q#2: min_box_area_ratio")
    axes[0].set_xlabel("Ratio")
    axes[0].set_ylabel("Element Retention")
    axes[0].set_ylim(0.0, 1.05)

    axes[1].plot(
        [r["value"] for r in q2["parent_containment_tolerance"]],
        [r["pass_rate"] for r in q2["parent_containment_tolerance"]],
        marker="o",
        color="tab:green",
    )
    axes[1].set_title("Q#2: containment_tolerance")
    axes[1].set_xlabel("Tolerance")
    axes[1].set_ylabel("Dev GT Pass Rate")
    axes[1].set_ylim(0.0, 1.05)

    axes[2].plot(
        [r["value"] for r in q2["sibling_overlap_threshold"]],
        [r["pass_rate"] for r in q2["sibling_overlap_threshold"]],
        marker="o",
        color="tab:orange",
    )
    axes[2].set_title("Q#2: sibling_overlap_threshold")
    axes[2].set_xlabel("Threshold")
    axes[2].set_ylabel("Dev GT Pass Rate")
    axes[2].set_ylim(0.0, 1.05)

    fig.tight_layout()
    q2_path = output_dir / "calibration_q2.png"
    fig.savefig(q2_path)
    plt.close(fig)
    plots["q2"] = str(q2_path)

    # Q#9 / Q#10 plot
    fig2, axes2 = plt.subplots(1, 3, figsize=(12, 3.6), dpi=150)
    axes2[0].plot(
        [r["value"] for r in q9_q10["q10_min_iou"]],
        [r["pass_rate"] for r in q9_q10["q10_min_iou"]],
        marker="o",
    )
    axes2[0].set_title("Q#10: min_iou Sweep")
    axes2[0].set_xlabel("min_iou")
    axes2[0].set_ylabel("Dev Pass Rate")
    axes2[0].set_ylim(0.0, 1.05)

    axes2[1].plot(
        [r["value"] for r in q9_q10["q10_min_clip"]],
        [r["pass_rate"] for r in q9_q10["q10_min_clip"]],
        marker="o",
        color="tab:purple",
    )
    axes2[1].set_title("Q#10: min_clip Sweep")
    axes2[1].set_xlabel("min_clip")
    axes2[1].set_ylabel("Dev Pass Rate")
    axes2[1].set_ylim(0.0, 1.05)

    axes2[2].plot(
        [r["value"] for r in q9_q10["q10_min_ssim"]],
        [r["pass_rate"] for r in q9_q10["q10_min_ssim"]],
        marker="o",
        color="tab:red",
    )
    axes2[2].set_title("Q#10: min_ssim Sweep")
    axes2[2].set_xlabel("min_ssim")
    axes2[2].set_ylabel("Dev Pass Rate")
    axes2[2].set_ylim(0.0, 1.05)

    fig2.tight_layout()
    q10_path = output_dir / "calibration_q10.png"
    fig2.savefig(q10_path)
    plt.close(fig2)
    plots["q10"] = str(q10_path)

    return plots


def run_calibration_sweep(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    output_dir: Path = DEFAULT_CALIBRATION_DIR,
    requested_ids: Sequence[str] | None = None,
    dev_batch_dir: Path | None = None,
    fusion_samples: Sequence[Mapping[str, Any]] | None = None,
    config: AppConfig | None = None,
    apply_config_path: Path | None = None,
) -> dict[str, Any]:
    """Run dev-set calibration sweep for Q#2, Q#7, Q#9, Q#10 (F-122, F-123)."""
    # F-122: Hard dev-only enforcement (allow_test=False always).
    records: list[SketchRecord] = load_dataset(
        data_dir,
        split="dev",
        allow_test=False,
        requested_ids=requested_ids,
    )
    cfg = config or AppConfig()
    output_dir.mkdir(parents=True, exist_ok=True)

    gt_irs: list[tuple[str, dict[str, Any]]] = []
    for rec in records:
        adapted, _ = load_gt_ir(rec.annotation_path, ir_config=cfg.ir_validation)
        gt_irs.append((rec.sketch_id, adapted))

    dev_ids = {rec.sketch_id for rec in records}
    reports = _collect_dev_batch_reports(dev_batch_dir, dev_ids)

    q2_res = _sweep_q2(gt_irs, cfg)
    q7_res = _sweep_q7(gt_irs, cfg, fusion_samples=fusion_samples)
    q9_q10_res = _sweep_q9_q10(reports, cfg)
    plots = _plot_calibration_curves(q2_res, q9_q10_res, output_dir)

    recommended_overrides = {
        "ir_validation": q2_res["recommended"],
        "ocr_fusion": q7_res["recommended"],
        "validation": q9_q10_res["recommended"],
    }
    recommended_cfg = cfg.with_overrides(recommended_overrides)
    rec_cfg_path = output_dir / "recommended_config.json"
    rec_cfg_path.write_text(recommended_cfg.model_dump_json(indent=2), encoding="utf-8")

    if apply_config_path is not None:
        apply_config_path.parent.mkdir(parents=True, exist_ok=True)
        apply_config_path.write_text(recommended_cfg.model_dump_json(indent=2), encoding="utf-8")

    payload = {
        "dev_sketches": [r.sketch_id for r in records],
        "q2": q2_res,
        "q7": q7_res,
        "q9_q10": q9_q10_res,
        "recommended_overrides": recommended_overrides,
        "recommended_config_path": str(rec_cfg_path),
        "plots": plots,
    }
    res_json = output_dir / "calibration_results.json"
    res_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _fmt(val: Any) -> str:
        return f"{float(val):.4f}" if isinstance(val, (int, float)) else "-"

    md_lines = [
        "# Dev-Set Threshold Calibration Report (F-123)",
        "",
        f"Dev sketches ({len(records)}): {', '.join(r.sketch_id for r in records)}",
        f"Cached dev validation reports analyzed: {len(reports)}",
        "",
        "## Per-Dev-Sketch Validation Metrics",
        "| Sketch | Compile | Axe | Mean IoU | DOM Sim | CLIP | SSIM | Uncertain | Passed |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in q9_q10_res["per_sketch"]:
        md_lines.append(
            f"| {row['sketch_id']} | {row['compile_ok']} | {_fmt(row['axe_score'])} | "
            f"{_fmt(row['mean_iou'])} | {_fmt(row['dom_similarity'])} | {_fmt(row['clip_score'])} | "
            f"{_fmt(row['ssim_score'])} | {row['uncertain_count']} | {row['passed']} |"
        )
    if not q9_q10_res["per_sketch"]:
        md_lines.append("| (none) | - | - | - | - | - | - | - | - |")

    md_lines.extend(
        [
            "",
            "## Q#9 / Q#10 Threshold Sweeps (Dev Pass Rates)",
            "| Metric | Value | Pass Count | Pass Rate |",
            "|---|---|---|---|",
        ]
    )
    for label, key in (
        ("max_axe_score", "q9_max_axe_score"),
        ("min_iou", "q10_min_iou"),
        ("min_clip", "q10_min_clip"),
        ("min_ssim", "q10_min_ssim"),
    ):
        for srow in q9_q10_res[key]:
            md_lines.append(
                f"| {label} | {srow['value']} | {srow['pass_count']}/{len(reports)} | {srow['pass_rate']:.2%} |"
            )

    md_lines.extend(["", "## Borderline Cases (within 0.10 of default or recommended threshold)"])
    if q9_q10_res["borderline_cases"]:
        for b in q9_q10_res["borderline_cases"]:
            md_lines.append(
                f"- **{b['sketch_id']}**: mean_iou={_fmt(b['mean_iou'])}, "
                f"clip={_fmt(b['clip_score'])}, ssim={_fmt(b['ssim_score'])}, "
                f"axe={_fmt(b['axe_score'])}, passed={b['passed']}"
            )
    else:
        md_lines.append("- None")

    md_lines.extend(
        [
            "",
            "## Recommended Threshold Overrides",
            "```json",
            json.dumps(recommended_overrides, indent=2),
            "```",
            "",
            f"Plots: `calibration_q2.png`, `calibration_q10.png` in `{output_dir}`.",
        ]
    )
    report_md = output_dir / "calibration_report.md"
    report_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    payload["results_json"] = str(res_json)
    payload["report_md"] = str(report_md)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sweep Q#2, Q#7, Q#9, Q#10 thresholds on the dev split only (F-122, F-123)."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_CALIBRATION_DIR)
    parser.add_argument("--dev-batch-dir", type=Path, default=None)
    parser.add_argument("--sketches", nargs="*", default=None)
    parser.add_argument("--apply-config", type=Path, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    summary = run_calibration_sweep(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        requested_ids=args.sketches,
        dev_batch_dir=args.dev_batch_dir,
        apply_config_path=args.apply_config,
    )
    print(f"Calibration complete -> {summary['report_md']}")
    print(f"Recommended config -> {summary['recommended_config_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
