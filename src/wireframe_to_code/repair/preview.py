"""Dev-only CLI for P10 Milestone M3 🔍 visual checkpoint (before/after renders + defect summaries).

Usage (from project root):
    src/.venv/bin/python -m wireframe_to_code.repair.preview --sketches S01 S03 S06
"""

from __future__ import annotations

import argparse
import copy
import json
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw

from wireframe_to_code.a11y.stage import RuleA11yStage
from wireframe_to_code.config import AppConfig
from wireframe_to_code.emit.stage import RuleEmitterStage
from wireframe_to_code.emit.toolchain import SRC_DIR
from wireframe_to_code.fusion.stage import FusionIRBuilderStage
from wireframe_to_code.grounding.preview import load_dev_sketch_paths
from wireframe_to_code.grounding.stage import VisionGroundingStage
from wireframe_to_code.ir.models import IR
from wireframe_to_code.ir.stage import SchemaIRValidatorStage
from wireframe_to_code.ir.validate import validate_ir
from wireframe_to_code.layout.stage import LxmlLayoutPlannerStage
from wireframe_to_code.ocr.engines import OCRChannelStage
from wireframe_to_code.pipeline.contracts import EmittedComponent, PreprocessedImage
from wireframe_to_code.preprocess.pipeline import ImagePreprocessorStage
from wireframe_to_code.providers.chain import CallBudgetTracker, ModelChainClient
from wireframe_to_code.providers.registry import ProviderRegistry
from wireframe_to_code.repair.stage import BoundedRepairStage
from wireframe_to_code.validation.models import DefectReport
from wireframe_to_code.validation.stage import ValidationStage, validate

DEFAULT_SKETCHES = ["S01", "S03", "S06"]
DEFAULT_OUTPUT_DIR = SRC_DIR / "reviews" / "p10_preview"


def _bbox_dict(raw: Any) -> dict[str, float] | None:
    if isinstance(raw, Mapping) and all(k in raw for k in ("x", "y", "w", "h")):
        return {k: float(raw[k]) for k in ("x", "y", "w", "h")}
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) == 4:
        return dict(zip(("x", "y", "w", "h"), (float(v) for v in raw)))
    return None


def _vertical_overlap_ratio(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    top = max(a["y"], b["y"])
    bot = min(a["y"] + a["h"], b["y"] + b["h"])
    ov = max(0.0, bot - top)
    denom = min(a["h"], b["h"])
    return ov / denom if denom > 0 else 0.0


def _inject_nested_interactive_fault(
    ir: Mapping[str, Any],
    cfg: AppConfig,
) -> tuple[dict[str, Any], str] | None:
    """Seed a realistic WCAG 4.1.2 nested-interactive + misplaced-control perception fault."""
    trial = copy.deepcopy(dict(ir))
    els = trial.get("elements")
    if not isinstance(els, list):
        return None

    buttons = [el for el in els if el.get("type") == "button" and _bbox_dict(el.get("bbox"))]
    controls = [
        el
        for el in els
        if el.get("type") in ("input", "button")
        and _bbox_dict(el.get("bbox"))
    ]
    if not buttons or len(controls) < 2:
        return None

    host_btn = buttons[-1]
    nested_ctrl = next((c for c in controls if c.get("id") != host_btn.get("id")), None)
    if nested_ctrl is None:
        return None

    # Ensure host_btn has no existing children that would overlap nested_ctrl.
    if any(c.get("parent_id") == host_btn.get("id") for c in els):
        return None

    hb = _bbox_dict(host_btn["bbox"])
    assert hb is not None
    inner_w = round(max(0.05, hb["w"] * 0.80), 4)
    inner_h = round(max(0.025, hb["h"] * 0.70), 4)
    if inner_w * inner_h < cfg.ir_validation.min_box_area_ratio:
        return None

    nested_ctrl["parent_id"] = host_btn["id"]
    nested_ctrl["bbox"] = {
        "x": round(hb["x"] + (hb["w"] - inner_w) / 2.0, 4),
        "y": round(hb["y"] + (hb["h"] - inner_h) / 2.0, 4),
        "w": inner_w,
        "h": inner_h,
    }

    if isinstance(validate_ir(trial, cfg.ir_validation), IR):
        return (
            trial,
            f"Seeded nested-interactive WCAG fault: '{nested_ctrl['id']}' parented inside button '{host_btn['id']}'.",
        )
    return None


def _inject_row_collapse_fault(
    ir: Mapping[str, Any],
    cfg: AppConfig,
    *,
    mistype_image: bool = False,
) -> tuple[dict[str, Any], str] | None:
    """Seed a realistic perception bbox/type fault that collapses a horizontal band or narrows media."""
    trial = copy.deepcopy(dict(ir))
    els = trial.get("elements")
    if not isinstance(els, list):
        return None

    notes: list[str] = []

    if mistype_image:
        img_el = next((el for el in els if el.get("type") == "image" and _bbox_dict(el.get("bbox"))), None)
        if img_el is not None:
            ib = _bbox_dict(img_el["bbox"])
            assert ib is not None
            new_w = round(max(0.10, min(ib["w"] * 0.25, 0.16)), 4)
            new_h = round(max(0.04, ib["h"] * 0.45), 4)
            if new_w * new_h >= cfg.ir_validation.min_box_area_ratio:
                img_el["type"] = "text"
                img_el["label"] = img_el.get("label") or "Placeholder"
                img_el["bbox"] = {
                    "x": ib["x"],
                    "y": ib["y"],
                    "w": new_w,
                    "h": new_h,
                }
                notes.append(f"mistyped image '{img_el['id']}'->'text' & narrowed bbox")

    # Find a parent with >=2 horizontally arranged siblings and break their row alignment inside their own boxes.
    by_parent: dict[str, list[dict[str, Any]]] = {}
    for el in els:
        pid = el.get("parent_id")
        if isinstance(pid, str):
            by_parent.setdefault(pid, []).append(el)

    for _pid, sibs in by_parent.items():
        if len(sibs) < 2:
            continue
        ordered = sorted(
            (s for s in sibs if _bbox_dict(s.get("bbox")) is not None),
            key=lambda s: (_bbox_dict(s["bbox"])["x"], _bbox_dict(s["bbox"])["y"]),  # type: ignore[index]
        )
        for i in range(len(ordered) - 1):
            a, b = ordered[i], ordered[i + 1]
            ba, bb = _bbox_dict(a["bbox"]), _bbox_dict(b["bbox"])
            assert ba is not None and bb is not None
            # Non-overlapping horizontally and sharing a horizontal row:
            if (
                ba["x"] + ba["w"] <= bb["x"] + 0.02
                and _vertical_overlap_ratio(ba, bb) > cfg.layout.row_overlap_ratio
                and not any(c.get("parent_id") in (a.get("id"), b.get("id")) for c in els)
            ):
                new_aw = round(max(0.08, min(ba["w"] * 0.28, 0.15)), 4)
                new_ah = round(ba["h"] * 0.36, 4)
                new_by = round(bb["y"] + bb["h"] * 0.46, 4)
                new_bh = round(bb["h"] * 0.54, 4)
                min_area = cfg.ir_validation.min_box_area_ratio
                if new_aw * new_ah >= min_area and bb["w"] * new_bh >= min_area:
                    a["bbox"] = {"x": ba["x"], "y": ba["y"], "w": new_aw, "h": new_ah}
                    b["bbox"] = {"x": bb["x"], "y": new_by, "w": bb["w"], "h": new_bh}
                    notes.append(f"collapsed side-by-side row ('{a['id']}', '{b['id']}')")
                    break
        if len(notes) >= (2 if mistype_image else 1):
            break

    # Fallback: narrow the largest leaf non-page element if no side-by-side leaf pair was adjusted.
    if not notes:
        leaves = [
            el
            for el in els
            if el.get("type") != "page"
            and _bbox_dict(el.get("bbox")) is not None
            and not any(c.get("parent_id") == el.get("id") for c in els)
        ]
        if leaves:
            target = max(leaves, key=lambda e: _bbox_dict(e["bbox"])["w"] * _bbox_dict(e["bbox"])["h"])  # type: ignore[index]
            tb = _bbox_dict(target["bbox"])
            assert tb is not None
            nw = round(max(0.08, min(tb["w"] * 0.22, 0.14)), 4)
            if nw * tb["h"] >= cfg.ir_validation.min_box_area_ratio:
                target["bbox"] = {"x": tb["x"], "y": tb["y"], "w": nw, "h": tb["h"]}
                notes.append(f"narrowed element '{target['id']}' width to {nw}")

    if notes and isinstance(validate_ir(trial, cfg.ir_validation), IR):
        return trial, "Seeded perception/layout fault: " + "; ".join(notes) + "."
    return None


def seed_repairable_ir(
    sketch_index: int,
    ir: Mapping[str, Any],
    cfg: AppConfig,
) -> tuple[dict[str, Any], str]:
    """Deterministically seed a realistic perception or accessibility fault onto a grounded dev IR."""
    # Prefer nested-interactive on form-like sketches (or index 2) when controls exist.
    has_input = any(
        isinstance(el, Mapping) and el.get("type") == "input"
        for el in (ir.get("elements") or [])
    )
    if has_input or sketch_index == 2:
        nested = _inject_nested_interactive_fault(ir, cfg)
        if nested is not None:
            return nested

    collapsed = _inject_row_collapse_fault(ir, cfg, mistype_image=(sketch_index == 0))
    if collapsed is not None:
        return collapsed

    nested_fallback = _inject_nested_interactive_fault(ir, cfg)
    if nested_fallback is not None:
        return nested_fallback

    return copy.deepcopy(dict(ir)), "Unmodified grounded IR (no synthetic fault applied)."


def _build_before_after_comparison(
    sketch_path: Path,
    before_desktop_path: Path,
    after_desktop_path: Path,
    out_path: Path,
    *,
    panel_height: int = 440,
) -> Path:
    """Save a 3-panel comparison PNG: Sketch | Before Repair (Desktop) | After Repair (Desktop)."""
    panels: list[tuple[str, Image.Image]] = []
    for title, path in (
        ("1. Preprocessed Sketch", sketch_path),
        ("2. Before Repair (Desktop)", before_desktop_path),
        ("3. After Repair (Desktop)", after_desktop_path),
    ):
        with Image.open(path) as raw:
            rgb = raw.convert("RGB")
            scale = panel_height / max(1, rgb.height)
            resized = rgb.resize(
                (max(1, int(round(rgb.width * scale))), panel_height),
                Image.Resampling.LANCZOS,
            )
            panels.append((title, resized))

    gap = 16
    header_h = 34
    total_w = sum(im.width for _, im in panels) + gap * (len(panels) + 1)
    total_h = panel_height + header_h + gap * 2
    canvas = Image.new("RGB", (total_w, total_h), color=(248, 250, 252))
    draw = ImageDraw.Draw(canvas)

    x = gap
    for title, panel in panels:
        draw.text((x, 12), title, fill=(15, 23, 42))
        draw.rectangle(
            [x - 1, header_h + gap - 1, x + panel.width, header_h + gap + panel.height],
            outline=(203, 213, 225),
            width=1,
        )
        canvas.paste(panel, (x, header_h + gap))
        x += panel.width + gap

    canvas.save(out_path, format="PNG")
    return out_path


def _ground_dev_sketch(
    preprocessed: PreprocessedImage,
    cfg: AppConfig,
    registry: ProviderRegistry,
    budget: CallBudgetTracker,
) -> tuple[dict[str, Any], list[str]]:
    """Run perception + fusion + bounded schema re-prompts to obtain a validated IR."""
    client = ModelChainClient(cfg.provider_chain, registry=registry)
    grounder = VisionGroundingStage(client=client)
    ocr_stage = OCRChannelStage()
    builder = FusionIRBuilderStage()
    ir_validator = SchemaIRValidatorStage()

    models_used: list[str] = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        g_fut = pool.submit(grounder.run, preprocessed, cfg, error_report=None, call_budget=budget)
        o_fut = pool.submit(ocr_stage.run, preprocessed, cfg)
        ocr_res = o_fut.result()
        draft = g_fut.result()

    if draft.model_id:
        models_used.append(draft.model_id)

    last_err: dict[str, Any] | None = None
    for attempt in range(cfg.budgets.max_schema_reprompts + 1):
        cand = builder.run(draft, ocr_res, cfg)
        val = ir_validator.run(cand, cfg)
        if val.valid and val.ir is not None:
            return val.ir, models_used
        last_err = val.error_report
        if attempt >= cfg.budgets.max_schema_reprompts:
            raise RuntimeError(f"Grounding failed schema validation: {last_err}")
        draft = grounder.run(
            preprocessed,
            cfg,
            error_report=last_err,
            call_budget=budget,
        )
        if draft.model_id:
            models_used.append(draft.model_id)

    raise RuntimeError("Unreachable grounding loop exit")


def run_p10_preview(
    sketch_items: list[tuple[str, Path]],
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    mode: Literal["seeded", "e2e"] = "seeded",
    config: AppConfig | None = None,
    registry: ProviderRegistry | None = None,
    validator_stage: ValidationStage | None = None,
) -> dict[str, Any]:
    """Run Milestone M3 before/after repair preview on dev sketches and write comparison artifacts."""
    cfg = config or AppConfig()
    reg = registry or ProviderRegistry.default()
    preprocessor = ImagePreprocessorStage()
    ir_validator = SchemaIRValidatorStage()
    planner = LxmlLayoutPlannerStage()
    a11y = RuleA11yStage()
    emitter = RuleEmitterStage()
    val_stage = validator_stage or ValidationStage()

    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    md_lines = [
        "# P10 Milestone M3 — Diagnosis, IR Repair & Acceptance Gate Preview",
        "",
        f"- Mode: `{mode}` | `min_unaffected_dom_similarity={cfg.validation.min_unaffected_dom_similarity}` "
        f"| `max_repair_patches={cfg.budgets.max_repair_patches}` "
        f"| `escalate_on_repair={cfg.repair.escalate_on_repair}`",
        "",
        "| Sketch | Repaired | Repair Mode | Before → After Axe | Before → After Mean IoU | Unaffected DOM Sim | Repair Model | Calls |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for idx, (sid, sketch_path) in enumerate(sketch_items):
        case_dir = output_dir / sid
        before_dir = case_dir / "before"
        after_dir = case_dir / "after"
        before_dir.mkdir(parents=True, exist_ok=True)
        after_dir.mkdir(parents=True, exist_ok=True)

        rec: dict[str, Any] = {"sketch_id": sid, "source": str(sketch_path), "mode": mode}
        budget = CallBudgetTracker(cfg.budgets)

        preprocessed = preprocessor.run(sketch_path.read_bytes(), cfg)
        grounded_ir, ground_models = _ground_dev_sketch(preprocessed, cfg, reg, budget)

        if mode == "seeded":
            before_ir, fault_note = seed_repairable_ir(idx, grounded_ir, cfg)
        else:
            before_ir, fault_note = grounded_ir, "Raw grounded IR (unseeded M3 end-to-end)."

        # Synthesize and validate BEFORE candidate, saving before renders & report.
        before_layout = planner.run(before_ir, cfg)
        before_a11y = a11y.run(before_layout, cfg)
        before_comp: EmittedComponent = emitter.run(before_a11y, before_ir, cfg)
        before_report: DefectReport = validate(
            before_comp,
            before_ir,
            preprocessed,
            cfg,
            compiler=val_stage.compiler,
            renderer=val_stage.renderer,
            clip_scorer=val_stage.clip_scorer,
            artifact_dir=before_dir,
        )
        (before_dir / "before.tsx").write_text(before_comp.tsx_code, encoding="utf-8")
        (before_dir / "before_ir.json").write_text(json.dumps(before_ir, indent=2), encoding="utf-8")

        repair_stage = BoundedRepairStage(
            ir_validator=ir_validator,
            layout_planner=planner,
            a11y=a11y,
            emitter=emitter,
            validator=val_stage,
            registry=reg,
        )
        outcome = repair_stage.run(
            before_ir,
            before_report,
            preprocessed,
            cfg,
            call_budget=budget,
            baseline_component=before_comp,
        )

        after_ir = outcome.ir
        after_cfg = cfg.with_overrides(outcome.config_overrides or None)
        if outcome.repaired and outcome.component is not None:
            after_comp = outcome.component
        else:
            after_comp = before_comp

        # Save AFTER renders & report into after_dir for side-by-side visual comparison.
        after_report = validate(
            after_comp,
            after_ir,
            preprocessed,
            after_cfg,
            compiler=val_stage.compiler,
            renderer=val_stage.renderer,
            clip_scorer=val_stage.clip_scorer,
            artifact_dir=after_dir,
        )
        if outcome.validation_report is not None and not after_report.passed:
            after_report.residual_issues = list(outcome.validation_report.residual_issues)
        (after_dir / "after.tsx").write_text(after_comp.tsx_code, encoding="utf-8")
        (after_dir / "after_ir.json").write_text(json.dumps(after_ir, indent=2), encoding="utf-8")

        comp_img_path: str | None = None
        sketch_png = before_dir / "sketch.png"
        before_png = before_dir / "desktop.png"
        after_png = after_dir / "desktop.png"
        if sketch_png.exists() and before_png.exists() and after_png.exists():
            built = _build_before_after_comparison(
                sketch_png,
                before_png,
                after_png,
                output_dir / f"{sid}_before_after.png",
            )
            comp_img_path = str(built)

        repair_mode = (
            "deterministic+llm"
            if (outcome.deterministic_applied and outcome.llm_patch_applied)
            else (
                "deterministic (0 LLM)"
                if outcome.deterministic_applied
                else ("llm_patch (1 call)" if outcome.llm_patch_applied else "retained_baseline")
            )
        )
        repair_model = outcome.call_result.serving_model_id if outcome.call_result else "-"
        unaffected_sim = (
            outcome.gate_decisions[-1].get("unaffected_dom_similarity")
            if outcome.gate_decisions
            else None
        )
        unaffected_str = f"{unaffected_sim:.4f}" if isinstance(unaffected_sim, (int, float)) else "-"

        rec.update(
            {
                "status": "ok",
                "fault_note": fault_note,
                "repaired": outcome.repaired,
                "repair_mode": repair_mode,
                "grounding_models": ground_models,
                "repair_model": repair_model,
                "semantic_calls_used": budget.total_used,
                "repair_calls_used": budget.used_for("repair_patch"),
                "unaffected_dom_similarity": unaffected_sim,
                "comparison_png": comp_img_path,
                "before_report": before_report.model_dump(mode="json"),
                "after_report": after_report.model_dump(mode="json"),
                "diagnosis": outcome.diagnosis,
                "gate_decisions": outcome.gate_decisions,
                "notes": outcome.notes,
            }
        )
        records.append(rec)

        b_axe = "n/a" if before_report.axe_score is None else f"{before_report.axe_score:.4f}"
        a_axe = "n/a" if after_report.axe_score is None else f"{after_report.axe_score:.4f}"
        b_iou = "n/a" if before_report.mean_iou is None else f"{before_report.mean_iou:.4f}"
        a_iou = "n/a" if after_report.mean_iou is None else f"{after_report.mean_iou:.4f}"

        md_lines.append(
            f"| `{sid}` | **{'YES' if outcome.repaired else 'NO'}** | {repair_mode} | "
            f"`{b_axe}` → `{a_axe}` | `{b_iou}` → `{a_iou}` | `{unaffected_str}` | "
            f"`{repair_model}` | {budget.total_used} (repair={budget.used_for('repair_patch')}) |"
        )

    md_lines.extend(["", "## Per-Case Defect & Repair Summaries", ""])
    for rec in records:
        sid = rec["sketch_id"]
        b_rep = rec["before_report"]
        a_rep = rec["after_report"]
        md_lines.append(f"### `{sid}` — {'REPAIRED' if rec['repaired'] else 'RETAINED BASELINE'}")
        md_lines.append(f"- Scenario: {rec['fault_note']}")
        if rec.get("comparison_png"):
            md_lines.append(f"- Side-by-side comparison (`Sketch | Before | After`): `{rec['comparison_png']}`")
        md_lines.append(f"- Before desktop render: `{output_dir / sid / 'before' / 'desktop.png'}`")
        md_lines.append(f"- After desktop render: `{output_dir / sid / 'after' / 'desktop.png'}`")
        md_lines.append(
            f"- Metrics before: `passed={b_rep['passed']}`, `axe={b_rep['axe_score']}`, "
            f"`mean_iou={b_rep['mean_iou']}`, `dom_sim={b_rep['dom_similarity']}`, "
            f"`clip={b_rep['clip_score']}`, `ssim={b_rep['ssim_score']}`"
        )
        md_lines.append(
            f"- Metrics after: `passed={a_rep['passed']}`, `axe={a_rep['axe_score']}`, "
            f"`mean_iou={a_rep['mean_iou']}`, `dom_sim={a_rep['dom_similarity']}`, "
            f"`clip={a_rep['clip_score']}`, `ssim={a_rep['ssim_score']}`"
        )
        for note in rec.get("notes", []):
            md_lines.append(f"- Repair note: {note}")
        if a_rep.get("residual_issues"):
            for issue in a_rep["residual_issues"]:
                md_lines.append(f"- Residual issue: {issue}")
        md_lines.append("")

    report_md = output_dir / "report.md"
    report_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    summary = {
        "mode": mode,
        "output_dir": str(output_dir),
        "report_md": str(report_md),
        "sketches": records,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run P10 Milestone M3 before/after repair preview on dev sketches."
    )
    parser.add_argument(
        "--sketches",
        nargs="+",
        default=DEFAULT_SKETCHES,
        help="Dev sketch IDs from data/split.json (default: S01 S03 S06).",
    )
    parser.add_argument(
        "--mode",
        choices=("seeded", "e2e"),
        default="seeded",
        help="'seeded' demonstrates before/after repairs on dev sketches; 'e2e' runs unseeded M3.",
    )
    parser.add_argument(
        "--split-file",
        type=Path,
        default=Path("data/split.json"),
        help="Path to data/split.json (enforces dev-only access).",
    )
    parser.add_argument(
        "--sketches-dir",
        type=Path,
        default=Path("data/sketches"),
        help="Directory containing sketch images (default: data/sketches).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output folder (default: {DEFAULT_OUTPUT_DIR}).",
    )
    args = parser.parse_args(argv)

    sketch_items = load_dev_sketch_paths(args.split_file, args.sketches_dir, args.sketches)
    summary = run_p10_preview(
        sketch_items,
        output_dir=args.output_dir,
        mode=args.mode,
    )

    for rec in summary["sketches"]:
        b_rep = rec["before_report"]
        a_rep = rec["after_report"]
        print(
            f"[{rec['sketch_id']}] repaired={rec['repaired']} ({rec['repair_mode']}) "
            f"| axe: {b_rep['axe_score']} -> {a_rep['axe_score']} "
            f"| mean_iou: {b_rep['mean_iou']} -> {a_rep['mean_iou']} "
            f"| unaffected_dom={rec['unaffected_dom_similarity']} "
            f"| model={rec['repair_model']}"
        )
    print(f"Report written to {summary['report_md']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
