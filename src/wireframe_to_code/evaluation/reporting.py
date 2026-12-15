"""Report-ready comparison figures, example selection, and CSV/LaTeX tables (F-131)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from wireframe_to_code.evaluation.metrics import SketchRunMetrics, aggregate_run_metrics

_LATEX_ESCAPES: dict[str, str] = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
}


def escape_latex(text: Any) -> str:
    """Escape LaTeX special characters cleanly for generated tables."""
    s = str(text)
    return "".join(_LATEX_ESCAPES.get(ch, ch) for ch in s)


def _fmt_num(val: float | None, digits: int = 3) -> str:
    if val is None:
        return "-"
    return f"{val:.{digits}f}"


def _fmt_spread(spread_dict: Mapping[str, Any] | None, *, digits: int = 3, scale: float = 1.0) -> str:
    if not spread_dict or not spread_dict.get("n"):
        return "-"
    mean = spread_dict.get("mean")
    std = spread_dict.get("std") or 0.0
    if mean is None:
        return "-"
    return f"{mean * scale:.{digits}f} ± {std * scale:.{digits}f}"


def _fmt_spread_latex(
    spread_dict: Mapping[str, Any] | None, *, digits: int = 3, scale: float = 1.0
) -> str:
    if not spread_dict or not spread_dict.get("n"):
        return "--"
    mean = spread_dict.get("mean")
    std = spread_dict.get("std") or 0.0
    if mean is None:
        return "--"
    return f"{mean * scale:.{digits}f} $\\pm$ {std * scale:.{digits}f}"


def _find_first_existing(item_dir: Path, names: Sequence[str]) -> Path | None:
    for name in names:
        p = item_dir / name
        if p.is_file():
            return p
    return None


def render_comparison_figure(
    item_dir: Path,
    metrics: SketchRunMetrics,
    out_path: Path,
    *,
    dpi: int = 200,
) -> Path:
    """Render high-resolution 5-panel comparison figure for one sketch run (F-131)."""
    panels: list[tuple[str, Path | None, str]] = [
        (
            "Sketch",
            _find_first_existing(item_dir, ("sketch.jpg", "sketch.png", "sketch.jpeg")),
            "Missing",
        ),
        ("Pre-processed", _find_first_existing(item_dir, ("preprocessed.jpg",)), "Missing"),
        (
            "IR Overlay",
            _find_first_existing(item_dir, ("ir_overlay.png",)),
            "N/A (Baseline)" if metrics.variant == "baseline" else "No IR",
        ),
        (
            "Desktop Render",
            _find_first_existing(item_dir, ("desktop.png",)),
            "Compile/Render Failed",
        ),
        (
            "Mobile Render",
            _find_first_existing(item_dir, ("mobile.png",)),
            "Compile/Render Failed",
        ),
    ]

    fig, axes = plt.subplots(1, len(panels), figsize=(18, 4.4), dpi=dpi)
    for ax, (title, img_path, fallback_label) in zip(axes, panels):
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        if img_path is not None:
            with Image.open(img_path) as img:
                ax.imshow(img.convert("RGB"))
        else:
            ax.text(
                0.5,
                0.5,
                fallback_label,
                ha="center",
                va="center",
                fontsize=9,
                color="#64748b",
                transform=ax.transAxes,
            )
            ax.set_facecolor("#f8fafc")

    p1 = metrics.pillar1_visual
    p2 = metrics.pillar2_engineering
    p3 = metrics.pillar3_accessibility
    p4 = metrics.pillar4_efficiency
    block_f1 = p1.gt_agreement.block_f1 if p1.gt_agreement else None
    models_str = ", ".join(dict.fromkeys(p4.serving_models)) or "-"
    summary_line = (
        f"{metrics.sketch_id} ({metrics.page_type}, {metrics.difficulty}) | variant={metrics.variant} "
        f"| rep={metrics.repeat_index} | outcome={metrics.outcome}\n"
        f"CLIP={_fmt_num(p1.clip_score)}  SSIM={_fmt_num(p1.ssim_score)}  "
        f"BlockF1={_fmt_num(block_f1)}  Compile={'OK' if p2.compile_ok else 'FAIL'}  "
        f"Axe={_fmt_num(p3.axe_score)}  Lighthouse={_fmt_num(p3.lighthouse_score, 2)}  "
        f"Latency={_fmt_num((p4.total_duration_ms or 0.0) / 1000.0, 2)}s  "
        f"Calls={p4.semantic_calls_used}  Tokens={p4.total_tokens}  Model={models_str}"
    )
    fig.suptitle(summary_line, fontsize=9.5, y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.87))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def _rank_key(run: SketchRunMetrics) -> tuple[Any, ...]:
    if run.status != "ok":
        return (-2, 0, -10.0, -1.0, -1.0)
    p1 = run.pillar1_visual
    p2 = run.pillar2_engineering
    p3 = run.pillar3_accessibility
    block_f1 = p1.gt_agreement.block_f1 if p1.gt_agreement else (p1.ir_mean_iou or 0.0)
    return (
        1 if p2.compile_ok else -1,
        1 if p2.validation_passed else 0,
        -(p3.axe_score if p3.axe_score is not None else 1.0),
        round((p1.clip_score or 0.0) + (p1.ssim_score or 0.0), 6),
        block_f1,
    )


def select_example_cases(
    runs: Sequence[SketchRunMetrics],
    *,
    variant: str = "proposed",
) -> dict[str, SketchRunMetrics]:
    """Select representative ``best``, ``typical``, and ``failure`` runs (F-131)."""
    pool = [r for r in runs if r.variant == variant] or list(runs)
    if not pool:
        return {}
    ranked = sorted(pool, key=_rank_key)
    failure = ranked[0]
    best = ranked[-1]
    mid_idx = len(ranked) // 2
    typical = ranked[mid_idx]
    if len(ranked) >= 3 and (typical is failure or typical is best):
        typical = ranked[1]
    return {"best": best, "typical": typical, "failure": failure}


def export_tables(
    aggregated: Mapping[str, Any],
    runs: Sequence[SketchRunMetrics],
    output_dir: Path,
) -> dict[str, Path]:
    """Export CSV and LaTeX summary/per-sketch results tables (F-131)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. Per-sketch CSV
    per_sketch_csv = output_dir / "per_sketch_metrics.csv"
    with per_sketch_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "variant",
                "sketch_id",
                "split",
                "page_type",
                "difficulty",
                "repeat_index",
                "status",
                "outcome",
                "clip_score",
                "ssim_score",
                "ir_mean_iou",
                "block_f1",
                "type_accuracy",
                "text_edit_similarity",
                "position_mean_iou",
                "compile_ok",
                "dom_similarity",
                "validation_passed",
                "axe_score",
                "has_axe_violation",
                "lighthouse_score",
                "independent_auditor",
                "total_duration_ms",
                "semantic_calls_used",
                "total_failovers",
                "total_tokens",
                "serving_models",
                "pinned_model",
            ]
        )
        for r in runs:
            gt = r.pillar1_visual.gt_agreement
            writer.writerow(
                [
                    r.variant,
                    r.sketch_id,
                    r.split,
                    r.page_type,
                    r.difficulty,
                    r.repeat_index,
                    r.status,
                    r.outcome,
                    r.pillar1_visual.clip_score,
                    r.pillar1_visual.ssim_score,
                    r.pillar1_visual.ir_mean_iou,
                    gt.block_f1 if gt else "",
                    gt.type_accuracy if gt else "",
                    gt.text_edit_similarity if gt else "",
                    gt.position_mean_iou if gt else "",
                    r.pillar2_engineering.compile_ok,
                    r.pillar2_engineering.dom_similarity,
                    r.pillar2_engineering.validation_passed,
                    r.pillar3_accessibility.axe_score,
                    r.pillar3_accessibility.has_axe_violation,
                    r.pillar3_accessibility.lighthouse_score,
                    r.pillar3_accessibility.independent_auditor,
                    r.pillar4_efficiency.total_duration_ms,
                    r.pillar4_efficiency.semantic_calls_used,
                    r.pillar4_efficiency.total_failovers,
                    r.pillar4_efficiency.total_tokens,
                    ";".join(r.pillar4_efficiency.serving_models),
                    r.pillar4_efficiency.pinned_model or "",
                ]
            )
    paths["per_sketch_csv"] = per_sketch_csv

    # 2. Summary CSV across variants
    variants_dict: Mapping[str, Any] = aggregated.get("variants") or {}
    summary_csv = output_dir / "summary_metrics.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "variant",
                "total_runs",
                "ok_runs",
                "clip_mean_std",
                "ssim_mean_std",
                "block_f1_mean_std",
                "text_sim_mean_std",
                "pos_iou_mean_std",
                "compile_success_rate",
                "dom_similarity_mean_std",
                "axe_score_mean_std",
                "pages_with_violation_share",
                "lighthouse_score_mean_std",
                "independent_auditor",
                "duration_s_mean_std",
                "calls_mean_std",
                "tokens_mean_std",
            ]
        )
        for v_name, v_data in variants_dict.items():
            ov = v_data["overall"]
            p1 = ov["pillar1_visual"]
            p2 = ov["pillar2_engineering"]
            p3 = ov["pillar3_accessibility"]
            p4 = ov["pillar4_efficiency"]
            writer.writerow(
                [
                    v_name,
                    ov["total_runs"],
                    ov["ok_runs"],
                    _fmt_spread(p1["clip_score"]),
                    _fmt_spread(p1["ssim_score"]),
                    _fmt_spread(p1["block_f1"]),
                    _fmt_spread(p1["text_edit_similarity"]),
                    _fmt_spread(p1["position_mean_iou"]),
                    _fmt_num(p2["compile_success_rate"]),
                    _fmt_spread(p2["dom_similarity"]),
                    _fmt_spread(p3["axe_score"], digits=4),
                    _fmt_num(p3["pages_with_violation_share"]),
                    _fmt_spread(p3["lighthouse_score"]),
                    p3["independent_auditor"],
                    _fmt_spread(p4["total_duration_ms"], digits=2, scale=0.001),
                    _fmt_spread(p4["semantic_calls_used"], digits=2),
                    _fmt_spread(p4["total_tokens"], digits=1),
                ]
            )
    paths["summary_csv"] = summary_csv

    # 3. Summary LaTeX table (F-131)
    summary_tex = output_dir / "summary_table.tex"
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{End-to-end evaluation summary across the four pillars (mean $\pm$ std across repeated runs).}",
        r"\label{tab:eval-summary}",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"Variant & CLIP & SSIM & Block F1 & Compile & DOM Sim & Axe & Lighthouse & Time (s) & Tokens \\",
        r"\midrule",
    ]
    for v_name, v_data in variants_dict.items():
        ov = v_data["overall"]
        p1 = ov["pillar1_visual"]
        p2 = ov["pillar2_engineering"]
        p3 = ov["pillar3_accessibility"]
        p4 = ov["pillar4_efficiency"]
        compile_pct = f"{p2['compile_success_rate'] * 100:.1f}\\%"
        row_cells = [
            escape_latex(v_name),
            _fmt_spread_latex(p1["clip_score"]),
            _fmt_spread_latex(p1["ssim_score"]),
            _fmt_spread_latex(p1["block_f1"]),
            compile_pct,
            _fmt_spread_latex(p2["dom_similarity"]),
            _fmt_spread_latex(p3["axe_score"], digits=4),
            _fmt_spread_latex(p3["lighthouse_score"], digits=2),
            _fmt_spread_latex(p4["total_duration_ms"], digits=2, scale=0.001),
            _fmt_spread_latex(p4["total_tokens"], digits=0),
        ]
        tex_lines.append(" & ".join(row_cells) + r" \\")
    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    summary_tex.write_text("\n".join(tex_lines), encoding="utf-8")
    paths["summary_tex"] = summary_tex

    # 4. Per-sketch LaTeX table for primary variant
    primary_variant = "proposed" if "proposed" in variants_dict else next(iter(variants_dict), None)
    per_sketch_tex = output_dir / "per_sketch_table.tex"
    ps_lines = [
        r"\begin{table}[t]",
        r"\centering",
        escape_latex(f"Per-sketch results ({primary_variant or 'none'})").join(
            [r"\caption{", r".}"]
        ),
        r"\label{tab:eval-per-sketch}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Sketch & CLIP & SSIM & Block F1 & Compile & Axe & Lighthouse & Time (s) \\",
        r"\midrule",
    ]
    if primary_variant is not None:
        per_sketch_map = variants_dict[primary_variant].get("per_sketch") or {}
        for sid, s_ov in sorted(per_sketch_map.items()):
            p1 = s_ov["pillar1_visual"]
            p2 = s_ov["pillar2_engineering"]
            p3 = s_ov["pillar3_accessibility"]
            p4 = s_ov["pillar4_efficiency"]
            row_cells = [
                escape_latex(sid),
                _fmt_spread_latex(p1["clip_score"]),
                _fmt_spread_latex(p1["ssim_score"]),
                _fmt_spread_latex(p1["block_f1"]),
                f"{p2['compile_success_rate'] * 100:.0f}\\%",
                _fmt_spread_latex(p3["axe_score"], digits=4),
                _fmt_spread_latex(p3["lighthouse_score"], digits=2),
                _fmt_spread_latex(p4["total_duration_ms"], digits=2, scale=0.001),
            ]
            ps_lines.append(" & ".join(row_cells) + r" \\")
    ps_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    per_sketch_tex.write_text("\n".join(ps_lines), encoding="utf-8")
    paths["per_sketch_tex"] = per_sketch_tex

    return paths


def generate_report_bundle(
    batch_dir: Path,
    output_dir: Path | None = None,
    *,
    dpi: int = 200,
    primary_variant: str = "proposed",
) -> dict[str, Any]:
    """Generate report-ready tables and comparison figures from a completed batch folder (F-131)."""
    out_dir = output_dir or (batch_dir / "report")
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_path = batch_dir / "runs.json"
    if not runs_path.is_file():
        raise FileNotFoundError(f"Batch runs file not found: {runs_path}")

    raw_runs = json.loads(runs_path.read_text(encoding="utf-8"))
    runs = [SketchRunMetrics.model_validate(item) for item in raw_runs]
    aggregated = aggregate_run_metrics(runs)

    tables = export_tables(aggregated, runs, out_dir / "tables")
    examples = select_example_cases(runs, variant=primary_variant)

    figures_dir = out_dir / "figures"
    example_figures: dict[str, str] = {}
    for role, run in examples.items():
        item_dir = batch_dir / run.variant / run.sketch_id / f"rep_{run.repeat_index}"
        fig_path = figures_dir / f"example_{role}_{run.variant}_{run.sketch_id}_rep{run.repeat_index}.png"
        render_comparison_figure(item_dir, run, fig_path, dpi=dpi)
        example_figures[role] = str(fig_path)

    all_figures: list[str] = []
    for run in runs:
        if run.repeat_index != 1:
            continue
        item_dir = batch_dir / run.variant / run.sketch_id / f"rep_{run.repeat_index}"
        fig_path = figures_dir / f"{run.variant}_{run.sketch_id}_rep{run.repeat_index}.png"
        render_comparison_figure(item_dir, run, fig_path, dpi=dpi)
        all_figures.append(str(fig_path))

    bundle = {
        "batch_dir": str(batch_dir),
        "report_dir": str(out_dir),
        "tables": {k: str(v) for k, v in tables.items()},
        "examples": {
            role: {
                "sketch_id": r.sketch_id,
                "variant": r.variant,
                "repeat_index": r.repeat_index,
                "figure": example_figures[role],
            }
            for role, r in examples.items()
        },
        "figures": all_figures,
    }
    manifest_path = out_dir / "report_manifest.json"
    manifest_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    bundle["manifest_path"] = str(manifest_path)
    return bundle


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate CSV/LaTeX tables and comparison figures from a batch directory (F-131)."
    )
    parser.add_argument("batch_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--variant", default="proposed")
    args = parser.parse_args(list(argv) if argv is not None else None)

    bundle = generate_report_bundle(
        args.batch_dir,
        output_dir=args.output_dir,
        dpi=args.dpi,
        primary_variant=args.variant,
    )
    print(f"Report bundle written -> {bundle['manifest_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
