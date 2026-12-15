"""Dev-only CLI for the P9 validation 🔍 checkpoint (offline synthetic fixtures only).

Usage (from project root):
    src/.venv/bin/python -m wireframe_to_code.validation.preview
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from wireframe_to_code.a11y.stage import RuleA11yStage
from wireframe_to_code.config import AppConfig
from wireframe_to_code.emit.stage import RuleEmitterStage
from wireframe_to_code.emit.toolchain import SRC_DIR
from wireframe_to_code.ir.models import IR
from wireframe_to_code.layout.planner import plan_layout
from wireframe_to_code.pipeline.contracts import EmittedComponent
from wireframe_to_code.preprocess.pipeline import preprocess
from wireframe_to_code.validation.models import DefectReport
from wireframe_to_code.validation.renderer import ComponentRenderer
from wireframe_to_code.validation.sandbox import ComponentCompiler
from wireframe_to_code.validation.stage import validate
from wireframe_to_code.validation.visual import VisualEmbeddingScorer

DEFAULT_OUTPUT_DIR = SRC_DIR / "reviews" / "p9_preview"
SYNTHETIC_IR_PATH = SRC_DIR / "tests" / "fixtures" / "ir" / "synthetic_landing.json"
SYNTHETIC_SKETCH_PATH = SRC_DIR / "tests" / "fixtures" / "sketches" / "synthetic_landing.png"

GOOD_SYNTHETIC_TSX = """// Synthetic good validation case matching synthetic_landing.json structure and layout.

const PLACEHOLDER_SRC =
  "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 160 90' preserveAspectRatio='none'%3E%3Crect width='160' height='90' fill='%23f8fafc'/%3E%3Cpath d='M0 0L160 90M160 0L0 90' stroke='%23cbd5e1' stroke-width='1' fill='none' vector-effect='non-scaling-stroke'/%3E%3C/svg%3E";

export interface ListItemData {
  id: string;
  text0: string;
}

export interface Props {
  nav1AriaLabel: string;
  listItemItems: ListItemData[];
  heroHeading1Text: string;
  heroText1Text: string;
  ctaBtn1Text: string;
}

export const defaultProps: Props = {
  nav1AriaLabel: "Navigation",
  listItemItems: [
    { id: "item-0", text0: "Home" },
    { id: "item-1", text0: "Features" },
    { id: "item-2", text0: "Pricing" },
  ],
  heroHeading1Text: "Synthetic Landing",
  heroText1Text: "Short synthetic copy block",
  ctaBtn1Text: "Get Started",
};

function ListItem({ item }: { item: ListItemData }) {
  return (
    <li>
      <a href="#" className="underline text-blue-700">
        {item.text0}
      </a>
    </li>
  );
}

export default function GeneratedWireframe(props: Partial<Props> = {}) {
  const p: Props = { ...defaultProps, ...props };
  return (
    <div
      data-ir-id="page_1"
      className="flex flex-col gap-[4vh] px-[4%] py-[4vh] min-h-screen w-full bg-white text-slate-900"
    >
      <header
        data-ir-id="header_1"
        className="flex flex-col justify-center px-[2%] py-[2vh] min-h-[12vh] w-full border border-slate-300 bg-white"
      >
        <nav
          data-ir-id="nav_1"
          aria-label={p.nav1AriaLabel}
          className="flex items-center justify-end w-7/12 min-h-[8vh] self-end"
        >
          <ul className="flex flex-wrap gap-4">
            {p.listItemItems.map((item) => (
              <ListItem key={item.id} item={item} />
            ))}
          </ul>
        </nav>
      </header>
      <main className="flex flex-col w-full md:h-[42vh]">
        <div className="grid grid-cols-1 gap-[4%] w-full h-full md:grid-cols-2">
          <img
            data-ir-id="hero_img_1"
            src={PLACEHOLDER_SRC}
            alt=""
            className="w-full aspect-video md:aspect-auto md:h-full border bg-slate-50 border-slate-300"
          />
          <div className="flex flex-col gap-[3vh] h-full">
            <h1
              data-ir-id="hero_heading_1"
              className="flex items-center w-full min-h-[10vh] px-3 text-xl font-bold text-slate-900 border border-slate-300"
            >
              {p.heroHeading1Text}
            </h1>
            <p
              data-ir-id="hero_text_1"
              className="flex items-center w-full min-h-[14vh] text-slate-700"
            >
              {p.heroText1Text}
            </p>
            <button
              data-ir-id="cta_btn_1"
              type="button"
              className="w-1/2 min-h-[8vh] bg-blue-700 text-white hover:bg-blue-800"
            >
              {p.ctaBtn1Text}
            </button>
          </div>
        </div>
      </main>
    </div>
  );
}
"""

BAD_SYNTHETIC_TSX = """// Synthetic bad validation case: fails axe-core WCAG 2.1 A/AA, IoU/DOM structure, and visual alignment.

const PLACEHOLDER_SRC =
  "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 160 90' preserveAspectRatio='none'%3E%3Crect width='160' height='90' fill='%23f8fafc'/%3E%3Cpath d='M0 0L160 90M160 0L0 90' stroke='%23cbd5e1' stroke-width='1' fill='none' vector-effect='non-scaling-stroke'/%3E%3C/svg%3E";

const ROWS = [0, 1, 2, 3, 4, 5];

export default function GeneratedWireframe() {
  return (
    <div className="flex flex-col gap-3 p-6 min-h-screen w-full bg-slate-100">
      <div className="grid grid-cols-3 gap-3 w-full">
        {ROWS.map((idx) => (
          <section key={idx} className="flex flex-col gap-2 p-4 bg-white border border-slate-300">
            <h2 className="text-slate-300">Row {idx}</h2>
            <p data-ir-id={idx === 0 ? "hero_text_1" : undefined} className="text-slate-300">
              Low-contrast text
            </p>
            <input type="text" className="border border-slate-200 bg-white text-slate-300 h-10" />
            <button type="button" className="bg-slate-200 text-slate-300 h-10" />
          </section>
        ))}
      </div>
      <img
        data-ir-id="hero_img_1"
        src={PLACEHOLDER_SRC}
        className="w-1/5 self-end aspect-square border border-slate-300"
      />
    </div>
  );
}
"""

COMPILE_FAIL_TSX = """export default function GeneratedWireframe() {
  const brokenCount: number = "not_a_number";
  return <main>{brokenCount}</main>;
}
"""


def _build_side_by_side_comparison(
    sketch_path: Path,
    wireframe_path: Path,
    desktop_path: Path,
    out_path: Path,
    *,
    panel_height: int = 440,
) -> Path:
    """Save a 3-panel comparison image: Sketch | Neutral Wireframe View | Desktop Render."""
    panels: list[tuple[str, Image.Image]] = []
    for title, path in (
        ("1. Preprocessed Sketch", sketch_path),
        ("2. Neutral Wireframe View", wireframe_path),
        ("3. Desktop Render (1280x800)", desktop_path),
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


def run_p9_preview(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    config: AppConfig | None = None,
    compiler: ComponentCompiler | None = None,
    renderer: ComponentRenderer | None = None,
    clip_scorer: VisualEmbeddingScorer | None = None,
) -> dict[str, Any]:
    """Run P9 validation on synthetic good, bad, M2-emitted, and compile-fail cases."""
    cfg = config or AppConfig()
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_ir = json.loads(SYNTHETIC_IR_PATH.read_text(encoding="utf-8"))
    ir = IR.model_validate(raw_ir).model_dump(mode="json")
    preprocessed = preprocess(SYNTHETIC_SKETCH_PATH.read_bytes(), cfg)

    # Deterministic M2 output (layout -> a11y -> emit) for comparison alongside crafted good/bad cases.
    layout_dom = plan_layout(ir, cfg)
    a11y_dom = RuleA11yStage().run(layout_dom, cfg)
    emitted_m2 = RuleEmitterStage().run(a11y_dom, ir, cfg)

    cases: list[tuple[str, EmittedComponent, str]] = [
        (
            "good_case",
            EmittedComponent(
                tsx_code=GOOD_SYNTHETIC_TSX,
                accessible_dom_xml=a11y_dom.xml_tree,
            ),
            "Crafted accessible TSX aligned to synthetic_landing IR boxes",
        ),
        (
            "bad_case",
            EmittedComponent(
                tsx_code=BAD_SYNTHETIC_TSX,
                accessible_dom_xml=a11y_dom.xml_tree,
            ),
            "Crafted defective TSX with WCAG violations, missing IR elements, and layout mismatch",
        ),
        (
            "emitted_m2_case",
            emitted_m2,
            "Unmodified P2-P4 deterministic emitter output on synthetic_landing.json",
        ),
        (
            "compile_fail_case",
            EmittedComponent(
                tsx_code=COMPILE_FAIL_TSX,
                accessible_dom_xml=a11y_dom.xml_tree,
            ),
            "Intentional strict TypeScript error verifying F-080 short-circuit",
        ),
    ]

    results: dict[str, DefectReport] = {}
    comparisons: dict[str, str] = {}

    for case_name, component, _desc in cases:
        case_dir = output_dir / case_name
        report = validate(
            component,
            ir,
            preprocessed,
            cfg,
            compiler=compiler,
            renderer=renderer,
            clip_scorer=clip_scorer,
            artifact_dir=case_dir,
        )
        results[case_name] = report

        sketch_file = case_dir / "sketch.png"
        wireframe_file = case_dir / "wireframe.png"
        desktop_file = case_dir / "desktop.png"
        if sketch_file.exists() and wireframe_file.exists() and desktop_file.exists():
            comp_file = _build_side_by_side_comparison(
                sketch_file,
                wireframe_file,
                desktop_file,
                output_dir / f"{case_name}_comparison.png",
            )
            comparisons[case_name] = str(comp_file)

    val_cfg = cfg.validation
    md_lines = [
        "# P9 Validation Stage — Visual Checkpoint Report",
        "",
        "Thresholds (Q#6 / Q#9 / Q#10): "
        f"`CLIP={val_cfg.clip_model_name} ({val_cfg.clip_pretrained})`, "
        f"`max_axe_score={val_cfg.max_axe_score}`, "
        f"`min_iou={val_cfg.min_iou}`, `min_dom_similarity={val_cfg.min_dom_similarity}`, "
        f"`min_clip={val_cfg.min_clip}`, `min_ssim={val_cfg.min_ssim}`.",
        "",
        "| Case | Overall | Compile | Axe Score (Violations / DOM) | Mean IoU | DOM Sim | CLIP | SSIM |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for case_name, _, desc in cases:
        rep = results[case_name]
        axe_cell = (
            "n/a"
            if rep.axe_score is None
            else f"{rep.axe_score:.4f} ({len(rep.axe_violations)} / {rep.dom_node_count})"
        )
        iou_cell = "n/a" if rep.mean_iou is None else f"{rep.mean_iou:.4f}"
        dom_cell = "n/a" if rep.dom_similarity is None else f"{rep.dom_similarity:.4f}"
        clip_cell = "n/a" if rep.clip_score is None else f"{rep.clip_score:.4f}"
        ssim_cell = "n/a" if rep.ssim_score is None else f"{rep.ssim_score:.4f}"
        md_lines.append(
            f"| `{case_name}` | **{'PASS' if rep.passed else 'FAIL'}** | "
            f"{'OK' if rep.compile_ok else f'FAIL ({len(rep.compile_diagnostics)})'} | "
            f"{axe_cell} | {iou_cell} | {dom_cell} | {clip_cell} | {ssim_cell} |"
        )

    md_lines.extend(["", "## Per-Case Details & Artifacts", ""])
    for case_name, _, desc in cases:
        rep = results[case_name]
        md_lines.append(f"### `{case_name}` — {'PASS' if rep.passed else 'FAIL'}")
        md_lines.append(f"- Description: {desc}")
        if case_name in comparisons:
            md_lines.append(f"- Side-by-side comparison: `{comparisons[case_name]}`")
        for key, path in sorted(rep.artifacts.items()):
            md_lines.append(f"- `{key}`: `{path}`")
        if rep.compile_diagnostics:
            md_lines.append(f"- Compile diagnostics: `{rep.compile_diagnostics[0]}`")
        if rep.iou_table:
            md_lines.append(f"- IoU table: `{json.dumps(rep.iou_table)}`")
        if rep.residual_issues:
            for issue in rep.residual_issues:
                md_lines.append(f"- Issue: {issue}")
        md_lines.append("")

    md_lines.extend(
        [
            "## Empirical Observation on `emitted_m2_case` (Input for Q#10)",
            "- Unmodified P2–P4 deterministic output (`emitted_m2_case`) passes `tsc` (`compile_ok=True`), "
            "has zero WCAG 2.1 A/AA violations (`axe_score=0.0`), `dom_similarity=1.0`, and high visual alignment "
            "(`clip_score` & `ssim_score` above thresholds), yet yields low 2D `mean_iou` because `layout/planner.py` "
            "emits horizontal sizing/gaps without vertical `h-*` heights, causing single-line text/buttons to shift "
            "upward relative to hand-drawn IR boxes.",
        ]
    )

    report_md_path = output_dir / "report.md"
    report_md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    summary = {
        "output_dir": str(output_dir),
        "report_md": str(report_md_path),
        "comparisons": comparisons,
        "cases": {k: v.model_dump(mode="json") for k, v in results.items()},
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run P9 validation checkpoint preview (synthetic fixtures).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output folder (default: {DEFAULT_OUTPUT_DIR})",
    )
    args = parser.parse_args(argv)
    summary = run_p9_preview(output_dir=args.output_dir)
    for case_name, case_data in summary["cases"].items():
        verdict = "PASS" if case_data["passed"] else "FAIL"
        print(
            f"{case_name}: {verdict} | compile={case_data['compile_ok']} "
            f"| axe={case_data['axe_score']} | mean_iou={case_data['mean_iou']} "
            f"| dom_sim={case_data['dom_similarity']} | clip={case_data['clip_score']} "
            f"| ssim={case_data['ssim_score']}"
        )
    print(f"Report written to {summary['report_md']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
