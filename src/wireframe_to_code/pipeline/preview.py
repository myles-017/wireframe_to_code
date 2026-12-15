"""CLI helper for P8 Milestone M2 visual checkpoint: real sketch -> compiled TSX + Vite preview.

Usage (from project root):
    src/.venv/bin/python -m wireframe_to_code.pipeline.preview --sketches S01 S03 S06 S08
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from wireframe_to_code.config import AppConfig
from wireframe_to_code.emit.toolchain import GENERATED_DIR, toolchain_available, typecheck
from wireframe_to_code.grounding.preview import load_dev_sketch_paths
from wireframe_to_code.pipeline.orchestrator import IRSchemaExhaustedError, Pipeline
from wireframe_to_code.pipeline.stubs import StubValidatorStage

DEFAULT_SKETCHES = ["S01", "S03", "S06", "S08"]


def _save_preview_sketch(src_path: Path, dst_path: Path, *, max_side: int = 1200) -> Path:
    """Save an EXIF-oriented, web-sized JPEG copy of the original sketch for Vite side-by-side preview."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")
        w, h = img.size
        longest = max(w, h)
        if longest > max_side:
            scale = max_side / longest
            img = img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
        img.save(dst_path, format="JPEG", quality=82, optimize=True)
    return dst_path


def run_m2_preview(
    sketch_items: list[tuple[str, Path]],
    output_dir: Path,
    *,
    web_dir: Path | None = GENERATED_DIR,
    pipeline: Pipeline | None = None,
    config: AppConfig | None = None,
    run_tsc: bool = True,
) -> dict[str, Any]:
    """Run the full M2 pipeline on dev sketches, save artifacts, and optionally populate Vite preview."""
    cfg = config or AppConfig()
    pipe = pipeline or Pipeline(config=cfg, validator=StubValidatorStage())

    output_dir.mkdir(parents=True, exist_ok=True)
    if web_dir is not None:
        web_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    manifest_entries: list[dict[str, str]] = []
    md_lines: list[str] = [
        "# P8 Milestone M2 — Sketch-to-Code Visual Review",
        "",
        "| Sketch | Status | Model | Calls | Re-prompts | Elements | Uncertain | Total ms |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for sid, path in sketch_items:
        rec: dict[str, Any] = {"sketch_id": sid, "source": str(path)}
        try:
            result = pipe.run(path)
            ir = result.ir or {}
            elements = ir.get("elements") if isinstance(ir, dict) else []
            element_count = len(elements) if isinstance(elements, list) else 0
            reprompts = sum(1 for t in result.stage_traces if t.stage == "ground_reprompt")
            total_ms = sum(t.duration_ms for t in result.stage_traces)
            last_call = result.call_records[-1] if result.call_records else None
            model_id = last_call.serving_model_id if last_call else "stub"
            provider = last_call.serving_provider if last_call else "stub"
            failovers = sum(c.failover_count for c in result.call_records)
            uncertain = list(result.validation_report.uncertain_labels)

            tsx_path = output_dir / f"{sid}.tsx"
            ir_path = output_dir / f"{sid}_ir.json"
            tsx_path.write_text(result.tsx_code, encoding="utf-8")
            ir_path.write_text(json.dumps(ir, indent=2), encoding="utf-8")

            rec.update(
                {
                    "status": "ok",
                    "model_id": model_id,
                    "provider": provider,
                    "semantic_calls_used": result.semantic_calls_used,
                    "reprompts": reprompts,
                    "failovers": failovers,
                    "element_count": element_count,
                    "uncertain_labels": uncertain,
                    "total_ms": round(total_ms, 1),
                    "stage_timings_ms": {t.stage: round(t.duration_ms, 1) for t in result.stage_traces},
                    "tsx_path": str(tsx_path),
                    "ir_path": str(ir_path),
                }
            )
            (output_dir / f"{sid}_summary.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")

            if web_dir is not None:
                web_tsx = web_dir / f"{sid}.tsx"
                web_sketch = web_dir / f"{sid}_sketch.jpg"
                web_tsx.write_text(result.tsx_code, encoding="utf-8")
                _save_preview_sketch(path, web_sketch)
                desc = (
                    f"M2 sketch {sid} | model={model_id} | calls={result.semantic_calls_used} "
                    f"(re-prompts={reprompts}) | elements={element_count} | uncertain={len(uncertain)}"
                )
                manifest_entries.append(
                    {
                        "name": sid,
                        "description": desc,
                        "file": web_tsx.name,
                        "sketch": web_sketch.name,
                    }
                )

            md_lines.append(
                f"| `{sid}` | ok | `{model_id}` | {result.semantic_calls_used} | {reprompts} | "
                f"{element_count} | {len(uncertain)} | {total_ms:.0f} |"
            )
        except IRSchemaExhaustedError as exc:
            rec.update(
                {
                    "status": "schema_exhausted",
                    "error": str(exc),
                    "attempts": exc.attempts,
                    "error_report": exc.error_report,
                }
            )
            md_lines.append(f"| `{sid}` | schema_exhausted | - | {exc.attempts} | - | - | - | - |")
        except Exception as exc:  # noqa: BLE001
            rec.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
            md_lines.append(f"| `{sid}` | error | - | - | - | - | - | - |")

        records.append(rec)

    if web_dir is not None and manifest_entries:
        (web_dir / "manifest.json").write_text(
            json.dumps(manifest_entries, indent=2) + "\n",
            encoding="utf-8",
        )

    tsc_ok: bool | None = None
    tsc_output = ""
    if run_tsc and web_dir is not None and manifest_entries:
        if toolchain_available():
            res = typecheck()
            tsc_ok = res.ok
            tsc_output = res.output
        else:
            tsc_output = "Node toolchain not available; skipped tsc."

    summary = {
        "sketches": records,
        "output_dir": str(output_dir),
        "web_dir": str(web_dir) if web_dir is not None else None,
        "tsc_strict_ok": tsc_ok,
        "tsc_output": tsc_output,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines.extend(["", f"- `tsc --strict`: **{'OK' if tsc_ok else ('SKIPPED' if tsc_ok is None else 'FAILED')}**"])
    if tsc_output and tsc_ok is False:
        md_lines.extend(["", "```", tsc_output.strip(), "```"])
    (output_dir / "report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run P8 Milestone M2 preview on dev sketches.")
    parser.add_argument(
        "--sketches",
        nargs="+",
        default=DEFAULT_SKETCHES,
        help="Dev sketch IDs from data/split.json (default: S01 S03 S06 S08).",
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
        default=Path("src/reviews/p8_preview"),
        help="Directory for M2 preview artifacts.",
    )
    parser.add_argument(
        "--web-dir",
        type=Path,
        default=GENERATED_DIR,
        help="Target directory for Vite preview TSX + sketch copies.",
    )
    parser.add_argument("--no-web", action="store_true", help="Do not write into src/web/generated/.")
    parser.add_argument("--skip-tsc", action="store_true", help="Skip strict tsc compile check.")
    args = parser.parse_args(argv)

    sketch_items = load_dev_sketch_paths(args.split_file, args.sketches_dir, args.sketches)
    summary = run_m2_preview(
        sketch_items,
        args.output_dir,
        web_dir=None if args.no_web else args.web_dir,
        run_tsc=not args.skip_tsc,
    )

    for rec in summary["sketches"]:
        if rec["status"] == "ok":
            print(
                f"[{rec['sketch_id']}] OK | model={rec['model_id']} | calls={rec['semantic_calls_used']} "
                f"(re-prompts={rec['reprompts']}) | elements={rec['element_count']} | "
                f"uncertain={len(rec['uncertain_labels'])} | {rec['total_ms']:.0f}ms"
            )
        else:
            print(f"[{rec['sketch_id']}] {rec['status'].upper()}: {rec.get('error', '')}")

    if summary["tsc_strict_ok"] is not None:
        print("tsc --strict:", "OK" if summary["tsc_strict_ok"] else "FAILED")
        if not summary["tsc_strict_ok"] and summary["tsc_output"]:
            print(summary["tsc_output"])
    print(f"Report written to {args.output_dir / 'report.md'}")

    all_ok = all(r["status"] == "ok" for r in summary["sketches"])
    tsc_pass = summary["tsc_strict_ok"] is not False
    return 0 if (all_ok and tsc_pass) else 1


if __name__ == "__main__":
    raise SystemExit(main())
