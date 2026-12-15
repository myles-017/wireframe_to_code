"""CLI helper for P7 human visual review checkpoint: fused & uncertain labels with sketch crops.

Usage (from project root):
    src/.venv/bin/python -m wireframe_to_code.fusion.preview --sketches S01 S03 S06 S08
"""

from __future__ import annotations

import argparse
import io
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from PIL import Image

from wireframe_to_code.config import AppConfig
from wireframe_to_code.fusion.fuse import extract_uncertain_labels
from wireframe_to_code.fusion.stage import build_ir
from wireframe_to_code.grounding.preview import load_dev_sketch_paths
from wireframe_to_code.grounding.stage import VisionGroundingStage
from wireframe_to_code.ocr.engines import OCRChannelStage
from wireframe_to_code.pipeline.contracts import GrounderStage, OCRStage
from wireframe_to_code.preprocess.pipeline import preprocess
from wireframe_to_code.providers.chain import ModelChainClient


def _bbox_dict(raw_bbox: Any) -> dict[str, float]:
    if isinstance(raw_bbox, dict):
        return {k: float(raw_bbox[k]) for k in ("x", "y", "w", "h")}
    if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
        return {
            "x": float(raw_bbox[0]),
            "y": float(raw_bbox[1]),
            "w": float(raw_bbox[2]),
            "h": float(raw_bbox[3]),
        }
    raise ValueError(f"Unsupported bbox format: {raw_bbox!r}")


def save_element_crop(
    image_bytes: bytes,
    raw_bbox: Any,
    out_path: Path,
    *,
    pad_px: int = 6,
) -> Path:
    """Save a padded crop of ``raw_bbox`` from ``image_bytes`` as PNG."""
    bbox = _bbox_dict(raw_bbox)
    with Image.open(io.BytesIO(image_bytes)) as src:
        rgb = src.convert("RGB")
        w, h = rgb.size
        x1 = max(0, int(round(bbox["x"] * w)) - pad_px)
        y1 = max(0, int(round(bbox["y"] * h)) - pad_px)
        x2 = min(w, int(round((bbox["x"] + bbox["w"]) * w)) + pad_px)
        y2 = min(h, int(round((bbox["y"] + bbox["h"]) * h)) + pad_px)
        if x2 <= x1:
            x2 = min(w, x1 + 1)
        if y2 <= y1:
            y2 = min(h, y1 + 1)
        crop = rgb.crop((x1, y1, x2, y2))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        crop.save(out_path, format="PNG")
    return out_path


def run_preview(
    sketch_items: list[tuple[str, Path]],
    output_dir: Path,
    *,
    config: AppConfig | None = None,
    grounder: GrounderStage | None = None,
    ocr: OCRStage | None = None,
) -> list[dict[str, Any]]:
    """Run preprocess + parallel perception + fusion/post-processing on dev sketches."""
    cfg = config or AppConfig()
    g_stage: GrounderStage = grounder or VisionGroundingStage(
        client=ModelChainClient(cfg.provider_chain)
    )
    o_stage: OCRStage = ocr or OCRChannelStage()

    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    md_lines: list[str] = [
        "# P7 Fusion & Uncertain-Label Review",
        "",
    ]

    for sid, path in sketch_items:
        record: dict[str, Any] = {"sketch_id": sid, "source": str(path)}
        try:
            pre = preprocess(path.read_bytes(), config=cfg)
            result = build_ir(pre, cfg, grounder=g_stage, ocr=o_stage)

            ir_data = result.candidate_ir.data
            elements = ir_data.get("elements", [])
            details_by_id = {d.element_id: d for d in result.fusion_details}
            uncertain = extract_uncertain_labels(ir_data)

            crops_dir = output_dir / f"{sid}_crops"
            label_rows: list[dict[str, Any]] = []
            for el in elements:
                if el.get("type") == "page":
                    continue
                el_id = str(el.get("id", "?"))
                detail = details_by_id.get(el_id)
                label = el.get("label")
                if not label and detail is None:
                    continue
                crop_path = save_element_crop(
                    pre.image_bytes,
                    el["bbox"],
                    crops_dir / f"{el_id}.png",
                )
                label_rows.append(
                    {
                        "element_id": el_id,
                        "type": el.get("type"),
                        "llm_label": detail.llm_label if detail else None,
                        "ocr_text": detail.ocr_text if detail else None,
                        "ocr_confidence": el.get("ocr_confidence"),
                        "chosen_label": label,
                        "source": detail.source if detail else "fallback",
                        "uncertain": bool(el.get("uncertain", False)),
                        "crop_path": str(crop_path),
                    }
                )

            ir_path = output_dir / f"{sid}_candidate_ir.json"
            fusion_path = output_dir / f"{sid}_fusion.json"
            ir_path.write_text(json.dumps(ir_data, indent=2), encoding="utf-8")
            fusion_payload = {
                "sketch_id": sid,
                "model_id": result.draft.model_id,
                "ocr_engine": result.ocr.engine,
                "ocr_item_count": len(result.ocr.items),
                "element_count": len(elements),
                "uncertain_labels": uncertain,
                "fusion_details": [asdict(d) for d in result.fusion_details],
                "label_rows": label_rows,
            }
            fusion_path.write_text(json.dumps(fusion_payload, indent=2), encoding="utf-8")

            md_lines.append(
                f"## {sid} (model=`{result.draft.model_id}`, ocr=`{result.ocr.engine}`, "
                f"ocr_boxes={len(result.ocr.items)}, uncertain={len(uncertain)})"
            )
            md_lines.append("")
            md_lines.append("| ID | Type | LLM | OCR | OCR Conf | Chosen | Source | Uncertain | Crop |")
            md_lines.append("|---|---|---|---|---|---|---|---|---|")
            for row in label_rows:
                flag = "YES" if row["uncertain"] else "no"
                conf_s = f"{row['ocr_confidence']:.2f}" if row["ocr_confidence"] is not None else "-"
                md_lines.append(
                    f"| `{row['element_id']}` | `{row['type']}` | "
                    f"{row['llm_label'] or '-'} | {row['ocr_text'] or '-'} | {conf_s} | "
                    f"{row['chosen_label'] or '-'} | {row['source']} | **{flag}** | `{row['crop_path']}` |"
                )
            md_lines.append("")

            record.update(
                {
                    "status": "ok",
                    "model_id": result.draft.model_id,
                    "ocr_engine": result.ocr.engine,
                    "ocr_item_count": len(result.ocr.items),
                    "element_count": len(elements),
                    "uncertain_count": len(uncertain),
                    "uncertain_labels": uncertain,
                    "candidate_ir_path": str(ir_path),
                    "fusion_path": str(fusion_path),
                }
            )
        except Exception as exc:  # noqa: BLE001
            record.update({"status": "error", "error": str(exc)})
            md_lines.append(f"## {sid} — ERROR: {exc}")
            md_lines.append("")
        records.append(record)

    (output_dir / "summary.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    (output_dir / "report.md").write_text("\n".join(md_lines), encoding="utf-8")
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run P7 parallel OCR+grounding fusion on dev sketches and export label crops."
    )
    parser.add_argument(
        "--sketches",
        nargs="+",
        default=None,
        help="Dev sketch IDs from data/split.json (default: first 4 dev sketches).",
    )
    parser.add_argument("--split", type=Path, default=Path("data/split.json"))
    parser.add_argument("--sketches-dir", type=Path, default=Path("data/sketches"))
    parser.add_argument("--out", type=Path, default=Path("src/reviews/p7_preview"))
    parser.add_argument("--model", type=str, default=None, help="Pin a single model_id.")
    args = parser.parse_args(argv)

    cfg = (
        AppConfig().with_overrides({"provider_chain": {"pinned_model": args.model}})
        if args.model
        else AppConfig()
    )
    items = load_dev_sketch_paths(args.split, args.sketches_dir, requested_ids=args.sketches)
    records = run_preview(items, args.out, config=cfg)

    for rec in records:
        if rec["status"] == "ok":
            print(
                f"{rec['sketch_id']}: {rec['element_count']} elements, "
                f"{rec['ocr_item_count']} OCR boxes ({rec['ocr_engine']}), "
                f"{rec['uncertain_count']} uncertain -> {rec['fusion_path']}"
            )
        else:
            print(f"{rec['sketch_id']}: ERROR -> {rec['error']}")
    print(f"Review table written to {args.out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
