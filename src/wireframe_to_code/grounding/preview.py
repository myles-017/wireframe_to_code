"""CLI helper for P6 human visual review checkpoint: IR bounding-box overlays on dev sketches.

Usage (from project root):
    src/.venv/bin/python -m wireframe_to_code.grounding.preview --sketches S01 S03 S06 S08
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from wireframe_to_code.config import AppConfig
from wireframe_to_code.grounding.stage import ground
from wireframe_to_code.preprocess.pipeline import preprocess
from wireframe_to_code.providers.chain import ModelChainClient

_TYPE_COLOURS: dict[str, tuple[int, int, int]] = {
    "page": (100, 116, 139),
    "header": (37, 99, 235),
    "nav": (79, 70, 229),
    "footer": (51, 65, 85),
    "heading": (220, 38, 38),
    "text": (107, 114, 128),
    "label": (217, 119, 6),
    "button": (22, 163, 74),
    "input": (147, 51, 234),
    "image": (8, 145, 178),
    "card": (234, 88, 12),
    "list": (190, 24, 93),
}


def _bbox_dict(raw_bbox: Any) -> dict[str, float]:
    if isinstance(raw_bbox, dict):
        return {k: float(raw_bbox[k]) for k in ("x", "y", "w", "h")}
    if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
        return {"x": float(raw_bbox[0]), "y": float(raw_bbox[1]), "w": float(raw_bbox[2]), "h": float(raw_bbox[3])}
    raise ValueError(f"Unsupported bbox format: {raw_bbox!r}")


def draw_ir_overlay(image_bytes: bytes, elements: list[dict[str, Any]]) -> Image.Image:
    """Draw color-coded bounding boxes and type/id/label badges onto the sketch image."""
    with Image.open(io.BytesIO(image_bytes)) as src:
        canvas = src.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    w, h = canvas.size

    for el in elements:
        el_type = str(el.get("type", "unknown"))
        el_id = str(el.get("id", "?"))
        label = el.get("label")
        bbox = _bbox_dict(el["bbox"])

        x1 = max(0, min(w - 1, int(round(bbox["x"] * w))))
        y1 = max(0, min(h - 1, int(round(bbox["y"] * h))))
        x2 = max(x1 + 1, min(w - 1, int(round((bbox["x"] + bbox["w"]) * w))))
        y2 = max(y1 + 1, min(h - 1, int(round((bbox["y"] + bbox["h"]) * h))))

        colour = _TYPE_COLOURS.get(el_type, (15, 23, 42))
        line_w = 1 if el_type == "page" else 2
        draw.rectangle([x1, y1, x2, y2], outline=colour, width=line_w)

        if el_type == "page":
            continue

        tag = f"{el_id}:{el_type}"
        if label:
            short = str(label).strip()
            if len(short) > 18:
                short = short[:15] + "..."
            tag = f"{tag} [{short}]"

        text_box = draw.textbbox((0, 0), tag)
        tw = text_box[2] - text_box[0] + 6
        th = text_box[3] - text_box[1] + 4
        by1 = max(0, y1 - th) if y1 >= th else min(h - th, y1)
        bx1 = min(max(0, x1), max(0, w - tw))
        draw.rectangle([bx1, by1, bx1 + tw, by1 + th], fill=colour)
        draw.text((bx1 + 3, by1 + 2), tag, fill=(255, 255, 255))

    return canvas


def load_dev_sketch_paths(
    split_path: Path,
    sketches_dir: Path,
    requested_ids: list[str] | None = None,
    limit: int = 4,
) -> list[tuple[str, Path]]:
    """Resolve dev-only sketch paths from data/split.json, refusing any test-split ID (F-122)."""
    split = json.loads(split_path.read_text(encoding="utf-8"))
    dev_ids = list(split.get("dev", []))
    test_ids = set(split.get("test", []))

    chosen = requested_ids if requested_ids else dev_ids[:limit]
    resolved: list[tuple[str, Path]] = []
    for sid in chosen:
        if sid in test_ids:
            raise ValueError(
                f"Sketch '{sid}' belongs to the held-out test split in {split_path}; "
                "P6 visual review must use dev sketches only."
            )
        if sid not in dev_ids:
            raise ValueError(f"Sketch '{sid}' is not listed in dev split {dev_ids}.")
        matches = sorted(sketches_dir.glob(f"{sid}.*"))
        if not matches:
            raise FileNotFoundError(f"No image file found for sketch '{sid}' in {sketches_dir}.")
        resolved.append((sid, matches[0]))
    return resolved


def run_preview(
    sketch_items: list[tuple[str, Path]],
    output_dir: Path,
    *,
    config: AppConfig | None = None,
    client: ModelChainClient | None = None,
) -> list[dict[str, Any]]:
    """Preprocess and ground each dev sketch, writing overlay PNGs and draft JSON files."""
    cfg = config or AppConfig()
    chain = client or ModelChainClient(cfg.provider_chain)
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    for sid, path in sketch_items:
        record: dict[str, Any] = {"sketch_id": sid, "source": str(path)}
        try:
            pre = preprocess(path.read_bytes(), config=cfg)
            draft = ground(pre, chain, cfg)
            overlay = draw_ir_overlay(pre.image_bytes, draft.elements)

            overlay_path = output_dir / f"{sid}_overlay.png"
            draft_path = output_dir / f"{sid}_draft.json"
            overlay.save(overlay_path, format="PNG")
            draft_payload = {
                "sketch_id": sid,
                "model_id": draft.model_id,
                "provider": draft.provider,
                "aspect_ratio": pre.original_aspect_ratio,
                "elements": draft.elements,
                "failover_count": draft.call_result.failover_count if draft.call_result else 0,
                "latency_ms": draft.call_result.response.latency_ms if draft.call_result else None,
            }
            draft_path.write_text(json.dumps(draft_payload, indent=2), encoding="utf-8")

            record.update(
                {
                    "status": "ok",
                    "model_id": draft.model_id,
                    "provider": draft.provider,
                    "element_count": len(draft.elements),
                    "overlay_path": str(overlay_path),
                    "draft_path": str(draft_path),
                }
            )
        except Exception as exc:  # noqa: BLE001
            record.update({"status": "error", "error": str(exc)})
        records.append(record)

    (output_dir / "summary.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run P6 Vision-LLM grounding on dev sketches and draw IR bounding-box overlays."
    )
    parser.add_argument(
        "--sketches",
        nargs="+",
        default=None,
        help="Dev sketch IDs from data/split.json (default: first 4 dev sketches).",
    )
    parser.add_argument("--split", type=Path, default=Path("data/split.json"))
    parser.add_argument("--sketches-dir", type=Path, default=Path("data/sketches"))
    parser.add_argument("--out", type=Path, default=Path("src/reviews/p6_preview"))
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
                f"{rec['sketch_id']}: {rec['element_count']} elements "
                f"(model={rec['model_id']}) -> {rec['overlay_path']}"
            )
        else:
            print(f"{rec['sketch_id']}: ERROR -> {rec['error']}")
    print(f"Summary written to {args.out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
