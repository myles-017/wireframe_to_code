"""CLI helper for P5 human visual review checkpoint (before/after inspection).

Usage:
    python -m wireframe_to_code.preprocess.preview path/to/photo1.jpg path/to/photo2.jpg
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from wireframe_to_code.config import AppConfig
from wireframe_to_code.preprocess.pipeline import preprocess


def _make_side_by_side(before_bytes: bytes, after_bytes: bytes, gap_px: int = 16) -> Image.Image:
    """Create a side-by-side RGB comparison image scaled to matching height."""
    with Image.open(io.BytesIO(before_bytes)) as b_raw:
        before = ImageOps.exif_transpose(b_raw).convert("RGB")
    with Image.open(io.BytesIO(after_bytes)) as a_raw:
        after = a_raw.convert("RGB")

    target_h = after.height
    before_w = max(1, int(round(before.width * (target_h / float(max(before.height, 1))))))
    before_resized = before.resize((before_w, target_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (before_resized.width + gap_px + after.width, target_h), (235, 235, 235))
    canvas.paste(before_resized, (0, 0))
    canvas.paste(after, (before_resized.width + gap_px, 0))
    return canvas


def run_preview(
    image_paths: list[Path],
    output_dir: Path,
    config: AppConfig | None = None,
) -> list[dict[str, Any]]:
    """Preprocess each image and write preprocessed JPEG + side-by-side comparison PNG."""
    cfg = config or AppConfig()
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    for idx, src_path in enumerate(image_paths, start=1):
        raw = src_path.read_bytes()
        result = preprocess(raw, config=cfg)

        stem = f"{idx:02d}_{src_path.stem}"
        out_jpg = output_dir / f"{stem}_preprocessed.jpg"
        out_cmp = output_dir / f"{stem}_compare.png"

        out_jpg.write_bytes(result.image_bytes)
        comparison = _make_side_by_side(raw, result.image_bytes)
        comparison.save(out_cmp, format="PNG")

        reduction_pct = (
            100.0 * (1.0 - (len(result.image_bytes) / float(len(raw))))
            if len(raw) > 0
            else 0.0
        )
        record = {
            "source": str(src_path),
            "preprocessed_path": str(out_jpg),
            "compare_path": str(out_cmp),
            "raw_bytes": len(raw),
            "payload_bytes": len(result.image_bytes),
            "reduction_pct": round(reduction_pct, 1),
            "original_size": result.metadata["original_size"],
            "output_size": [result.width, result.height],
            "original_aspect_ratio": round(result.original_aspect_ratio, 4),
            "crop_box": result.metadata["crop_box"],
            "jpeg_quality_used": result.metadata["jpeg_quality_used"],
            "within_target_bytes": result.metadata["within_target_bytes"],
        }
        records.append(record)

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run P5 image preprocessing on sample photos and generate before/after previews."
    )
    parser.add_argument("images", nargs="+", type=Path, help="Input photo paths (3-5 recommended).")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("src/reviews/p5_preview"),
        help="Output directory for preprocessed JPEGs and side-by-side PNGs.",
    )
    parser.add_argument("--max-side", type=int, default=None, help="Override max_longest_side_px.")
    parser.add_argument("--quality", type=int, default=None, help="Override jpeg_quality.")
    parser.add_argument(
        "--mode",
        choices=["soft", "binary"],
        default=None,
        help="Override threshold_mode.",
    )
    args = parser.parse_args(argv)

    overrides: dict[str, Any] = {}
    if args.max_side is not None:
        overrides["max_longest_side_px"] = args.max_side
    if args.quality is not None:
        overrides["jpeg_quality"] = args.quality
    if args.mode is not None:
        overrides["threshold_mode"] = args.mode

    cfg = AppConfig().with_overrides({"preprocess": overrides}) if overrides else AppConfig()
    records = run_preview(args.images, args.out, config=cfg)

    for rec in records:
        status = "OK" if rec["within_target_bytes"] else "OVER-TARGET"
        print(
            f"{rec['source']} -> {rec['output_size'][0]}x{rec['output_size'][1]} "
            f"({rec['payload_bytes']:,} B, q={rec['jpeg_quality_used']}, "
            f"-{rec['reduction_pct']}%, {status}) | compare: {rec['compare_path']}"
        )
    print(f"Summary written to {args.out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
