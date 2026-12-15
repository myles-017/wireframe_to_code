"""Synthetic unit tests for P5 image pre-processing (F-010–F-014)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from pydantic import ValidationError

from wireframe_to_code.config import AppConfig, PreprocessConfig
from wireframe_to_code.pipeline.contracts import PreprocessorStage
from wireframe_to_code.preprocess import ImagePreprocessorStage, preprocess, preprocess_file
from wireframe_to_code.preprocess.preview import run_preview


def _encode_png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _decode_gray(jpeg_bytes: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(jpeg_bytes)) as img:
        return np.asarray(img.convert("L"), dtype=np.uint8)


def _make_sketch_with_borders(
    width: int = 1600,
    height: int = 1200,
    margin_x: int = 350,
    margin_y: int = 250,
) -> bytes:
    """Create a large synthetic wireframe sketch with wide empty borders."""
    img = Image.new("L", (width, height), color=245)
    draw = ImageDraw.Draw(img)
    x0, y0 = margin_x, margin_y
    x1, y1 = width - margin_x, height - margin_y
    # Outer frame + header + two cards
    draw.rectangle([x0, y0, x1, y1], outline=30, width=4)
    draw.rectangle([x0 + 20, y0 + 20, x1 - 20, y0 + 110], outline=40, width=3)
    mid_x = (x0 + x1) // 2
    draw.rectangle([x0 + 20, y0 + 140, mid_x - 10, y1 - 20], outline=40, width=3)
    draw.rectangle([mid_x + 10, y0 + 140, x1 - 20, y1 - 20], outline=40, width=3)
    return _encode_png(img)


def _make_uneven_lighting_sketch(width: int = 900, height: int = 600) -> bytes:
    """Create a synthetic sketch with a strong left-to-right shadow gradient + paper noise."""
    rng = np.random.default_rng(42)
    gradient = np.linspace(110, 245, width, dtype=np.float32)
    bg = np.tile(gradient, (height, 1))
    noise = rng.normal(0.0, 3.0, size=(height, width))
    arr = np.clip(bg + noise, 0, 255).astype(np.uint8)

    img = Image.fromarray(arr, mode="L")
    draw = ImageDraw.Draw(img)
    # Draw dark wireframe boxes across both dark-shadow and bright regions
    draw.rectangle([60, 60, 840, 540], outline=25, width=4)
    draw.rectangle([100, 100, 380, 260], outline=20, width=3)
    draw.rectangle([480, 100, 800, 260], outline=20, width=3)
    draw.line([(100, 340), (800, 340)], fill=25, width=3)
    return _encode_png(img)


def _make_thin_stroke_sketch(width: int = 760, height: int = 560) -> bytes:
    """Create a sketch with thin 1px pencil-like strokes (gray intensity ~110 on 245 paper)."""
    img = Image.new("L", (width, height), color=245)
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, width - 40, height - 40], outline=110, width=1)
    # Thin horizontal and vertical lines simulating light pencil strokes
    for y in range(120, 440, 60):
        draw.line([(80, y), (width - 80, y)], fill=115, width=1)
    draw.line([(width // 2, 80), (width // 2, height - 80)], fill=110, width=1)
    return _encode_png(img)


def _make_high_frequency_noise_image(width: int = 1200, height: int = 1200) -> bytes:
    """Create a busy high-entropy synthetic pattern to stress JPEG byte-budget step-down."""
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, size=(height, width), dtype=np.uint8)
    return _encode_png(Image.fromarray(arr, mode="L"))


def test_f010_resize_longest_side_and_store_original_aspect_ratio() -> None:
    raw = _make_sketch_with_borders(width=2000, height=1000, margin_x=100, margin_y=50)
    res = preprocess(raw)

    assert res.mime_type == "image/jpeg"
    assert max(res.width, res.height) <= 800
    assert res.original_aspect_ratio == pytest.approx(2.0, rel=1e-4)
    assert res.metadata["original_size"] == [2000, 1000]
    assert res.metadata["was_resized"] is True


def test_f010_does_not_upscale_small_image() -> None:
    raw = _make_thin_stroke_sketch(width=500, height=400)
    cfg = PreprocessConfig(crop_enabled=False)
    res = preprocess(raw, config=cfg)

    assert res.width == 500
    assert res.height == 400
    assert res.metadata["was_resized"] is False


def test_f011_crops_wide_empty_borders() -> None:
    raw = _make_sketch_with_borders(width=1600, height=1200, margin_x=350, margin_y=250)
    res = preprocess(raw)

    assert res.metadata["was_cropped"] is True
    x0, y0, x1, y1 = res.metadata["crop_box"]
    # Crop box should remove most of the 350px / 250px borders while keeping padding
    assert x0 > 200
    assert y0 > 120
    assert x1 < 1400
    assert y1 < 1080
    # Original aspect ratio remains the uncropped image's ratio (1600/1200)
    assert res.original_aspect_ratio == pytest.approx(1600 / 1200, rel=1e-4)


def test_f011_ignores_dark_outer_table_strips_and_paper_edges() -> None:
    """Synthetic photo: white paper surrounded by dark textured table strips on all 4 sides."""
    w, h = 1200, 1000
    rng = np.random.default_rng(123)
    # Dark wooden-like textured table background (~130 with grain)
    table = np.clip(130 + rng.normal(0.0, 12.0, size=(h, w)), 80, 175).astype(np.uint8)
    # White paper sheet inset by 80px horizontally and 70px vertically
    table[70 : h - 70, 80 : w - 80] = 238
    img = Image.fromarray(table, mode="L")
    draw = ImageDraw.Draw(img)
    # Dark wood-grain streaks inside outer table strips
    for x in range(10, 70, 12):
        draw.line([(x, 0), (x, h - 1)], fill=95, width=2)
    for y in range(10, 60, 12):
        draw.line([(0, y), (w - 1, y)], fill=95, width=2)
    # Drawn wireframe centered on the paper sheet (inset well inside paper)
    draw.rectangle([200, 160, 1000, 840], outline=35, width=4)
    draw.rectangle([230, 190, 970, 290], outline=40, width=3)
    draw.rectangle([230, 330, 580, 800], outline=40, width=3)
    draw.rectangle([620, 330, 970, 800], outline=40, width=3)

    res = preprocess(_encode_png(img))
    assert res.metadata["was_cropped"] is True
    x0, y0, x1, y1 = res.metadata["crop_box"]
    # Outer table strips (0..80, w-80..w, 0..70, h-70..h) must be completely cropped out
    assert x0 > 120
    assert y0 > 100
    assert x1 < w - 120
    assert y1 < h - 100


def test_f011_blank_image_falls_back_without_crashing() -> None:
    blank = _encode_png(Image.new("L", (640, 480), color=250))
    res = preprocess(blank)

    assert res.metadata["was_cropped"] is False
    assert res.metadata["crop_box"] == [0, 0, 640, 480]
    assert res.width == 640
    assert res.height == 480


def test_f012_uneven_lighting_yields_uniform_background() -> None:
    raw = _make_uneven_lighting_sketch(width=900, height=600)
    res = preprocess(raw)
    out = _decode_gray(res.image_bytes)

    # Compare background regions on the left (originally shadowed ~110) and right (~245).
    # Sample interior background strips away from the drawn boxes (y in 400..470).
    h, w = out.shape
    left_bg = out[int(h * 0.72) : int(h * 0.82), int(w * 0.12) : int(w * 0.28)]
    right_bg = out[int(h * 0.72) : int(h * 0.82), int(w * 0.72) : int(w * 0.88)]

    assert float(np.median(left_bg)) >= 245.0
    assert float(np.median(right_bg)) >= 245.0
    assert abs(float(np.mean(left_bg)) - float(np.mean(right_bg))) < 5.0
    # Strokes are still present and dark
    assert int(out.min()) < 100


def test_f012_binary_threshold_mode_supported_via_config() -> None:
    raw = _make_uneven_lighting_sketch(width=900, height=600)
    cfg = PreprocessConfig(threshold_mode="binary")
    res = preprocess(raw, config=cfg)

    assert res.metadata["threshold_mode"] == "binary"
    out = _decode_gray(res.image_bytes)
    assert int(out.min()) < 80
    assert int(out.max()) >= 250


def test_f013_thin_strokes_remain_visible_after_unsharp_and_jpeg() -> None:
    raw = _make_thin_stroke_sketch(width=760, height=560)
    res = preprocess(raw, config=PreprocessConfig(crop_enabled=False))
    out = _decode_gray(res.image_bytes)

    # Verify every drawn thin horizontal line still has strong dark stroke contrast
    for y in range(120, 440, 60):
        band = out[y - 2 : y + 3, 100 : 660]
        assert int(band.min()) < 140, f"Thin stroke at y={y} lost contrast"

    # Compare with unsharp disabled: unsharp masking should sharpen (darken) stroke minima
    res_no_unsharp = preprocess(
        raw, config=PreprocessConfig(crop_enabled=False, unsharp_amount=0.0)
    )
    out_no_unsharp = _decode_gray(res_no_unsharp.image_bytes)
    assert int(out.min()) <= int(out_no_unsharp.min())


def test_f014_payload_within_target_bytes_and_quality_step_down() -> None:
    raw = _make_sketch_with_borders(width=1600, height=1200)
    res = preprocess(raw)

    assert res.metadata["payload_bytes"] == len(res.image_bytes)
    assert res.metadata["payload_bytes"] <= 200_000
    assert res.metadata["within_target_bytes"] is True
    assert res.metadata["jpeg_quality_used"] == 70

    # Force a tight byte budget on a noisy image to verify quality steps down to floor
    noisy = _make_high_frequency_noise_image(width=900, height=900)
    tight_cfg = PreprocessConfig(
        crop_enabled=False,
        jpeg_quality=85,
        min_jpeg_quality=55,
        jpeg_quality_step=10,
        target_max_bytes=5_000,
    )
    tight_res = preprocess(noisy, config=tight_cfg)
    assert tight_res.metadata["jpeg_quality_used"] == 55


def test_exif_orientation_transposed_before_aspect_ratio() -> None:
    # Create a 400x200 image with EXIF Orientation=6 (rotate 90 CW -> 200x400)
    img = Image.new("L", (400, 200), color=245)
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 30, 360, 170], outline=30, width=4)
    exif = img.getexif()
    exif[274] = 6  # Orientation tag: 90 degrees clockwise
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())

    res = preprocess(buf.getvalue(), config=PreprocessConfig(crop_enabled=False))
    assert res.metadata["original_size"] == [200, 400]
    assert res.original_aspect_ratio == pytest.approx(0.5, rel=1e-4)
    assert res.width == 200
    assert res.height == 400


def test_stage_protocol_and_preprocess_file_and_preview_cli(tmp_path: Path) -> None:
    stage = ImagePreprocessorStage()
    assert isinstance(stage, PreprocessorStage)

    raw = _make_sketch_with_borders(width=1000, height=800, margin_x=150, margin_y=100)
    sample_path = tmp_path / "synthetic.png"
    sample_path.write_bytes(raw)

    cfg = AppConfig()
    res_stage = stage.run(raw, cfg)
    res_file = preprocess_file(sample_path, config=cfg)
    assert res_stage.image_bytes == res_file.image_bytes

    out_dir = tmp_path / "preview_out"
    records = run_preview([sample_path], out_dir, config=cfg)
    assert len(records) == 1
    assert Path(records[0]["preprocessed_path"]).exists()
    assert Path(records[0]["compare_path"]).exists()
    assert (out_dir / "summary.json").exists()


def test_preprocess_config_validation_rejects_invalid_values() -> None:
    with pytest.raises(ValidationError, match="min_jpeg_quality"):
        PreprocessConfig(jpeg_quality=60, min_jpeg_quality=70)
    with pytest.raises(ValidationError, match="adaptive_block_size"):
        PreprocessConfig(adaptive_block_size=30)
    with pytest.raises(ValidationError, match="denoise_blur_kernel"):
        PreprocessConfig(denoise_blur_kernel=4)
