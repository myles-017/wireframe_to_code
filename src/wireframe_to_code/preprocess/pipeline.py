"""Sketch image pre-processing pipeline (P5, F-010–F-014)."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from wireframe_to_code.config import AppConfig, PreprocessConfig
from wireframe_to_code.pipeline.contracts import PreprocessedImage


def _load_oriented_grayscale(image_bytes: bytes) -> tuple[np.ndarray, int, int]:
    """Decode raw image bytes, apply EXIF orientation, and return (gray_u8, orig_w, orig_h)."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        oriented = ImageOps.exif_transpose(img)
        orig_w, orig_h = oriented.size
        gray = np.asarray(oriented.convert("L"), dtype=np.uint8)
    return gray, orig_w, orig_h


def _enhance_contrast(
    gray: np.ndarray,
    cfg: PreprocessConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Suppress paper texture and uneven lighting via adaptive thresholding (F-012).

    Returns ``(enhanced_u8, foreground_mask_u8)`` where ``foreground_mask_u8`` has
    255 on detected strokes and 0 on background.
    """
    h, w = gray.shape
    block_size = cfg.adaptive_block_size
    max_odd = max(3, min(h, w) | 1)
    if block_size > max_odd:
        block_size = max_odd if max_odd % 2 == 1 else max(3, max_odd - 1)

    if cfg.denoise_blur_kernel >= 3:
        work = cv2.GaussianBlur(
            gray, (cfg.denoise_blur_kernel, cfg.denoise_blur_kernel), 0
        )
    else:
        work = gray

    fg_mask = cv2.adaptiveThreshold(
        work,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        cfg.adaptive_c,
    )

    if cfg.threshold_mode == "binary":
        enhanced = cv2.bitwise_not(fg_mask)
        return enhanced, fg_mask

    # Soft contrast-normalized grayscale: flatten local illumination while preserving
    # anti-aliased stroke intensity inside the dilated foreground mask.
    bg_kernel = max(3, (block_size * 2) + 1)
    bg_estimate = cv2.GaussianBlur(gray, (bg_kernel, bg_kernel), 0)
    bg_safe = np.maximum(bg_estimate.astype(np.float32), 1.0)
    normalized = np.clip((gray.astype(np.float32) / bg_safe) * 255.0, 0.0, 255.0).astype(
        np.uint8
    )

    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    soft_fg = cv2.dilate(fg_mask, dilate_kernel, iterations=1)

    enhanced = np.full_like(normalized, 255)
    enhanced[soft_fg > 0] = normalized[soft_fg > 0]
    return enhanced, fg_mask


def _detect_outer_table_mask(
    gray: np.ndarray,
    cfg: PreprocessConfig,
) -> np.ndarray:
    """Detect border-connected dark table/background strips outside the paper sheet (F-011)."""
    h, w = gray.shape
    table_mask = np.zeros((h, w), dtype=np.uint8)
    if cfg.crop_table_dark_delta <= 0.0 or cfg.crop_table_max_area_ratio <= 0.0:
        return table_mask

    blur_k = min(15, max(3, (min(h, w) // 40) | 1))
    if blur_k % 2 == 0:
        blur_k += 1
    smooth = cv2.GaussianBlur(gray, (blur_k, blur_k), 0)
    paper_ref = float(np.percentile(smooth, 75))
    dark = (smooth < (paper_ref - cfg.crop_table_dark_delta)).astype(np.uint8) * 255

    # Restrict table-mask detection to an outer border band so interior phone shadows never bleed in.
    band_x = max(4, int(round(w * cfg.crop_table_band_ratio)))
    band_y = max(4, int(round(h * cfg.crop_table_band_ratio)))
    outer_band = np.zeros((h, w), dtype=np.uint8)
    outer_band[:band_y, :] = 255
    outer_band[h - band_y :, :] = 255
    outer_band[:, :band_x] = 255
    outer_band[:, w - band_x :] = 255

    dark = cv2.bitwise_and(dark, outer_band)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    max_table_area = int(h * w * cfg.crop_table_max_area_ratio)
    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area > max_table_area:
            continue
        x = int(stats[label_idx, cv2.CC_STAT_LEFT])
        y = int(stats[label_idx, cv2.CC_STAT_TOP])
        cw = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        ch = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        touches_edge = x == 0 or y == 0 or (x + cw) >= w or (y + ch) >= h
        if touches_edge:
            table_mask[labels == label_idx] = 255

    if np.any(table_mask):
        dilate_k = max(5, int(round(min(h, w) * cfg.crop_border_ignore_ratio)) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (dilate_k, dilate_k))
        table_mask = cv2.dilate(table_mask, kernel, iterations=1)

    return table_mask


def _crop_to_drawn_area(
    image: np.ndarray,
    fg_mask: np.ndarray,
    gray: np.ndarray,
    cfg: PreprocessConfig,
) -> tuple[np.ndarray, tuple[int, int, int, int], bool]:
    """Crop image to bounding box of foreground strokes, ignoring outer table/edges (F-011)."""
    h, w = image.shape
    full_box = (0, 0, w, h)
    if not cfg.crop_enabled:
        return image, full_box, False

    table_mask = _detect_outer_table_mask(gray, cfg)
    clean_fg = cv2.bitwise_and(fg_mask, cv2.bitwise_not(table_mask))

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(
        clean_fg, connectivity=8
    )
    if num_labels <= 1:
        return image, full_box, False

    min_area = max(
        cfg.crop_min_component_area_px,
        int(h * w * cfg.crop_min_component_area_ratio),
    )
    border_px = max(2, int(round(min(h, w) * cfg.crop_border_ignore_ratio)))

    kept_areas = 0
    x_min, y_min = w, h
    x_max, y_max = 0, 0

    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[label_idx, cv2.CC_STAT_LEFT])
        y = int(stats[label_idx, cv2.CC_STAT_TOP])
        cw = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        ch = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[label_idx][0]), float(centroids[label_idx][1])

        touches_edge = x == 0 or y == 0 or (x + cw) >= w or (y + ch) >= h
        entirely_in_border = (
            (x + cw) <= border_px
            or (y + ch) <= border_px
            or x >= (w - border_px)
            or y >= (h - border_px)
        )
        centroid_in_border = (
            cx < border_px
            or cy < border_px
            or cx > (w - border_px)
            or cy > (h - border_px)
        )
        if touches_edge or entirely_in_border or centroid_in_border:
            continue

        kept_areas += area
        x_min = min(x_min, x)
        y_min = min(y_min, y)
        x_max = max(x_max, x + cw)
        y_max = max(y_max, y + ch)

    if (
        kept_areas < int(h * w * cfg.crop_min_content_ratio)
        or x_max <= x_min
        or y_max <= y_min
    ):
        return image, full_box, False

    pad = int(round(max(h, w) * cfg.crop_padding_ratio))
    x0 = max(0, x_min - pad)
    y0 = max(0, y_min - pad)
    x1 = min(w, x_max + pad)
    y1 = min(h, y_max + pad)

    cropped = image[y0:y1, x0:x1]
    was_cropped = (x0, y0, x1, y1) != full_box
    return cropped, (x0, y0, x1, y1), was_cropped


def _resize_longest_side(
    image: np.ndarray,
    cfg: PreprocessConfig,
) -> tuple[np.ndarray, bool]:
    """Downscale image so its longest side is <= max_longest_side_px (F-010)."""
    h, w = image.shape
    longest = max(h, w)
    if longest <= cfg.max_longest_side_px:
        return image, False

    scale = cfg.max_longest_side_px / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    if max(new_w, new_h) > cfg.max_longest_side_px:
        if new_w >= new_h:
            new_w = cfg.max_longest_side_px
        else:
            new_h = cfg.max_longest_side_px

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, True


def _unsharp_mask(image: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """Restore thin strokes via unsharp masking without adding background noise (F-013)."""
    if cfg.unsharp_amount <= 0.0:
        return image

    img_f = image.astype(np.float32)
    blurred = cv2.GaussianBlur(img_f, (0, 0), sigmaX=cfg.unsharp_sigma)
    diff = img_f - blurred
    sharpened = img_f + cfg.unsharp_amount * diff

    if cfg.unsharp_threshold > 0:
        mask = np.abs(diff) >= float(cfg.unsharp_threshold)
        out = np.where(mask, sharpened, img_f)
    else:
        out = sharpened

    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _encode_jpeg_with_budget(
    image: np.ndarray,
    cfg: PreprocessConfig,
) -> tuple[bytes, int]:
    """Encode grayscale JPEG, stepping quality down to target_max_bytes above floor (F-014)."""
    pil_img = Image.fromarray(image, mode="L")
    quality = cfg.jpeg_quality

    while True:
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=quality, optimize=True)
        payload = buf.getvalue()
        if len(payload) <= cfg.target_max_bytes or quality <= cfg.min_jpeg_quality:
            return payload, quality
        quality = max(cfg.min_jpeg_quality, quality - cfg.jpeg_quality_step)


def preprocess(
    image_bytes: bytes,
    config: AppConfig | PreprocessConfig | None = None,
) -> PreprocessedImage:
    """Run full sketch pre-processing (F-010–F-014) and return normalized JPEG + metadata."""
    if isinstance(config, AppConfig):
        cfg = config.preprocess
    elif isinstance(config, PreprocessConfig):
        cfg = config
    else:
        cfg = AppConfig().preprocess

    gray, orig_w, orig_h = _load_oriented_grayscale(image_bytes)
    original_aspect_ratio = orig_w / float(max(orig_h, 1))

    enhanced, fg_mask = _enhance_contrast(gray, cfg)
    cropped, crop_box, was_cropped = _crop_to_drawn_area(enhanced, fg_mask, gray, cfg)
    crop_w = crop_box[2] - crop_box[0]
    crop_h = crop_box[3] - crop_box[1]
    cropped_aspect_ratio = crop_w / float(max(crop_h, 1))

    resized, was_resized = _resize_longest_side(cropped, cfg)
    sharpened = _unsharp_mask(resized, cfg)
    jpeg_bytes, quality_used = _encode_jpeg_with_budget(sharpened, cfg)

    out_h, out_w = sharpened.shape
    return PreprocessedImage(
        image_bytes=jpeg_bytes,
        mime_type="image/jpeg",
        width=int(out_w),
        height=int(out_h),
        original_aspect_ratio=original_aspect_ratio,
        metadata={
            "original_size": [orig_w, orig_h],
            "crop_box": list(crop_box),
            "was_cropped": was_cropped,
            "cropped_aspect_ratio": cropped_aspect_ratio,
            "was_resized": was_resized,
            "threshold_mode": cfg.threshold_mode,
            "jpeg_quality_used": quality_used,
            "payload_bytes": len(jpeg_bytes),
            "within_target_bytes": len(jpeg_bytes) <= cfg.target_max_bytes,
            "max_longest_side_px": cfg.max_longest_side_px,
            "target_max_bytes": cfg.target_max_bytes,
        },
    )


def preprocess_file(
    path: str | Path,
    config: AppConfig | PreprocessConfig | None = None,
) -> PreprocessedImage:
    """Convenience helper to preprocess an image file from disk."""
    raw = Path(path).read_bytes()
    return preprocess(raw, config=config)


class ImagePreprocessorStage:
    """Pipeline stage adapter implementing PreprocessorStage (P5)."""

    def run(self, image_bytes: bytes, config: AppConfig) -> PreprocessedImage:
        return preprocess(image_bytes, config=config)
