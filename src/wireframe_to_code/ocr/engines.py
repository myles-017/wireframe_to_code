"""OCR engines (EasyOCR primary, pytesseract fallback) and OCRStage adapter (F-030)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
from PIL import Image

from wireframe_to_code.config import AppConfig
from wireframe_to_code.ir.models import BBox
from wireframe_to_code.ocr.models import OCRBox
from wireframe_to_code.pipeline.contracts import OCRResult, PreprocessedImage

_MIN_BOX_EPS = 1e-6


class OCRUnavailableError(RuntimeError):
    """Raised when both primary and fallback OCR engines fail or are unavailable."""


@runtime_checkable
class OCREngine(Protocol):
    """Protocol implemented by pluggable OCR backends."""

    name: str

    def recognize(self, image: PreprocessedImage, config: AppConfig) -> list[OCRBox]: ...


def _normalize_bbox(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    img_w: int,
    img_h: int,
) -> BBox | None:
    """Convert pixel coordinates into a clamped normalized BBox, or None if degenerate."""
    if img_w <= 0 or img_h <= 0:
        return None
    nx1 = max(0.0, min(1.0, x1 / img_w))
    ny1 = max(0.0, min(1.0, y1 / img_h))
    nx2 = max(0.0, min(1.0, x2 / img_w))
    ny2 = max(0.0, min(1.0, y2 / img_h))
    nw = nx2 - nx1
    nh = ny2 - ny1
    if nw <= _MIN_BOX_EPS or nh <= _MIN_BOX_EPS:
        return None
    # Guard against floating-point overshoot past 1.0
    nw = min(nw, 1.0 - nx1)
    nh = min(nh, 1.0 - ny1)
    if nw <= _MIN_BOX_EPS or nh <= _MIN_BOX_EPS:
        return None
    return BBox(x=nx1, y=ny1, w=nw, h=nh)


def _clamp_confidence(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


class EasyOCREngine:
    """Primary OCR engine backed by EasyOCR with model cache under src/.cache/easyocr."""

    name = "easyocr"

    def __init__(self) -> None:
        self._readers: dict[tuple[tuple[str, ...], bool, str], Any] = {}

    def _get_reader(self, config: AppConfig) -> Any:
        import easyocr  # Lazy import so tests and fallback paths never require torch/easyocr load

        ocr_cfg = config.ocr_fusion
        cache_dir = Path(ocr_cfg.easyocr_cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_key = (tuple(ocr_cfg.easyocr_languages), ocr_cfg.easyocr_gpu, str(cache_dir))
        reader = self._readers.get(cache_key)
        if reader is None:
            reader = easyocr.Reader(
                list(ocr_cfg.easyocr_languages),
                gpu=ocr_cfg.easyocr_gpu,
                model_storage_directory=str(cache_dir),
                user_network_directory=str(cache_dir),
                verbose=False,
            )
            self._readers[cache_key] = reader
        return reader

    def recognize(self, image: PreprocessedImage, config: AppConfig) -> list[OCRBox]:
        reader = self._get_reader(config)
        with Image.open(io.BytesIO(image.image_bytes)) as pil_img:
            rgb = pil_img.convert("RGB")
            img_w, img_h = rgb.size
            arr = np.asarray(rgb)

        raw_detections = reader.readtext(arr)
        boxes: list[OCRBox] = []
        for entry in raw_detections:
            if len(entry) < 3:
                continue
            polygon, text, conf = entry[0], entry[1], entry[2]
            cleaned = str(text).strip()
            if not cleaned or not polygon:
                continue
            xs = [float(pt[0]) for pt in polygon]
            ys = [float(pt[1]) for pt in polygon]
            bbox = _normalize_bbox(min(xs), min(ys), max(xs), max(ys), img_w, img_h)
            if bbox is None:
                continue
            boxes.append(OCRBox(text=cleaned, bbox=bbox, confidence=_clamp_confidence(conf)))
        return boxes


class PytesseractEngine:
    """Fallback OCR engine backed by pytesseract."""

    name = "pytesseract"

    def recognize(self, image: PreprocessedImage, config: AppConfig) -> list[OCRBox]:
        import pytesseract
        from pytesseract import Output

        with Image.open(io.BytesIO(image.image_bytes)) as pil_img:
            rgb = pil_img.convert("RGB")
            img_w, img_h = rgb.size
            data = pytesseract.image_to_data(rgb, output_type=Output.DICT)

        texts = data.get("text", [])
        confs = data.get("conf", [])
        lefts = data.get("left", [])
        tops = data.get("top", [])
        widths = data.get("width", [])
        heights = data.get("height", [])

        boxes: list[OCRBox] = []
        for idx, raw_text in enumerate(texts):
            cleaned = str(raw_text).strip()
            if not cleaned:
                continue
            try:
                raw_conf = float(confs[idx])
            except (IndexError, TypeError, ValueError):
                continue
            if raw_conf < 0.0:
                continue
            left = float(lefts[idx])
            top = float(tops[idx])
            width = float(widths[idx])
            height = float(heights[idx])
            bbox = _normalize_bbox(left, top, left + width, top + height, img_w, img_h)
            if bbox is None:
                continue
            boxes.append(
                OCRBox(
                    text=cleaned,
                    bbox=bbox,
                    confidence=_clamp_confidence(raw_conf / 100.0),
                )
            )
        return boxes


def run_ocr(
    image: PreprocessedImage,
    config: AppConfig | None = None,
    *,
    primary: OCREngine | None = None,
    fallback: OCREngine | None = None,
) -> OCRResult:
    """Run primary OCR (EasyOCR) with automatic fallback to pytesseract (F-030)."""
    cfg = config or AppConfig()
    primary_engine = primary or EasyOCREngine()
    fallback_engine = fallback or PytesseractEngine()

    primary_error: Exception | None = None
    try:
        boxes = primary_engine.recognize(image, cfg)
        return OCRResult(
            items=[box.model_dump(mode="python") for box in boxes],
            engine=primary_engine.name,
        )
    except Exception as exc:  # noqa: BLE001
        primary_error = exc

    try:
        boxes = fallback_engine.recognize(image, cfg)
        return OCRResult(
            items=[box.model_dump(mode="python") for box in boxes],
            engine=fallback_engine.name,
        )
    except Exception as fallback_error:  # noqa: BLE001
        raise OCRUnavailableError(
            f"Primary OCR ({primary_engine.name}) failed: {primary_error}; "
            f"fallback OCR ({fallback_engine.name}) failed: {fallback_error}"
        ) from fallback_error


class OCRChannelStage:
    """OCRStage adapter backed by EasyOCR primary + pytesseract fallback (wired in P8)."""

    def __init__(
        self,
        *,
        primary: OCREngine | None = None,
        fallback: OCREngine | None = None,
    ) -> None:
        self.primary = primary or EasyOCREngine()
        self.fallback = fallback or PytesseractEngine()

    def run(self, image: PreprocessedImage, config: AppConfig) -> OCRResult:
        return run_ocr(image, config, primary=self.primary, fallback=self.fallback)
