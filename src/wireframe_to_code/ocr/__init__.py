"""OCR channel package: EasyOCR primary with pytesseract fallback (P7, F-030)."""

from wireframe_to_code.ocr.engines import (
    EasyOCREngine,
    OCRChannelStage,
    OCREngine,
    OCRUnavailableError,
    PytesseractEngine,
    run_ocr,
)
from wireframe_to_code.ocr.models import OCRBox

__all__ = [
    "EasyOCREngine",
    "OCRBox",
    "OCRChannelStage",
    "OCREngine",
    "OCRUnavailableError",
    "PytesseractEngine",
    "run_ocr",
]
