"""Image pre-processing package (P5, F-010–F-014)."""

from wireframe_to_code.preprocess.pipeline import (
    ImagePreprocessorStage,
    preprocess,
    preprocess_file,
)

__all__ = [
    "ImagePreprocessorStage",
    "preprocess",
    "preprocess_file",
]
