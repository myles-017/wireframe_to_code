"""OCR-LLM fusion, IR post-processing, and parallel perception builder (P7)."""

from wireframe_to_code.fusion.fuse import (
    FusionDetail,
    FusionOutput,
    assign_ocr_to_elements,
    extract_uncertain_labels,
    fuse_ocr_and_draft,
    intersection_over_area,
    resolve_label,
)
from wireframe_to_code.fusion.postprocess import (
    apply_classwise_nms,
    apply_spatial_fallback,
    bbox_iou,
    postprocess_elements,
    prune_ir_elements,
)
from wireframe_to_code.fusion.stage import (
    BuildIRResult,
    FusionIRBuilderStage,
    build_candidate_ir,
    build_ir,
)

__all__ = [
    "BuildIRResult",
    "FusionDetail",
    "FusionIRBuilderStage",
    "FusionOutput",
    "apply_classwise_nms",
    "apply_spatial_fallback",
    "assign_ocr_to_elements",
    "bbox_iou",
    "build_candidate_ir",
    "build_ir",
    "extract_uncertain_labels",
    "fuse_ocr_and_draft",
    "intersection_over_area",
    "postprocess_elements",
    "prune_ir_elements",
    "resolve_label",
]
