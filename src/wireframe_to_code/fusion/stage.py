"""Parallel perception entry point (build_ir) and IRBuilderStage adapter (F-034, P7)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from wireframe_to_code.config import AppConfig
from wireframe_to_code.fusion.fuse import FusionDetail, fuse_ocr_and_draft
from wireframe_to_code.fusion.postprocess import postprocess_elements
from wireframe_to_code.grounding.stage import VisionGroundingStage
from wireframe_to_code.ocr.engines import OCRChannelStage
from wireframe_to_code.pipeline.contracts import (
    CandidateIR,
    DraftElements,
    GrounderStage,
    OCRResult,
    OCRStage,
    PreprocessedImage,
)
from wireframe_to_code.providers.chain import CallBudgetTracker


@dataclass
class BuildIRResult:
    """Full output of ``build_ir`` including candidate IR and perception artifacts."""

    candidate_ir: CandidateIR
    draft: DraftElements
    ocr: OCRResult
    fusion_details: list[FusionDetail] = field(default_factory=list)


def build_candidate_ir(
    draft: DraftElements,
    ocr: OCRResult,
    config: AppConfig | None = None,
    *,
    aspect_ratio: float = 1.0,
) -> tuple[CandidateIR, list[FusionDetail]]:
    """Fuse draft elements + OCR items and run NMS, spatial fallback, and pruning."""
    cfg = config or AppConfig()
    fusion_out = fuse_ocr_and_draft(draft.elements, ocr.items, config=cfg)
    processed = postprocess_elements(
        fusion_out.elements,
        unassigned_ocr=fusion_out.unassigned_ocr,
        config=cfg,
    )
    candidate = CandidateIR(
        data={
            "aspect_ratio": aspect_ratio,
            "elements": processed,
        }
    )
    return candidate, fusion_out.details


def build_ir(
    image: PreprocessedImage,
    config: AppConfig | None = None,
    *,
    grounder: GrounderStage | None = None,
    ocr: OCRStage | None = None,
    error_report: dict[str, Any] | None = None,
    call_budget: CallBudgetTracker | None = None,
) -> BuildIRResult:
    """Run Vision-LLM grounding and OCR in parallel, then fuse and post-process (F-034, P7)."""
    cfg = config or AppConfig()
    ground_stage: GrounderStage = grounder or VisionGroundingStage()
    ocr_stage: OCRStage = ocr or OCRChannelStage()

    with ThreadPoolExecutor(max_workers=2) as pool:
        ground_future = pool.submit(
            ground_stage.run,
            image,
            cfg,
            error_report=error_report,
            call_budget=call_budget,
        )
        ocr_future = pool.submit(ocr_stage.run, image, cfg)
        draft = ground_future.result()
        ocr_result = ocr_future.result()

    candidate, details = build_candidate_ir(
        draft,
        ocr_result,
        config=cfg,
        aspect_ratio=image.original_aspect_ratio,
    )
    return BuildIRResult(
        candidate_ir=candidate,
        draft=draft,
        ocr=ocr_result,
        fusion_details=details,
    )


class FusionIRBuilderStage:
    """IRBuilderStage adapter performing OCR fusion + NMS + spatial fallback + pruning (P7)."""

    def __init__(self, *, aspect_ratio: float = 1.0) -> None:
        self.aspect_ratio = aspect_ratio

    def run(
        self,
        draft: DraftElements,
        ocr: OCRResult,
        config: AppConfig,
    ) -> CandidateIR:
        aspect = draft.aspect_ratio if draft.aspect_ratio is not None else self.aspect_ratio
        candidate, _ = build_candidate_ir(
            draft,
            ocr,
            config=config,
            aspect_ratio=aspect,
        )
        return candidate
