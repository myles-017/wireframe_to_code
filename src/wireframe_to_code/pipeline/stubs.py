"""Default deterministic stub implementations for every pipeline stage (F-001)."""

from __future__ import annotations

import io
import json
from typing import Any

from PIL import Image

from wireframe_to_code.config import AppConfig
from wireframe_to_code.pipeline.contracts import (
    AccessibleDOM,
    CandidateIR,
    DraftElements,
    EmittedComponent,
    IRValidationResult,
    LayoutDOM,
    OCRResult,
    PreprocessedImage,
    RepairOutcome,
    ValidationReport,
    build_wcag_coverage,
)
from wireframe_to_code.providers.base import VisionRequest
from wireframe_to_code.providers.chain import CallBudgetTracker, ModelChainClient


class StubPreprocessorStage:
    """Stub preprocessor inspecting image dimensions and storing original aspect ratio."""

    def run(self, image_bytes: bytes, config: AppConfig) -> PreprocessedImage:
        with Image.open(io.BytesIO(image_bytes)) as img:
            width, height = img.size
            mime = Image.MIME.get(img.format or "PNG", "image/png")
        aspect = width / max(height, 1)
        return PreprocessedImage(
            image_bytes=image_bytes,
            mime_type=mime,
            width=width,
            height=height,
            original_aspect_ratio=aspect,
            metadata={
                "stub": True,
                "max_longest_side_px": config.preprocess.max_longest_side_px,
            },
        )


class StubGrounderStage:
    """Stub Vision-LLM grounder that optionally invokes the configured ModelChainClient."""

    def __init__(
        self,
        model_client: ModelChainClient | None = None,
        *,
        use_model_client: bool = False,
    ) -> None:
        self.model_client = model_client
        self.use_model_client = use_model_client

    def run(
        self,
        image: PreprocessedImage,
        config: AppConfig,
        *,
        error_report: dict[str, Any] | None = None,
        call_budget: CallBudgetTracker | None = None,
    ) -> DraftElements:
        if self.use_model_client and self.model_client is not None:
            purpose = "schema_reprompt" if error_report is not None else "initial"
            prompt = "Stub wireframe grounding request."
            if error_report is not None:
                prompt += f" Previous validation errors: {json.dumps(error_report)}"
            call_result = self.model_client.call(
                VisionRequest(
                    prompt=prompt,
                    image_bytes=image.image_bytes,
                    image_mime_type=image.mime_type,
                    json_mode=True,
                ),
                purpose=purpose,
                budget=call_budget,
            )
            elements = [
                {
                    "id": "root",
                    "type": "page",
                    "bbox": [0.0, 0.0, 1.0, 1.0],
                    "text": call_result.response.text,
                    "children": [],
                }
            ]
            return DraftElements(
                elements=elements,
                raw_text=call_result.response.text,
                model_id=call_result.serving_model_id,
                provider=call_result.serving_provider,
                call_result=call_result,
            )

        elements = [
            {
                "id": "root",
                "type": "page",
                "bbox": [0.0, 0.0, 1.0, 1.0],
                "children": [
                    {
                        "id": "heading_1",
                        "type": "heading",
                        "bbox": [0.05, 0.05, 0.9, 0.1],
                        "text": "Stub Wireframe",
                    }
                ],
            }
        ]
        return DraftElements(
            elements=elements,
            raw_text=json.dumps({"elements": elements}),
            model_id="stub",
            provider="stub",
        )


class StubOCRStage:
    """Stub OCR stage returning no recognized text boxes."""

    def run(self, image: PreprocessedImage, config: AppConfig) -> OCRResult:
        return OCRResult(items=[], engine="stub")


class StubIRBuilderStage:
    """Stub IR builder promoting the first draft root element."""

    def run(
        self,
        draft: DraftElements,
        ocr: OCRResult,
        config: AppConfig,
    ) -> CandidateIR:
        if draft.elements:
            root = dict(draft.elements[0])
        else:
            root = {
                "id": "root",
                "type": "page",
                "bbox": [0.0, 0.0, 1.0, 1.0],
                "children": [],
            }
        return CandidateIR(
            data={
                "root": root,
                "ocr_item_count": len(ocr.items),
                "min_box_area_ratio": config.ir_validation.min_box_area_ratio,
            }
        )


class StubIRValidatorStage:
    """Stub IR validator accepting any dict candidate."""

    def run(self, candidate: CandidateIR, config: AppConfig) -> IRValidationResult:
        return IRValidationResult(valid=True, ir=candidate.data, error_report=None)


class StubLayoutPlannerStage:
    """Stub layout planner emitting a minimal XML DOM string."""

    def run(self, ir: dict[str, Any], config: AppConfig) -> LayoutDOM:
        return LayoutDOM(
            xml_tree='<div class="flex flex-col gap-4"><div class="w-full" /></div>',
            metadata={"grid_columns": config.layout.grid_columns},
        )


class StubA11yStage:
    """Stub accessibility stage adding a semantic main landmark wrapper."""

    def run(self, dom: LayoutDOM, config: AppConfig) -> AccessibleDOM:
        return AccessibleDOM(
            xml_tree='<main class="flex flex-col gap-4"><h1>Stub Wireframe</h1></main>',
            metadata=dom.metadata,
        )


class StubEmitterStage:
    """Stub React/TypeScript/Tailwind emitter producing a typed component."""

    def run(
        self,
        dom: AccessibleDOM,
        ir: dict[str, Any],
        config: AppConfig,
    ) -> EmittedComponent:
        heading = "Stub Wireframe"
        root = ir.get("root") or {}
        if isinstance(root.get("text"), str) and root["text"]:
            heading = root["text"]
        elif isinstance(root.get("children"), list) and root["children"]:
            child_text = root["children"][0].get("text")
            if isinstance(child_text, str) and child_text:
                heading = child_text

        safe_heading = json.dumps(heading)
        tsx_code = (
            "import React from 'react';\n\n"
            "export interface GeneratedWireframeProps {\n"
            "  title?: string;\n"
            "}\n\n"
            "const DEFAULT_PROPS: Required<GeneratedWireframeProps> = {\n"
            f"  title: {safe_heading},\n"
            "};\n\n"
            "export function GeneratedWireframe(\n"
            "  props: GeneratedWireframeProps = {}\n"
            "): React.ReactElement {\n"
            "  const { title } = { ...DEFAULT_PROPS, ...props };\n"
            "  return (\n"
            '    <main className="flex flex-col gap-4">\n'
            '      <h1 className="text-2xl font-bold">{title}</h1>\n'
            "    </main>\n"
            "  );\n"
            "}\n"
        )
        return EmittedComponent(tsx_code=tsx_code, component_name="GeneratedWireframe")


class StubValidatorStage:
    """Stub validation stage returning a clean passing report."""

    def run(
        self,
        component: EmittedComponent,
        ir: dict[str, Any],
        image: PreprocessedImage,
        config: AppConfig,
    ) -> ValidationReport:
        uncertain_labels: list[str] = []
        elements = ir.get("elements")
        if isinstance(elements, list):
            for el in elements:
                if isinstance(el, dict) and el.get("uncertain"):
                    el_id = str(el.get("id", "?"))
                    label = el.get("label") or ""
                    uncertain_labels.append(f"{el_id}: {label}" if label else el_id)

        return ValidationReport(
            passed=True,
            compile_diagnostics=[],
            axe_violations=[],
            iou_table={},
            clip_score=1.0,
            ssim_score=1.0,
            residual_issues=[],
            uncertain_labels=uncertain_labels,
            wcag_coverage=build_wcag_coverage(config.validation.axe_tags),
        )


class StubRepairStage:
    """Stub repair stage performing a no-op."""

    def run(
        self,
        ir: dict[str, Any],
        report: ValidationReport,
        image: PreprocessedImage,
        config: AppConfig,
        *,
        call_budget: CallBudgetTracker | None = None,
    ) -> RepairOutcome:
        return RepairOutcome(repaired=False, ir=ir, notes=["stub repair: no-op"])
