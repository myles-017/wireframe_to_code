"""Single-prompt direct baseline (F-129) and component-removal ablations (F-130)."""

from __future__ import annotations

import re
import time
from typing import Any, Literal

from lxml import etree

from wireframe_to_code.config import AppConfig
from wireframe_to_code.pipeline.contracts import (
    AccessibleDOM,
    EmittedComponent,
    LayoutDOM,
    OCRResult,
    OCRStage,
    PipelineResult,
    PreprocessedImage,
    StageTrace,
    TokenUsage,
    ValidatorStage,
    build_wcag_coverage,
)
from wireframe_to_code.pipeline.orchestrator import (
    Pipeline,
    _build_model_attribution,
    _call_token_counts,
)
from wireframe_to_code.pipeline.stubs import StubRepairStage
from wireframe_to_code.preprocess.pipeline import ImagePreprocessorStage
from wireframe_to_code.providers.base import VisionRequest
from wireframe_to_code.providers.chain import CallBudgetTracker, ModelChainClient
from wireframe_to_code.providers.registry import ProviderRegistry
from wireframe_to_code.validation.stage import ValidationStage

VariantName = Literal[
    "proposed",
    "baseline",
    "ablation_no_ocr",
    "ablation_no_a11y",
    "ablation_no_repair",
]

ALL_VARIANTS: tuple[VariantName, ...] = (
    "proposed",
    "baseline",
    "ablation_no_ocr",
    "ablation_no_a11y",
    "ablation_no_repair",
)

BASELINE_SYSTEM_PROMPT = (
    "You are a frontend engineer converting a hand-drawn website wireframe image directly into "
    "a standalone React TypeScript functional component styled with Tailwind CSS utility classes. "
    "Return ONLY valid TSX source code exporting `export default function GeneratedWireframe()`."
)

_CODE_FENCE_RE = re.compile(
    r"```(?:tsx|ts|jsx|javascript|typescript|react)?\s*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)


def build_baseline_prompt(aspect_ratio: float | None = None) -> str:
    """Build the direct single-prompt TSX baseline request using the same sketch input (F-129)."""
    ratio_line = (
        f"Image aspect ratio (width/height): {aspect_ratio:.4f}.\n"
        if aspect_ratio is not None
        else ""
    )
    return (
        "Convert the attached hand-drawn website wireframe directly into a single-file React "
        "TypeScript component (`GeneratedWireframe`) styled with Tailwind CSS.\n"
        f"{ratio_line}"
        "Requirements:\n"
        "- Export `export default function GeneratedWireframe()` (strict TypeScript, no `any`).\n"
        "- Reproduce the visual layout, sections, headings, text, buttons, inputs, images, cards, "
        "lists, and footer shown in the sketch.\n"
        "- Output TSX code only (no prose explanation)."
    )


def extract_tsx_from_response(raw_text: str) -> str:
    """Extract raw TSX component code from fenced or unfenced Vision-LLM output."""
    text = raw_text.strip()
    match = _CODE_FENCE_RE.search(text)
    if match:
        return match.group(1).strip() + "\n"
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            return "\n".join(lines[1:-1]).strip() + "\n"
    return text + "\n"


class _NoOCRStage:
    """Ablation stub disabling the OCR channel (F-130)."""

    def run(self, image: PreprocessedImage, config: AppConfig) -> OCRResult:
        del image, config
        return OCRResult(items=[], engine="disabled_ablation")


class _NoA11yRulesStage:
    """Ablation stub replacing P3 semantic/a11y rules with plain un-semantic layout tags (F-130)."""

    def run(self, dom: LayoutDOM, config: AppConfig) -> AccessibleDOM:
        del config
        root = etree.fromstring(dom.xml_tree.encode("utf-8"))
        for node in root.iter():
            ir_type = node.get("data-ir-type") or ""
            existing_cls = (node.get("class") or "").strip()
            if ir_type in {"heading", "text", "label"}:
                node.tag = "p"
                node.set("class", f"{existing_cls} text-slate-400".strip())
            elif ir_type == "button":
                node.tag = "div"
                node.set(
                    "class",
                    f"{existing_cls} bg-slate-200 text-slate-400 px-3 py-1.5 rounded cursor-pointer".strip(),
                )
            elif ir_type == "input":
                node.tag = "input"
                node.set("class", f"{existing_cls} border border-slate-300 px-2 py-1".strip())
            elif ir_type == "image":
                node.tag = "img"
                node.set("class", f"{existing_cls} bg-slate-100".strip())
            else:
                node.tag = "div"
        return AccessibleDOM(
            xml_tree=etree.tostring(root, encoding="unicode"),
            metadata={**dom.metadata, "a11y_ablation": True},
        )


def run_baseline(
    image_bytes: bytes,
    config: AppConfig,
    *,
    registry: ProviderRegistry | None = None,
    model_client: ModelChainClient | None = None,
    validator: ValidatorStage | None = None,
) -> PipelineResult:
    """Run the direct single-prompt React baseline (1 Vision-LLM call + validation, F-129)."""
    run_t0 = time.perf_counter()
    reg = registry or ProviderRegistry.default()
    client = model_client or ModelChainClient(config.provider_chain, registry=reg)
    val = validator or ValidationStage()
    budget = CallBudgetTracker(config.budgets)
    traces: list[StageTrace] = []

    t0 = time.perf_counter()
    preprocessed = ImagePreprocessorStage().run(image_bytes, config)
    traces.append(
        StageTrace(
            stage="preprocess",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            details={"width": preprocessed.width, "height": preprocessed.height},
        )
    )

    t0 = time.perf_counter()
    req = VisionRequest(
        prompt=build_baseline_prompt(preprocessed.original_aspect_ratio),
        system_prompt=BASELINE_SYSTEM_PROMPT,
        image_bytes=preprocessed.image_bytes,
        image_mime_type=preprocessed.mime_type,
        json_mode=False,
        temperature=config.grounding.temperature,
    )
    call_result = client.call(req, purpose="initial", budget=budget)
    in_tok, out_tok, tot_tok = _call_token_counts(call_result)
    traces.append(
        StageTrace(
            stage="baseline_llm",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=tot_tok,
            details={
                "model_id": call_result.serving_model_id,
                "provider": call_result.serving_provider,
            },
        )
    )

    tsx_code = extract_tsx_from_response(call_result.response.text)
    component = EmittedComponent(
        tsx_code=tsx_code,
        component_name="GeneratedWireframe",
        accessible_dom_xml=None,
    )

    t0 = time.perf_counter()
    report = val.run(component, {"elements": []}, preprocessed, config)
    traces.append(
        StageTrace(
            stage="validator",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            details={"passed": report.passed},
        )
    )

    is_pinned = config.provider_chain.pinned_model is not None
    total_duration_ms = round((time.perf_counter() - run_t0) * 1000.0, 3)
    report = report.model_copy(
        update={
            "wcag_coverage": build_wcag_coverage(config.validation.axe_tags),
            "stage_timings": list(traces),
            "total_duration_ms": total_duration_ms,
            "token_usage": TokenUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=tot_tok,
            ),
            "model_calls": [_build_model_attribution(call_result, pinned=is_pinned)],
            "pinned_model": config.provider_chain.pinned_model,
        }
    )
    if not report.passed and not report.residual_issues:
        report = report.model_copy(
            update={"residual_issues": ["Baseline component failed validation checks."]}
        )

    return PipelineResult(
        tsx_code=tsx_code,
        ir=None,
        outcome="accepted" if report.passed else "fallback",
        validation_report=report,
        stage_traces=traces,
        call_records=[call_result],
        semantic_calls_used=budget.total_used,
        config_used=config,
    )


def build_pipeline_for_variant(
    variant: VariantName,
    config: AppConfig,
    *,
    registry: ProviderRegistry | None = None,
    model_client: ModelChainClient | None = None,
    validator: ValidatorStage | None = None,
    ocr: OCRStage | None = None,
) -> Pipeline:
    """Build a configured ``Pipeline`` for ``proposed`` or any ablation variant (F-130)."""
    if variant == "baseline":
        raise ValueError("baseline uses run_baseline() rather than the IR-based Pipeline.")
    kwargs: dict[str, Any] = {
        "config": config,
        "registry": registry,
        "model_client": model_client,
        "validator": validator,
    }
    if ocr is not None and variant != "ablation_no_ocr":
        kwargs["ocr"] = ocr
    if variant == "ablation_no_ocr":
        kwargs["ocr"] = _NoOCRStage()
    elif variant == "ablation_no_a11y":
        kwargs["a11y"] = _NoA11yRulesStage()
    elif variant == "ablation_no_repair":
        kwargs["repairer"] = StubRepairStage()
    elif variant != "proposed":
        raise ValueError(f"Unknown evaluation variant: {variant!r}")
    return Pipeline(**kwargs)
