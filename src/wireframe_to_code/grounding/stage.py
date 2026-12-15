"""Vision-LLM grounding entry point and GrounderStage adapter (F-020–F-024)."""

from __future__ import annotations

from typing import Any

from wireframe_to_code.config import AppConfig
from wireframe_to_code.grounding.parser import GroundingParseError, parse_draft_elements
from wireframe_to_code.grounding.prompt import GROUNDING_SYSTEM_PROMPT, build_grounding_prompt
from wireframe_to_code.grounding.schema import grounding_response_schema
from wireframe_to_code.pipeline.contracts import DraftElements, PreprocessedImage
from wireframe_to_code.providers.base import VisionRequest
from wireframe_to_code.providers.chain import CallBudgetTracker, CallPurpose, ModelChainClient


def ground(
    image: PreprocessedImage,
    client: ModelChainClient,
    config: AppConfig | None = None,
    *,
    error_report: dict[str, Any] | None = None,
    call_budget: CallBudgetTracker | None = None,
) -> DraftElements:
    """Ground a preprocessed wireframe image into a validated DraftElements list (P6)."""
    cfg = config or AppConfig()
    g_cfg = cfg.grounding

    prompt = build_grounding_prompt(
        aspect_ratio=image.original_aspect_ratio,
        include_few_shot=g_cfg.include_few_shot,
        error_report=error_report,
    )

    request = VisionRequest(
        prompt=prompt,
        system_prompt=GROUNDING_SYSTEM_PROMPT,
        image_bytes=image.image_bytes,
        image_mime_type=image.mime_type,
        json_mode=True,
        response_schema=grounding_response_schema() if g_cfg.strict_schema else None,
        temperature=g_cfg.temperature,
    )

    purpose: CallPurpose = "schema_reprompt" if error_report is not None else "initial"
    call_result = client.call(request, purpose=purpose, budget=call_budget)
    try:
        parsed = parse_draft_elements(call_result.response.text)
    except GroundingParseError as exc:
        exc.call_result = call_result
        raise

    return DraftElements(
        elements=[el.model_dump(mode="python") for el in parsed.elements],
        raw_text=call_result.response.text,
        aspect_ratio=image.original_aspect_ratio,
        model_id=call_result.serving_model_id,
        provider=call_result.serving_provider,
        call_result=call_result,
    )


class VisionGroundingStage:
    """GrounderStage adapter backed by ModelChainClient (wired into orchestrator in P8)."""

    def __init__(self, client: ModelChainClient | None = None) -> None:
        self._client = client

    def run(
        self,
        image: PreprocessedImage,
        config: AppConfig,
        *,
        error_report: dict[str, Any] | None = None,
        call_budget: CallBudgetTracker | None = None,
    ) -> DraftElements:
        client = self._client or ModelChainClient(config.provider_chain)
        return ground(
            image,
            client,
            config,
            error_report=error_report,
            call_budget=call_budget,
        )
