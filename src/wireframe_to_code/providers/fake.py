"""Fake Vision-LLM provider for deterministic offline tests and provider-swap checks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from wireframe_to_code.config import ModelConfig
from wireframe_to_code.providers.base import (
    ModelNotFoundError,
    ProviderAuthError,
    ProviderRequestError,
    ProviderServerError,
    ProviderTimeoutError,
    RateLimitError,
    VisionRequest,
    VisionResponse,
    normalize_text_output,
)

_FAILURE_FACTORIES: dict[str, Callable[[str, str], Exception]] = {
    "rate_limit": lambda p, m: RateLimitError(
        f"Simulated 429 on {m}", provider=p, model_id=m, status_code=429
    ),
    "429": lambda p, m: RateLimitError(
        f"Simulated 429 on {m}", provider=p, model_id=m, status_code=429
    ),
    "not_found": lambda p, m: ModelNotFoundError(
        f"Simulated 404 on {m}", provider=p, model_id=m, status_code=404
    ),
    "404": lambda p, m: ModelNotFoundError(
        f"Simulated 404 on {m}", provider=p, model_id=m, status_code=404
    ),
    "server_error": lambda p, m: ProviderServerError(
        f"Simulated 5xx on {m}", provider=p, model_id=m, status_code=503
    ),
    "5xx": lambda p, m: ProviderServerError(
        f"Simulated 5xx on {m}", provider=p, model_id=m, status_code=503
    ),
    "timeout": lambda p, m: ProviderTimeoutError(
        f"Simulated timeout on {m}", provider=p, model_id=m
    ),
    "auth": lambda p, m: ProviderAuthError(
        f"Simulated 401 on {m}", provider=p, model_id=m, status_code=401
    ),
    "request": lambda p, m: ProviderRequestError(
        f"Simulated 400 on {m}", provider=p, model_id=m, status_code=400
    ),
}


class FakeProvider:
    """Configurable deterministic provider implementing VisionLLMProvider."""

    def __init__(
        self,
        provider_name: str = "fake",
        *,
        default_text: str = '{"elements": []}',
        responder: Callable[[VisionRequest, ModelConfig], str | Exception] | None = None,
    ) -> None:
        self.provider_name = provider_name
        self.default_text = default_text
        self.responder = responder
        self.calls: list[tuple[VisionRequest, ModelConfig, dict[str, Any]]] = []

    def build_payload(self, request: VisionRequest, model: ModelConfig) -> dict[str, Any]:
        """Build a capability-aware inspection payload mirroring real adapters."""
        caps = model.capabilities
        effective_reasoning = (
            request.reasoning_level
            if request.reasoning_level is not None
            else caps.default_reasoning_level
        )
        return {
            "provider": self.provider_name,
            "model_id": model.model_id,
            "prompt": request.prompt,
            "has_image": bool(request.image_bytes is not None and caps.supports_image),
            "json_mode": bool(request.json_mode and caps.supports_json_mode),
            "has_schema": bool(request.response_schema is not None and caps.supports_json_schema),
            "reasoning_level": (
                effective_reasoning if caps.reasoning_control != "none" else None
            ),
        }

    def generate(
        self,
        request: VisionRequest,
        model: ModelConfig,
        timeout_seconds: float,
    ) -> VisionResponse:
        """Record the call and return scripted response or raise configured failure."""
        payload = self.build_payload(request, model)
        self.calls.append((request, model, payload))

        if self.responder is not None:
            outcome = self.responder(request, model)
            if isinstance(outcome, Exception):
                raise outcome
            return VisionResponse(
                text=normalize_text_output(outcome),
                model_id=model.model_id,
                provider=self.provider_name,
                input_tokens=10,
                output_tokens=20,
                total_tokens=30,
                latency_ms=1.0,
                finish_reason="stop",
            )

        opts = model.provider_options
        outcomes = opts.get("scripted_outcomes")
        if isinstance(outcomes, list) and outcomes:
            next_item = outcomes.pop(0)
            if isinstance(next_item, Exception):
                raise next_item
            if isinstance(next_item, str) and next_item in _FAILURE_FACTORIES:
                raise _FAILURE_FACTORIES[next_item](self.provider_name, model.model_id)
            if isinstance(next_item, str):
                return VisionResponse(
                    text=normalize_text_output(next_item),
                    model_id=model.model_id,
                    provider=self.provider_name,
                    input_tokens=10,
                    output_tokens=20,
                    total_tokens=30,
                    latency_ms=1.0,
                    finish_reason="stop",
                )

        fail_with = opts.get("fail_with")
        if isinstance(fail_with, str) and fail_with in _FAILURE_FACTORIES:
            raise _FAILURE_FACTORIES[fail_with](self.provider_name, model.model_id)

        text = str(opts.get("response_text", self.default_text))
        return VisionResponse(
            text=normalize_text_output(text),
            model_id=model.model_id,
            provider=self.provider_name,
            input_tokens=int(opts.get("input_tokens", 10)),
            output_tokens=int(opts.get("output_tokens", 20)),
            total_tokens=int(opts.get("total_tokens", 30)),
            latency_ms=float(opts.get("latency_ms", 1.0)),
            finish_reason="stop",
        )
