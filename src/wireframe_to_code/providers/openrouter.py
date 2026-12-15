"""OpenRouter API provider adapter (F-110, F-114)."""

from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Any

import httpx

from wireframe_to_code.config import ModelConfig
from wireframe_to_code.providers.base import (
    ProviderServerError,
    ProviderTimeoutError,
    VisionRequest,
    VisionResponse,
    extract_safe_error_detail,
    map_http_status_to_error,
    normalize_text_output,
    require_api_key,
)

DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai"


class OpenRouterProvider:
    """Adapter for OpenRouter's OpenAI-compatible chat completions endpoint."""

    provider_name = "openrouter"

    def __init__(
        self,
        base_url: str = DEFAULT_OPENROUTER_BASE_URL,
        *,
        env_file: Path | str | None = None,
    ) -> None:
        self.default_base_url = base_url.rstrip("/")
        self.env_file = env_file

    def build_payload(self, request: VisionRequest, model: ModelConfig) -> dict[str, Any]:
        """Construct OpenRouter JSON request payload using model capability flags."""
        caps = model.capabilities
        messages: list[dict[str, Any]] = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})

        user_content: list[dict[str, Any]] = [{"type": "text", "text": request.prompt}]
        if request.image_bytes is not None and caps.supports_image:
            encoded = base64.b64encode(request.image_bytes).decode("ascii")
            data_url = f"data:{request.image_mime_type};base64,{encoded}"
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": data_url},
                }
            )
        messages.append({"role": "user", "content": user_content})

        payload: dict[str, Any] = {
            "model": model.model_id,
            "messages": messages,
        }

        if request.temperature is not None:
            payload["temperature"] = request.temperature

        if request.response_schema is not None and caps.supports_json_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "wireframe_ir",
                    "strict": True,
                    "schema": request.response_schema,
                },
            }
        elif (request.json_mode or request.response_schema is not None) and caps.supports_json_mode:
            payload["response_format"] = {"type": "json_object"}

        effective_reasoning = (
            request.reasoning_level
            if request.reasoning_level is not None
            else caps.default_reasoning_level
        )
        if caps.reasoning_control == "openrouter_reasoning" and effective_reasoning is not None:
            if effective_reasoning == "off":
                payload["reasoning"] = {"enabled": False}
            else:
                payload["reasoning"] = {"effort": effective_reasoning}

        return payload

    def generate(
        self,
        request: VisionRequest,
        model: ModelConfig,
        timeout_seconds: float,
    ) -> VisionResponse:
        """Send a VisionRequest to OpenRouter using the env var configured on the model."""
        env_var = model.api_key_env or "OPENROUTER_API_KEY"
        api_key = require_api_key(
            env_var,
            provider=self.provider_name,
            model_id=model.model_id,
            env_file=self.env_file,
        )
        base_url = (model.base_url or self.default_base_url).rstrip("/")
        url = f"{base_url}/api/v1/chat/completions"
        payload = self.build_payload(request, model)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "X-Title": "wireframe-to-code",
        }

        start = time.perf_counter()
        try:
            with httpx.Client(timeout=timeout_seconds) as client:
                response = client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"OpenRouter request timed out for model '{model.model_id}'",
                provider=self.provider_name,
                model_id=model.model_id,
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderServerError(
                f"OpenRouter transport error for model '{model.model_id}': {type(exc).__name__}",
                provider=self.provider_name,
                model_id=model.model_id,
            ) from exc

        latency_ms = (time.perf_counter() - start) * 1000.0

        if response.status_code != 200:
            detail = extract_safe_error_detail(response.text)
            raise map_http_status_to_error(
                response.status_code,
                provider=self.provider_name,
                model_id=model.model_id,
                detail=detail,
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderServerError(
                f"OpenRouter returned invalid JSON for model '{model.model_id}'",
                provider=self.provider_name,
                model_id=model.model_id,
                status_code=response.status_code,
            ) from exc

        choices = data.get("choices") or []
        if not choices:
            raise ProviderServerError(
                f"OpenRouter returned no choices for model '{model.model_id}'",
                provider=self.provider_name,
                model_id=model.model_id,
                status_code=response.status_code,
            )

        first = choices[0]
        message = first.get("message") or {}
        content = message.get("content")
        if isinstance(content, str):
            raw_text = content
        elif isinstance(content, list):
            raw_text = "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type", "text") == "text"
            )
        else:
            raw_text = ""

        if not raw_text:
            raise ProviderServerError(
                f"OpenRouter choice contained no message content for model '{model.model_id}'",
                provider=self.provider_name,
                model_id=model.model_id,
                status_code=response.status_code,
            )

        usage = data.get("usage") or {}
        return VisionResponse(
            text=normalize_text_output(raw_text),
            model_id=data.get("model") or model.model_id,
            provider=self.provider_name,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
            latency_ms=latency_ms,
            finish_reason=first.get("finish_reason"),
        )
