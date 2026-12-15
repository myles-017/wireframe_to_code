"""Google Gemini API provider adapter (F-110, F-114)."""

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

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"


class GeminiProvider:
    """Adapter for the Google Gemini `generateContent` REST endpoint."""

    provider_name = "gemini"

    def __init__(
        self,
        base_url: str = DEFAULT_GEMINI_BASE_URL,
        *,
        env_file: Path | str | None = None,
    ) -> None:
        self.default_base_url = base_url.rstrip("/")
        self.env_file = env_file

    def build_payload(self, request: VisionRequest, model: ModelConfig) -> dict[str, Any]:
        """Construct Gemini JSON request payload using model capability flags."""
        caps = model.capabilities
        parts: list[dict[str, Any]] = [{"text": request.prompt}]
        if request.image_bytes is not None and caps.supports_image:
            encoded = base64.b64encode(request.image_bytes).decode("ascii")
            parts.append(
                {
                    "inline_data": {
                        "mime_type": request.image_mime_type,
                        "data": encoded,
                    }
                }
            )

        payload: dict[str, Any] = {
            "contents": [
                {
                    "role": "user",
                    "parts": parts,
                }
            ]
        }

        if request.system_prompt:
            payload["systemInstruction"] = {
                "parts": [{"text": request.system_prompt}],
            }

        generation_config: dict[str, Any] = {}
        if request.temperature is not None:
            generation_config["temperature"] = request.temperature

        if request.response_schema is not None and caps.supports_json_schema:
            generation_config["responseMimeType"] = "application/json"
            generation_config["responseSchema"] = request.response_schema
        elif (request.json_mode or request.response_schema is not None) and caps.supports_json_mode:
            generation_config["responseMimeType"] = "application/json"

        effective_reasoning = (
            request.reasoning_level
            if request.reasoning_level is not None
            else caps.default_reasoning_level
        )
        if effective_reasoning is not None:
            if caps.reasoning_control == "gemini_thinking_level":
                level = "minimal" if effective_reasoning == "off" else effective_reasoning
                generation_config["thinkingConfig"] = {"thinkingLevel": level}
            elif caps.reasoning_control == "gemini_thinking_budget":
                if effective_reasoning == "off":
                    generation_config["thinkingConfig"] = {"thinkingBudget": 0}
                elif effective_reasoning.isdigit():
                    generation_config["thinkingConfig"] = {
                        "thinkingBudget": int(effective_reasoning)
                    }

        if generation_config:
            payload["generationConfig"] = generation_config

        return payload

    def generate(
        self,
        request: VisionRequest,
        model: ModelConfig,
        timeout_seconds: float,
    ) -> VisionResponse:
        """Send a VisionRequest to Gemini using the env var configured on the model."""
        env_var = model.api_key_env or "GEMINI_API_KEY"
        api_key = require_api_key(
            env_var,
            provider=self.provider_name,
            model_id=model.model_id,
            env_file=self.env_file,
        )
        base_url = (model.base_url or self.default_base_url).rstrip("/")
        url = f"{base_url}/v1beta/models/{model.model_id}:generateContent"
        payload = self.build_payload(request, model)
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }

        start = time.perf_counter()
        try:
            with httpx.Client(timeout=timeout_seconds) as client:
                response = client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"Gemini request timed out for model '{model.model_id}'",
                provider=self.provider_name,
                model_id=model.model_id,
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderServerError(
                f"Gemini transport error for model '{model.model_id}': {type(exc).__name__}",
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
                f"Gemini returned invalid JSON for model '{model.model_id}'",
                provider=self.provider_name,
                model_id=model.model_id,
                status_code=response.status_code,
            ) from exc

        candidates = data.get("candidates") or []
        if not candidates:
            raise ProviderServerError(
                f"Gemini returned no candidates for model '{model.model_id}'",
                provider=self.provider_name,
                model_id=model.model_id,
                status_code=response.status_code,
            )

        first = candidates[0]
        parts = first.get("content", {}).get("parts", [])
        text_chunks = [
            part["text"]
            for part in parts
            if isinstance(part, dict)
            and isinstance(part.get("text"), str)
            and not part.get("thought", False)
        ]
        if not text_chunks:
            raise ProviderServerError(
                f"Gemini candidate contained no text output for model '{model.model_id}'",
                provider=self.provider_name,
                model_id=model.model_id,
                status_code=response.status_code,
            )

        usage = data.get("usageMetadata") or {}
        return VisionResponse(
            text=normalize_text_output("".join(text_chunks)),
            model_id=model.model_id,
            provider=self.provider_name,
            input_tokens=usage.get("promptTokenCount"),
            output_tokens=usage.get("candidatesTokenCount"),
            total_tokens=usage.get("totalTokenCount"),
            latency_ms=latency_ms,
            finish_reason=first.get("finishReason"),
        )
