"""Provider-agnostic Vision-LLM contracts, error taxonomy, and helpers (F-002, F-110, F-114)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from wireframe_to_code.config import ModelConfig
from wireframe_to_code.env import load_dotenv

FailureKind = Literal[
    "rate_limit",
    "server_error",
    "timeout",
    "not_found",
    "auth",
    "request",
]


class VisionRequest(BaseModel):
    """Provider-agnostic request for Vision-LLM inference."""

    prompt: str
    image_bytes: bytes | None = None
    image_mime_type: str = "image/png"
    system_prompt: str | None = None
    json_mode: bool = False
    response_schema: dict[str, Any] | None = None
    reasoning_level: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)


class VisionResponse(BaseModel):
    """Normalized provider-agnostic response from a Vision-LLM call."""

    text: str
    model_id: str
    provider: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    latency_ms: float = Field(ge=0.0)
    finish_reason: str | None = None


class ProviderError(Exception):
    """Base error raised by provider adapters without exposing credentials."""

    failure_kind: FailureKind = "server_error"
    triggers_failover: bool = False

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        model_id: str,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.model_id = model_id
        self.status_code = status_code


class RateLimitError(ProviderError):
    """HTTP 429 rate-limit or quota exhaustion error (triggers failover)."""

    failure_kind: FailureKind = "rate_limit"
    triggers_failover: bool = True


class ModelNotFoundError(ProviderError):
    """HTTP 404 unknown or retired model error (triggers failover)."""

    failure_kind: FailureKind = "not_found"
    triggers_failover: bool = True


class ProviderServerError(ProviderError):
    """HTTP 5xx or transport failure error (triggers failover)."""

    failure_kind: FailureKind = "server_error"
    triggers_failover: bool = True


class ProviderTimeoutError(ProviderError):
    """Request timeout error (triggers failover)."""

    failure_kind: FailureKind = "timeout"
    triggers_failover: bool = True


class ProviderAuthError(ProviderError):
    """Missing API key env var or HTTP 401/403 authentication error."""

    failure_kind: FailureKind = "auth"
    triggers_failover: bool = False


class ProviderRequestError(ProviderError):
    """HTTP 4xx client/payload error that is not auth, 404, or 429."""

    failure_kind: FailureKind = "request"
    triggers_failover: bool = False


class ChainExhaustedError(Exception):
    """Raised when every model in the configured chain fails or is in cooldown."""

    def __init__(self, message: str, attempts: list[Any] | None = None) -> None:
        super().__init__(message)
        self.attempts = attempts or []


class PinnedModelUnavailableError(ChainExhaustedError):
    """Raised when a pinned single model is unavailable or rate-limited with fallback disabled (F-115)."""

    def __init__(
        self,
        message: str,
        *,
        model_id: str,
        provider: str,
        failure_kind: str,
        status_code: int | None = None,
        attempts: list[Any] | None = None,
    ) -> None:
        super().__init__(message, attempts=attempts)
        self.model_id = model_id
        self.provider = provider
        self.failure_kind = failure_kind
        self.status_code = status_code


@runtime_checkable
class VisionLLMProvider(Protocol):
    """Protocol implemented by every Vision-LLM provider adapter."""

    provider_name: str

    def build_payload(self, request: VisionRequest, model: ModelConfig) -> dict[str, Any]:
        """Build the provider-specific JSON payload honoring model capabilities."""

    def generate(
        self,
        request: VisionRequest,
        model: ModelConfig,
        timeout_seconds: float,
    ) -> VisionResponse:
        """Execute one inference call and return a normalized VisionResponse."""


def normalize_text_output(text: str) -> str:
    """Normalize line endings and trim outer whitespace from model output."""
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def require_api_key(
    env_var: str | None,
    *,
    provider: str,
    model_id: str,
    env_file: Path | str | None = None,
) -> str:
    """Read an API key from os.environ or gitignored .env without storing or leaking its value."""
    if not env_var:
        raise ProviderAuthError(
            f"No API key environment variable configured for provider '{provider}' "
            f"(model '{model_id}').",
            provider=provider,
            model_id=model_id,
        )
    if env_var not in os.environ:
        dotenv_target = Path(env_file) if env_file is not None else None
        load_dotenv(dotenv_target, override=False)
    value = os.environ.get(env_var, "").strip()
    if not value:
        raise ProviderAuthError(
            f"Missing API key: '{env_var}' is not set or empty "
            f"(export {env_var} or set it in src/.env; required for provider '{provider}', model '{model_id}').",
            provider=provider,
            model_id=model_id,
        )
    return value


def map_http_status_to_error(
    status_code: int,
    *,
    provider: str,
    model_id: str,
    detail: str = "",
) -> ProviderError:
    """Map an HTTP status code from a provider endpoint into the error taxonomy."""
    suffix = f": {detail}" if detail else ""
    if status_code == 429:
        return RateLimitError(
            f"{provider} rate-limited model '{model_id}' (HTTP 429){suffix}",
            provider=provider,
            model_id=model_id,
            status_code=status_code,
        )
    if status_code == 404:
        return ModelNotFoundError(
            f"{provider} model '{model_id}' not found (HTTP 404){suffix}",
            provider=provider,
            model_id=model_id,
            status_code=status_code,
        )
    if status_code in (401, 403):
        return ProviderAuthError(
            f"{provider} rejected credentials for model '{model_id}' (HTTP {status_code}){suffix}",
            provider=provider,
            model_id=model_id,
            status_code=status_code,
        )
    if status_code >= 500:
        return ProviderServerError(
            f"{provider} server error for model '{model_id}' (HTTP {status_code}){suffix}",
            provider=provider,
            model_id=model_id,
            status_code=status_code,
        )
    return ProviderRequestError(
        f"{provider} rejected request for model '{model_id}' (HTTP {status_code}){suffix}",
        provider=provider,
        model_id=model_id,
        status_code=status_code,
    )


def extract_safe_error_detail(response_text: str, max_len: int = 200) -> str:
    """Return a short sanitized error summary from an HTTP error body."""
    collapsed = " ".join(response_text.split())
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[:max_len] + "..."
