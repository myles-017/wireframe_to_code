"""Vision-LLM provider interfaces, adapters, registry, and failover chain."""

from wireframe_to_code.providers.base import (
    ChainExhaustedError,
    ModelNotFoundError,
    ProviderAuthError,
    ProviderError,
    ProviderRequestError,
    ProviderServerError,
    ProviderTimeoutError,
    RateLimitError,
    VisionLLMProvider,
    VisionRequest,
    VisionResponse,
)
from wireframe_to_code.providers.chain import (
    BudgetExceededError,
    CallBudgetTracker,
    CallPurpose,
    ChainCallResult,
    ModelAttemptRecord,
    ModelChainClient,
)
from wireframe_to_code.providers.fake import FakeProvider
from wireframe_to_code.providers.gemini import GeminiProvider
from wireframe_to_code.providers.openrouter import OpenRouterProvider
from wireframe_to_code.providers.registry import ProviderRegistry

__all__ = [
    "BudgetExceededError",
    "CallBudgetTracker",
    "CallPurpose",
    "ChainCallResult",
    "ChainExhaustedError",
    "FakeProvider",
    "GeminiProvider",
    "ModelAttemptRecord",
    "ModelChainClient",
    "ModelNotFoundError",
    "OpenRouterProvider",
    "ProviderAuthError",
    "ProviderError",
    "ProviderRegistry",
    "ProviderRequestError",
    "ProviderServerError",
    "ProviderTimeoutError",
    "RateLimitError",
    "VisionLLMProvider",
    "VisionRequest",
    "VisionResponse",
]
