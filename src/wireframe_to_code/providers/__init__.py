"""Vision-LLM provider interfaces, adapters, registry, and failover chain."""

from wireframe_to_code.providers.base import (
    ChainExhaustedError,
    ModelNotFoundError,
    PinnedModelUnavailableError,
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
    HARD_MAX_SEMANTIC_CALLS,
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
    "HARD_MAX_SEMANTIC_CALLS",
    "ModelAttemptRecord",
    "ModelChainClient",
    "ModelNotFoundError",
    "OpenRouterProvider",
    "PinnedModelUnavailableError",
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
