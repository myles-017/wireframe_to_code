"""Registry mapping provider identifiers to VisionLLMProvider instances (F-002)."""

from __future__ import annotations

from wireframe_to_code.providers.base import VisionLLMProvider
from wireframe_to_code.providers.fake import FakeProvider
from wireframe_to_code.providers.gemini import GeminiProvider
from wireframe_to_code.providers.openrouter import OpenRouterProvider


class ProviderRegistry:
    """Lookup table allowing new or dummy providers to be swapped by config only."""

    def __init__(self, providers: dict[str, VisionLLMProvider] | None = None) -> None:
        self._providers: dict[str, VisionLLMProvider] = dict(providers or {})

    @classmethod
    def default(cls) -> ProviderRegistry:
        """Create a registry pre-populated with Gemini, OpenRouter, and Fake adapters."""
        return cls(
            providers={
                "gemini": GeminiProvider(),
                "openrouter": OpenRouterProvider(),
                "fake": FakeProvider(),
            }
        )

    def register(self, name: str, provider: VisionLLMProvider) -> None:
        """Register or replace a provider adapter under `name`."""
        self._providers[name] = provider

    def get(self, name: str) -> VisionLLMProvider:
        """Return the registered adapter for `name`, raising KeyError if missing."""
        if name not in self._providers:
            known = ", ".join(sorted(self._providers)) or "<none>"
            raise KeyError(
                f"Unknown Vision-LLM provider {name!r}. Registered providers: {known}"
            )
        return self._providers[name]
