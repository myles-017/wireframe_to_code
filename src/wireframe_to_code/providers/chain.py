"""Ordered model chain with failover, cooldowns, and semantic call budget tracking (F-111..F-113)."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from wireframe_to_code.config import BudgetConfig, CooldownConfig, ProviderChainConfig
from wireframe_to_code.env import load_dotenv
from wireframe_to_code.providers.base import (
    ChainExhaustedError,
    PinnedModelUnavailableError,
    ProviderError,
    VisionRequest,
    VisionResponse,
)
from wireframe_to_code.providers.registry import ProviderRegistry

CallPurpose = Literal["initial", "schema_reprompt", "repair_patch"]
HARD_MAX_SEMANTIC_CALLS = 4


class BudgetExceededError(Exception):
    """Raised when a stage attempts to exceed the semantic LLM call budget."""


class CallBudgetTracker:
    """Tracks semantic LLM calls independently from transport-level failovers (F-100, F-113)."""

    def __init__(self, config: BudgetConfig) -> None:
        self.config = config
        self._counts: dict[CallPurpose, int] = {
            "initial": 0,
            "schema_reprompt": 0,
            "repair_patch": 0,
        }

    def limit_for(self, purpose: CallPurpose) -> int:
        if purpose == "initial":
            return self.config.max_initial_calls
        if purpose == "schema_reprompt":
            return self.config.max_schema_reprompts
        return self.config.max_repair_patches

    def used_for(self, purpose: CallPurpose) -> int:
        return self._counts[purpose]

    @property
    def total_used(self) -> int:
        return sum(self._counts.values())

    @property
    def effective_max_total_calls(self) -> int:
        return min(self.config.max_total_semantic_calls, HARD_MAX_SEMANTIC_CALLS)

    def can_consume(self, purpose: CallPurpose) -> bool:
        return (
            self._counts[purpose] < self.limit_for(purpose)
            and self.total_used < self.effective_max_total_calls
        )

    def consume(self, purpose: CallPurpose) -> None:
        limit = self.limit_for(purpose)
        if self._counts[purpose] >= limit:
            raise BudgetExceededError(
                f"Semantic call budget exhausted for '{purpose}': "
                f"used {self._counts[purpose]} of {limit}."
            )
        hard_limit = self.effective_max_total_calls
        if self.total_used >= hard_limit:
            raise BudgetExceededError(
                f"Total semantic call budget exhausted: "
                f"used {self.total_used} of {hard_limit}."
            )
        self._counts[purpose] += 1


class ModelAttemptRecord(BaseModel):
    """Record of one model visit (attempted or skipped due to cooldown) during a chain call."""

    model_id: str
    provider: str
    succeeded: bool
    error_kind: str | None = None
    error_message: str | None = None
    latency_ms: float | None = None
    skipped_cooldown: bool = False


class ChainCallResult(BaseModel):
    """Result of one logical call across the model chain, with full attribution."""

    purpose: CallPurpose
    response: VisionResponse
    serving_model_id: str
    serving_provider: str
    failover_count: int = Field(ge=0)
    attempts: list[ModelAttemptRecord]


def _cooldown_duration_for_error(error: ProviderError, cooldowns: CooldownConfig) -> float:
    if error.failure_kind == "rate_limit":
        return cooldowns.rate_limit_seconds
    if error.failure_kind == "timeout":
        return cooldowns.timeout_seconds
    if error.failure_kind == "not_found":
        if cooldowns.not_found_disable_for_run:
            return math.inf
        return cooldowns.not_found_seconds
    return cooldowns.server_error_seconds


class ModelChainClient:
    """Executes VisionRequests along a configured model chain with cooldown-aware failover."""

    def __init__(
        self,
        config: ProviderChainConfig,
        registry: ProviderRegistry | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self.registry = registry or ProviderRegistry.default()
        self.clock = clock
        self._cooldown_until: dict[str, float] = {}

    def is_in_cooldown(self, model_id: str) -> bool:
        """Return True if `model_id` is currently skipped due to cooldown."""
        until = self._cooldown_until.get(model_id)
        if until is None:
            return False
        if math.isinf(until):
            return True
        return self.clock() < until

    def clear_cooldowns(self) -> None:
        """Reset all active model cooldowns."""
        self._cooldown_until.clear()

    def call(
        self,
        request: VisionRequest,
        *,
        purpose: CallPurpose = "initial",
        budget: CallBudgetTracker | None = None,
    ) -> ChainCallResult:
        """Send one semantic request, failing over at most once per configured model."""
        if budget is not None:
            budget.consume(purpose)

        dotenv_target = Path(self.config.env_file) if self.config.env_file is not None else None
        load_dotenv(dotenv_target, override=False)

        models = self.config.ordered_models()
        is_pinned = self.config.pinned_model is not None
        attempts: list[ModelAttemptRecord] = []
        failover_count = 0

        for model in models:
            if self.is_in_cooldown(model.model_id):
                attempts.append(
                    ModelAttemptRecord(
                        model_id=model.model_id,
                        provider=model.provider,
                        succeeded=False,
                        error_kind="cooldown",
                        error_message="Skipped: model is in cooldown",
                        skipped_cooldown=True,
                    )
                )
                if is_pinned:
                    raise PinnedModelUnavailableError(
                        f"Pinned model '{model.model_id}' (provider '{model.provider}') is currently "
                        f"unavailable (in cooldown after an earlier error; fallback is disabled) "
                        f"for '{purpose}'. Please retry later.",
                        model_id=model.model_id,
                        provider=model.provider,
                        failure_kind="cooldown",
                        status_code=None,
                        attempts=attempts,
                    )
                continue

            adapter = self.registry.get(model.provider)
            try:
                response = adapter.generate(
                    request,
                    model,
                    self.config.request_timeout_seconds,
                )
            except ProviderError as exc:
                if not exc.triggers_failover:
                    raise
                duration = _cooldown_duration_for_error(exc, self.config.cooldowns)
                if math.isinf(duration):
                    self._cooldown_until[model.model_id] = math.inf
                elif duration > 0:
                    self._cooldown_until[model.model_id] = self.clock() + duration
                attempts.append(
                    ModelAttemptRecord(
                        model_id=model.model_id,
                        provider=model.provider,
                        succeeded=False,
                        error_kind=exc.failure_kind,
                        error_message=str(exc),
                    )
                )
                if is_pinned:
                    status_note = f" (HTTP {exc.status_code})" if exc.status_code is not None else ""
                    raise PinnedModelUnavailableError(
                        f"Pinned model '{model.model_id}' (provider '{model.provider}') failed with "
                        f"{exc.failure_kind}{status_note} during '{purpose}' (fallback is disabled): "
                        f"{exc}. Please retry later.",
                        model_id=model.model_id,
                        provider=model.provider,
                        failure_kind=exc.failure_kind,
                        status_code=exc.status_code,
                        attempts=attempts,
                    ) from exc
                failover_count += 1
                continue

            attempts.append(
                ModelAttemptRecord(
                    model_id=model.model_id,
                    provider=model.provider,
                    succeeded=True,
                    latency_ms=response.latency_ms,
                )
            )
            return ChainCallResult(
                purpose=purpose,
                response=response,
                serving_model_id=response.model_id,
                serving_provider=response.provider,
                failover_count=failover_count,
                attempts=attempts,
            )

        summary = "; ".join(
            f"{a.model_id} ({a.error_kind}: {a.error_message})" for a in attempts
        )
        raise ChainExhaustedError(
            f"All models in chain failed or were in cooldown for '{purpose}': {summary}",
            attempts=attempts,
        )
