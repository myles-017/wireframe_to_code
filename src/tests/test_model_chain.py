"""Tests for model chain failover, cooldowns, pinning, and call budgets (F-111..F-113)."""

from __future__ import annotations

import pytest

from wireframe_to_code.config import BudgetConfig, CooldownConfig, ModelConfig, ProviderChainConfig
from wireframe_to_code.providers.base import ChainExhaustedError, VisionRequest
from wireframe_to_code.providers.chain import (
    BudgetExceededError,
    CallBudgetTracker,
    ModelChainClient,
)
from wireframe_to_code.providers.fake import FakeProvider
from wireframe_to_code.providers.registry import ProviderRegistry


class FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _make_chain(models: list[ModelConfig], **kwargs: object) -> ProviderChainConfig:
    return ProviderChainConfig(models=models, **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("failure_mode", ["429", "5xx", "timeout", "404"])
def test_failover_triggers_on_each_transient_or_missing_model_error(
    failure_mode: str,
) -> None:
    models = [
        ModelConfig(
            model_id="m1",
            provider="fake",
            provider_options={"fail_with": failure_mode},
        ),
        ModelConfig(
            model_id="m2",
            provider="fake",
            provider_options={"response_text": '{"ok": true}'},
        ),
    ]
    client = ModelChainClient(_make_chain(models), registry=ProviderRegistry.default())
    res = client.call(VisionRequest(prompt="hello"), purpose="initial")

    assert res.serving_model_id == "m2"
    assert res.failover_count == 1
    assert res.response.text == '{"ok": true}'
    assert len(res.attempts) == 2
    assert res.attempts[0].succeeded is False
    assert res.attempts[1].succeeded is True


def test_cooldown_skips_failed_model_and_recovers_after_expiry() -> None:
    clock = FakeClock(1000.0)
    models = [
        ModelConfig(
            model_id="m1",
            provider="fake",
            provider_options={"scripted_outcomes": ["429", "from m1 recovered"]},
        ),
        ModelConfig(
            model_id="m2",
            provider="fake",
            provider_options={"response_text": "from m2"},
        ),
    ]
    chain_cfg = _make_chain(
        models,
        cooldowns=CooldownConfig(rate_limit_seconds=60.0),
    )
    fake = FakeProvider()
    reg = ProviderRegistry({"fake": fake})
    client = ModelChainClient(chain_cfg, registry=reg, clock=clock)

    # Call 1: m1 returns 429, enters 60s cooldown, fails over to m2
    res1 = client.call(VisionRequest(prompt="p1"), purpose="initial")
    assert res1.serving_model_id == "m2"
    assert client.is_in_cooldown("m1") is True

    # Call 2 at t + 30s: m1 is skipped without hitting provider
    clock.advance(30.0)
    res2 = client.call(VisionRequest(prompt="p2"), purpose="initial")
    assert res2.serving_model_id == "m2"
    assert res2.attempts[0].model_id == "m1"
    assert res2.attempts[0].skipped_cooldown is True
    assert res2.failover_count == 0
    assert [m.model_id for _, m, _ in fake.calls] == ["m1", "m2", "m2"]

    # Call 3 at t + 61s: cooldown expired, m1 is tried again and succeeds
    clock.advance(31.0)
    assert client.is_in_cooldown("m1") is False
    res3 = client.call(VisionRequest(prompt="p3"), purpose="initial")
    assert res3.serving_model_id == "m1"
    assert res3.response.text == "from m1 recovered"


def test_404_disables_model_for_entire_run() -> None:
    clock = FakeClock(0.0)
    models = [
        ModelConfig(model_id="missing", provider="fake", provider_options={"fail_with": "404"}),
        ModelConfig(model_id="backup", provider="fake", provider_options={"response_text": "ok"}),
    ]
    client = ModelChainClient(
        _make_chain(models, cooldowns=CooldownConfig(not_found_disable_for_run=True)),
        clock=clock,
    )
    res1 = client.call(VisionRequest(prompt="p1"))
    assert res1.serving_model_id == "backup"

    clock.advance(999_999.0)
    res2 = client.call(VisionRequest(prompt="p2"))
    assert res2.serving_model_id == "backup"
    assert res2.attempts[0].skipped_cooldown is True


def test_three_failovers_count_as_one_semantic_call_in_budget() -> None:
    models = [
        ModelConfig(model_id="m1", provider="fake", provider_options={"fail_with": "429"}),
        ModelConfig(model_id="m2", provider="fake", provider_options={"fail_with": "5xx"}),
        ModelConfig(model_id="m3", provider="fake", provider_options={"fail_with": "timeout"}),
        ModelConfig(model_id="m4", provider="fake", provider_options={"response_text": "ok"}),
    ]
    budget = CallBudgetTracker(BudgetConfig(max_initial_calls=1, max_schema_reprompts=2, max_repair_patches=1))
    client = ModelChainClient(_make_chain(models))

    result = client.call(VisionRequest(prompt="hello"), purpose="initial", budget=budget)
    assert result.serving_model_id == "m4"
    assert result.failover_count == 3
    assert budget.used_for("initial") == 1
    assert budget.total_used == 1

    # A second initial call must be rejected by the semantic budget
    with pytest.raises(BudgetExceededError):
        client.call(VisionRequest(prompt="second"), purpose="initial", budget=budget)


def test_exhausted_chain_raises_clear_error_with_one_attempt_per_model() -> None:
    models = [
        ModelConfig(model_id="m1", provider="fake", provider_options={"fail_with": "429"}),
        ModelConfig(model_id="m2", provider="fake", provider_options={"fail_with": "5xx"}),
        ModelConfig(model_id="m3", provider="fake", provider_options={"fail_with": "timeout"}),
    ]
    fake = FakeProvider()
    client = ModelChainClient(_make_chain(models), registry=ProviderRegistry({"fake": fake}))

    with pytest.raises(ChainExhaustedError, match="m1.*m2.*m3") as exc_info:
        client.call(VisionRequest(prompt="hello"), purpose="initial")

    assert len(fake.calls) == 3
    assert len(exc_info.value.attempts) == 3


def test_pinned_model_disables_fallback() -> None:
    models = [
        ModelConfig(model_id="m1", provider="fake", provider_options={"fail_with": "429"}),
        ModelConfig(model_id="m2", provider="fake", provider_options={"response_text": "backup"}),
    ]
    client = ModelChainClient(_make_chain(models, pinned_model="m1"))
    with pytest.raises(ChainExhaustedError) as exc_info:
        client.call(VisionRequest(prompt="hello"))
    assert len(exc_info.value.attempts) == 1
    assert exc_info.value.attempts[0].model_id == "m1"
