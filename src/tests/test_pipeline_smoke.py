"""End-to-end stubbed pipeline, provider-swap, and smoke CLI tests (F-001, F-002, F-003)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from wireframe_to_code.config import AppConfig, ModelCapabilities, ModelConfig
from wireframe_to_code.pipeline.contracts import AccessibleDOM, EmittedComponent, LayoutDOM
from wireframe_to_code.pipeline.orchestrator import Pipeline
from wireframe_to_code.providers.fake import FakeProvider
from wireframe_to_code.providers.registry import ProviderRegistry
from wireframe_to_code.smoke_live import main as smoke_main

FIXTURE_IMAGE = (
    Path(__file__).resolve().parent / "fixtures" / "sketches" / "synthetic_landing.png"
)


class CustomEmitter:
    def run(self, dom: AccessibleDOM, ir: dict[str, Any], config: AppConfig) -> EmittedComponent:
        return EmittedComponent(tsx_code="export const Custom = () => <main />;", component_name="Custom")


class CustomLayoutPlanner:
    def run(self, ir: dict[str, Any], config: AppConfig) -> LayoutDOM:
        return LayoutDOM(xml_tree='<div class="grid grid-cols-12" />', metadata={"custom": True})


def test_pipeline_runs_end_to_end_with_stubs() -> None:
    pipeline = Pipeline.stubbed()
    result = pipeline.run(FIXTURE_IMAGE)

    assert result.validation_report.passed is True
    assert "GeneratedWireframe" in result.tsx_code
    assert result.ir is not None
    trace_names = [t.stage for t in result.stage_traces]
    assert trace_names == [
        "preprocess",
        "perception_parallel",
        "ir_builder",
        "ir_validator",
        "layout_planner",
        "a11y",
        "emitter",
        "validator",
    ]


def test_individual_stage_can_be_swapped() -> None:
    pipeline = Pipeline.stubbed(layout_planner=CustomLayoutPlanner(), emitter=CustomEmitter())
    result = pipeline.run(FIXTURE_IMAGE)
    assert result.tsx_code == "export const Custom = () => <main />;"


def test_provider_swap_needs_config_change_only() -> None:
    registry = ProviderRegistry.default()
    registry.register("dummy_a", FakeProvider(provider_name="dummy_a", default_text="Title From A"))
    registry.register("dummy_b", FakeProvider(provider_name="dummy_b", default_text="Title From B"))

    base_cfg = AppConfig().with_overrides(
        {
            "provider_chain": {
                "models": [
                    ModelConfig(
                        model_id="dummy-a-1",
                        provider="dummy_a",
                        capabilities=ModelCapabilities(supports_image=True),
                    ).model_dump()
                ]
            }
        }
    )
    pipeline = Pipeline.stubbed(config=base_cfg, registry=registry, use_model_client_in_stub=True)

    res_a = pipeline.run(FIXTURE_IMAGE)
    assert res_a.call_records[0].serving_provider == "dummy_a"
    assert "Title From A" in res_a.tsx_code

    # Swap to dummy_b purely via config override, zero downstream code change
    res_b = pipeline.run(
        FIXTURE_IMAGE,
        config_override={
            "provider_chain": {
                "models": [
                    ModelConfig(
                        model_id="dummy-b-1",
                        provider="dummy_b",
                        capabilities=ModelCapabilities(supports_image=True),
                    ).model_dump()
                ]
            }
        },
    )
    assert res_b.call_records[0].serving_provider == "dummy_b"
    assert "Title From B" in res_b.tsx_code
    assert res_a.semantic_calls_used == 1
    assert res_b.semantic_calls_used == 1


def test_per_request_config_override_flows_through_pipeline() -> None:
    pipeline = Pipeline.stubbed()
    res = pipeline.run(
        FIXTURE_IMAGE,
        config_override={"ir_validation": {"min_box_area_ratio": 0.03}},
    )
    assert res.ir is not None
    assert res.ir["min_box_area_ratio"] == pytest.approx(0.03)
    assert pipeline.config.ir_validation.min_box_area_ratio == pytest.approx(0.001)


def test_smoke_live_cli_reports_missing_env_vars_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    code = smoke_main(["--provider", "both", "--image", str(FIXTURE_IMAGE)])
    captured = capsys.readouterr()

    assert code == 1
    assert "GEMINI_API_KEY" in captured.err
    assert "OPENROUTER_API_KEY" in captured.err


def test_smoke_live_unpinned_fails_over_within_same_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from wireframe_to_code.providers.base import ProviderServerError, VisionRequest
    from wireframe_to_code.smoke_live import run_smoke_calls

    monkeypatch.setenv("GEMINI_API_KEY", "dummy-gemini")
    called: list[str] = []

    def gemini_responder(req: VisionRequest, model: ModelConfig) -> str | Exception:
        called.append(model.model_id)
        if model.model_id == "gemini-4-hydrogen":
            return ProviderServerError("503 unavailable", provider="gemini", model_id=model.model_id, status_code=503)
        return "gemini backup ok"

    def openrouter_responder(req: VisionRequest, model: ModelConfig) -> str:
        called.append(model.model_id)
        return "should not run"

    reg = ProviderRegistry(
        {
            "gemini": FakeProvider(provider_name="gemini", responder=gemini_responder),
            "openrouter": FakeProvider(provider_name="openrouter", responder=openrouter_responder),
        }
    )
    results = run_smoke_calls(providers=["gemini"], image_path=FIXTURE_IMAGE, registry=reg)

    assert len(results) == 1
    assert results[0].serving_model_id == "gemini-3.8-flash"
    assert results[0].failover_count == 1
    assert called == ["gemini-4-hydrogen", "gemini-3.8-flash"]


def test_smoke_live_main_catches_chain_exhausted_and_continues_to_next_provider(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from wireframe_to_code.providers.base import ChainExhaustedError

    def fake_run_smoke_calls(*, providers, image_path, explicit_model=None, **_kwargs):
        provider = list(providers)[0]
        if provider == "gemini":
            raise ChainExhaustedError("All Gemini models returned 503")
        from wireframe_to_code.providers.base import VisionResponse
        from wireframe_to_code.providers.chain import ChainCallResult, ModelAttemptRecord

        return [
            ChainCallResult(
                purpose="initial",
                response=VisionResponse(
                    text="openrouter ok",
                    model_id="google/gemma-4-31b-it:free",
                    provider="openrouter",
                    latency_ms=10.0,
                ),
                serving_model_id="google/gemma-4-31b-it:free",
                serving_provider="openrouter",
                failover_count=0,
                attempts=[
                    ModelAttemptRecord(
                        model_id="google/gemma-4-31b-it:free",
                        provider="openrouter",
                        succeeded=True,
                    )
                ],
            )
        ]

    monkeypatch.setattr("wireframe_to_code.smoke_live.run_smoke_calls", fake_run_smoke_calls)
    code = smoke_main(["--provider", "both", "--image", str(FIXTURE_IMAGE)])
    captured = capsys.readouterr()

    assert code == 1
    assert "[gemini] FAILED: All Gemini models returned 503" in captured.err
    assert "[openrouter] OK | model=google/gemma-4-31b-it:free" in captured.out
