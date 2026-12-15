"""Tests for central configuration, model chain ordering, and overrides (F-003, F-111, F-114)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from wireframe_to_code.config import AppConfig, ModelCapabilities, ModelConfig


def test_default_config_contains_q13_chain_and_thresholds() -> None:
    cfg = AppConfig()
    assert cfg.provider_chain.direction == "strong_to_weak"
    assert [m.model_id for m in cfg.provider_chain.ordered_models()] == [
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
        "google/gemma-4-31b-it:free",
        "nvidia/nemotron-3.5-super-vl:free",
    ]
    assert cfg.budgets.max_initial_calls == 1
    assert cfg.budgets.max_schema_reprompts == 2
    assert cfg.budgets.max_repair_patches == 1
    assert cfg.budgets.max_total_semantic_calls == 4
    assert cfg.preprocess.max_longest_side_px == 800
    assert cfg.preprocess.jpeg_quality == 70
    assert cfg.preprocess.min_jpeg_quality == 50
    assert cfg.preprocess.target_max_bytes == 200_000
    assert cfg.preprocess.threshold_mode == "soft"
    assert cfg.ir_validation.max_tree_depth == 4
    assert cfg.ir_validation.min_box_area_ratio == pytest.approx(0.001)
    assert cfg.provider_chain.cooldowns.rate_limit_seconds == pytest.approx(60.0)
    assert cfg.provider_chain.cooldowns.server_error_seconds == pytest.approx(30.0)
    assert cfg.provider_chain.cooldowns.timeout_seconds == pytest.approx(30.0)
    assert cfg.provider_chain.cooldowns.not_found_disable_for_run is True


def test_ordered_models_direction_removal_and_pinning() -> None:
    cfg = AppConfig()
    reversed_cfg = cfg.with_overrides({"provider_chain": {"direction": "weak_to_strong"}})
    assert [m.model_id for m in reversed_cfg.provider_chain.ordered_models()] == [
        "nvidia/nemotron-3.5-super-vl:free",
        "google/gemma-4-31b-it:free",
        "gemini-3.5-flash-lite",
        "gemini-3.6-flash",
        "gemini-3.8-flash",
        "gemini-4-hydrogen",
    ]

    pinned_cfg = cfg.with_overrides({"provider_chain": {"pinned_model": "gemini-3.6-flash"}})
    assert [m.model_id for m in pinned_cfg.provider_chain.ordered_models()] == [
        "gemini-3.6-flash"
    ]

    bad_pinned = cfg.with_overrides({"provider_chain": {"pinned_model": "does-not-exist"}})
    with pytest.raises(ValueError, match="does-not-exist"):
        bad_pinned.provider_chain.ordered_models()


def test_with_overrides_does_not_mutate_base_config() -> None:
    base = AppConfig()
    updated = base.with_overrides(
        {
            "ir_validation": {"max_tree_depth": 6, "min_box_area_ratio": 0.02},
            "provider_chain": {"direction": "weak_to_strong"},
        }
    )
    assert base.ir_validation.max_tree_depth == 4
    assert base.ir_validation.min_box_area_ratio == pytest.approx(0.001)
    assert base.provider_chain.direction == "strong_to_weak"

    assert updated.ir_validation.max_tree_depth == 6
    assert updated.ir_validation.min_box_area_ratio == pytest.approx(0.02)
    assert updated.provider_chain.direction == "weak_to_strong"


def test_from_yaml_and_from_json_roundtrip(tmp_path: Path) -> None:
    yaml_path = tmp_path / "config.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                "provider_chain:",
                "  direction: weak_to_strong",
                "preprocess:",
                "  jpeg_quality: 75",
            ]
        ),
        encoding="utf-8",
    )
    yaml_cfg = AppConfig.from_yaml(yaml_path)
    assert yaml_cfg.provider_chain.direction == "weak_to_strong"
    assert yaml_cfg.preprocess.jpeg_quality == 75

    json_path = tmp_path / "config.json"
    json_path.write_text(
        json.dumps({"layout": {"grid_columns": 24}}),
        encoding="utf-8",
    )
    json_cfg = AppConfig.from_json(json_path)
    assert json_cfg.layout.grid_columns == 24


def test_config_rejects_raw_secret_in_api_key_env() -> None:
    with pytest.raises(ValidationError, match="environment variable name"):
        ModelConfig(
            model_id="gemini-test",
            provider="gemini",
            api_key_env="AIzaSyFakeSecretValue12345",
            capabilities=ModelCapabilities(),
        )

    for model in AppConfig().provider_chain.models:
        assert model.api_key_env in {"GEMINI_API_KEY", "OPENROUTER_API_KEY"}
