"""Tests for gitignored .env loading and environment-variable precedence."""

from __future__ import annotations

from pathlib import Path

import pytest

import wireframe_to_code.env as env_module
from wireframe_to_code.config import AppConfig
from wireframe_to_code.env import load_dotenv
from wireframe_to_code.providers.base import ProviderAuthError, VisionRequest, require_api_key
from wireframe_to_code.providers.fake import FakeProvider
from wireframe_to_code.providers.registry import ProviderRegistry
from wireframe_to_code.smoke_live import run_smoke_calls

FIXTURE_IMAGE = (
    Path(__file__).resolve().parent / "fixtures" / "sketches" / "synthetic_landing.png"
)


def test_load_dotenv_parses_formats_and_respects_env_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# Comment line",
                "",
                "TEST_PLAIN_KEY=from_dotenv_plain",
                'TEST_DOUBLE_KEY="from dotenv double" # inline comment',
                "TEST_SINGLE_KEY='from dotenv single'",
                "export TEST_EXPORT_KEY=from_dotenv_export",
                "TEST_PRECEDENCE_KEY=should_not_override",
            ]
        ),
        encoding="utf-8",
    )

    for key in (
        "TEST_PLAIN_KEY",
        "TEST_DOUBLE_KEY",
        "TEST_SINGLE_KEY",
        "TEST_EXPORT_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TEST_PRECEDENCE_KEY", "from_real_env")

    loaded = load_dotenv(env_file)

    assert loaded == [
        "TEST_PLAIN_KEY",
        "TEST_DOUBLE_KEY",
        "TEST_SINGLE_KEY",
        "TEST_EXPORT_KEY",
    ]
    assert monkeypatch  # keep fixture bound until teardown
    import os

    assert os.environ["TEST_PLAIN_KEY"] == "from_dotenv_plain"
    assert os.environ["TEST_DOUBLE_KEY"] == "from dotenv double"
    assert os.environ["TEST_SINGLE_KEY"] == "from dotenv single"
    assert os.environ["TEST_EXPORT_KEY"] == "from_dotenv_export"
    assert os.environ["TEST_PRECEDENCE_KEY"] == "from_real_env"

    # Clean up loaded keys so test env stays clean
    for key in loaded:
        monkeypatch.delenv(key, raising=False)


def test_load_dotenv_missing_or_empty_returns_empty(tmp_path: Path) -> None:
    assert load_dotenv(tmp_path / "nonexistent.env") == []

    empty_file = tmp_path / ".env"
    empty_file.write_text("", encoding="utf-8")
    assert load_dotenv(empty_file) == []


def test_require_api_key_loads_from_dotenv_unless_env_already_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=from_dotenv_secret\n", encoding="utf-8")
    monkeypatch.setattr(env_module, "DEFAULT_ENV_FILE", env_file)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    # Loads automatically from .env when unset
    assert (
        require_api_key("GEMINI_API_KEY", provider="gemini", model_id="gemini-test")
        == "from_dotenv_secret"
    )

    # Existing env var takes precedence over .env
    monkeypatch.setenv("GEMINI_API_KEY", "from_shell_env")
    assert (
        require_api_key("GEMINI_API_KEY", provider="gemini", model_id="gemini-test")
        == "from_shell_env"
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


def test_require_api_key_empty_error_mentions_dotenv_without_leaking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ProviderAuthError, match=r"src/\.env"):
        require_api_key(
            "OPENROUTER_API_KEY",
            provider="openrouter",
            model_id="test-model",
            env_file=tmp_path / "missing.env",
        )


def test_smoke_live_loads_dotenv_with_env_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=dotenv_gemini_key\nOPENROUTER_API_KEY=dotenv_openrouter_key\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "env_openrouter_key")

    seen_keys: dict[str, str] = {}

    def responder(req: VisionRequest, model: object) -> str:
        import os

        seen_keys["GEMINI_API_KEY"] = os.environ["GEMINI_API_KEY"]
        seen_keys["OPENROUTER_API_KEY"] = os.environ["OPENROUTER_API_KEY"]
        return "ok"

    cfg = AppConfig().with_overrides(
        {"provider_chain": {"env_file": str(env_file)}}
    )
    reg = ProviderRegistry(
        {
            "gemini": FakeProvider(provider_name="gemini", responder=responder),
            "openrouter": FakeProvider(provider_name="openrouter", responder=responder),
        }
    )

    results = run_smoke_calls(
        providers=["gemini", "openrouter"],
        image_path=FIXTURE_IMAGE,
        config=cfg,
        registry=reg,
    )
    assert len(results) == 2
    assert seen_keys["GEMINI_API_KEY"] == "dotenv_gemini_key"
    assert seen_keys["OPENROUTER_API_KEY"] == "env_openrouter_key"

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
