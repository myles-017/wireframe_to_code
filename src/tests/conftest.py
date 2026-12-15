"""Global test fixtures isolating automated tests from local src/.env secrets."""

from __future__ import annotations

from pathlib import Path

import pytest

import wireframe_to_code.env as env_module


@pytest.fixture(autouse=True)
def _isolate_real_dotenv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Prevent automated tests from ever reading the user's real src/.env file."""
    monkeypatch.setattr(env_module, "DEFAULT_ENV_FILE", tmp_path / ".env.disabled")
