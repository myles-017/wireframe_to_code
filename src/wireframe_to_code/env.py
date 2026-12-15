"""Lightweight gitignored .env loader with environment-variable precedence."""

from __future__ import annotations

import os
from pathlib import Path

# Default path resolves to <repo>/src/.env
DEFAULT_ENV_FILE: Path = Path(__file__).resolve().parents[1] / ".env"


def _parse_env_value(raw_val: str) -> str:
    val = raw_val.strip()
    if not val:
        return ""
    if val[0] in {'"', "'"}:
        quote = val[0]
        end_idx = 1
        while end_idx < len(val):
            if val[end_idx] == quote and (quote == "'" or val[end_idx - 1] != "\\"):
                return val[1:end_idx]
            end_idx += 1
        return val[1:]
    # Strip inline comment only when preceded by whitespace on unquoted values
    for idx, ch in enumerate(val):
        if ch == "#" and idx > 0 and val[idx - 1].isspace():
            return val[:idx].strip()
    return val


def load_dotenv(env_path: Path | None = None, *, override: bool = False) -> list[str]:
    """Load key=value pairs from a .env file into os.environ without overriding existing env vars.

    Returns only the names of variables loaded (never their values).
    """
    target = env_path if env_path is not None else DEFAULT_ENV_FILE
    if not target.is_file():
        return []

    loaded_keys: list[str] = []
    for raw_line in target.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = _parse_env_value(raw_val)
        if override or key not in os.environ:
            os.environ[key] = value
            loaded_keys.append(key)
    return loaded_keys
