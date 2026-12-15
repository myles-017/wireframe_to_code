"""Local Node toolchain helpers: formatter and strict type-check (F-075). Everything lives under ``src/``."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[2]
WEB_DIR = SRC_DIR / "web"
GENERATED_DIR = WEB_DIR / "generated"
NODE_BIN = SRC_DIR / ".tools" / "node" / "bin" / "node"
TSC_JS = WEB_DIR / "node_modules" / "typescript" / "bin" / "tsc"
PRETTIER_JS = WEB_DIR / "node_modules" / "prettier" / "bin" / "prettier.cjs"
PRETTIER_CONFIG = WEB_DIR / ".prettierrc.json"


def toolchain_available() -> bool:
    return all(p.exists() for p in (NODE_BIN, TSC_JS, PRETTIER_JS))


def _run(args: list[str], *, input_text: str | None = None, cwd: Path = WEB_DIR) -> subprocess.CompletedProcess[str]:
    env = {
        "PATH": f"{NODE_BIN.parent}:/usr/bin:/bin",
        "HOME": str(SRC_DIR / ".cache"),
        "npm_config_cache": str(SRC_DIR / ".cache" / "npm"),
    }
    return subprocess.run(
        [str(NODE_BIN), *args], input=input_text, capture_output=True, text=True, cwd=cwd, env=env, check=False
    )


def format_tsx(code: str) -> str:
    """Format TSX with the pinned local Prettier. Raises ``RuntimeError`` on failure."""
    proc = _run(
        [str(PRETTIER_JS), "--config", str(PRETTIER_CONFIG), "--stdin-filepath", "generated/component.tsx"],
        input_text=code,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"prettier failed: {proc.stderr.strip()}")
    return proc.stdout


@dataclass(frozen=True)
class TypecheckResult:
    ok: bool
    output: str


def typecheck() -> TypecheckResult:
    """Run ``tsc --noEmit`` in strict mode over ``src/web`` (``generated/`` and ``preview/``)."""
    proc = _run([str(TSC_JS), "--noEmit", "-p", "tsconfig.json"])
    return TypecheckResult(proc.returncode == 0, (proc.stdout + proc.stderr).strip())
