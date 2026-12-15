"""Independent Lighthouse accessibility auditor for P12 evaluation (F-127, Q#18)."""

from __future__ import annotations

import atexit
import json
import subprocess
import time
import weakref
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from wireframe_to_code.config import AppConfig
from wireframe_to_code.emit.toolchain import NODE_BIN, SRC_DIR, WEB_DIR
from wireframe_to_code.validation.sandbox import (
    ViteDevServer,
    isolated_node_env,
    resolve_repo_path,
    write_candidate_versioned,
)

LIGHTHOUSE_CLI_JS = WEB_DIR / "node_modules" / "lighthouse" / "cli" / "index.js"


class LighthouseResult(BaseModel):
    """Accessibility cross-check output from Lighthouse (F-127)."""

    auditor: str = "lighthouse"
    available: bool = False
    accessibility_score: float | None = Field(default=None, ge=0.0, le=1.0)
    failed_audits: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None


@runtime_checkable
class LighthouseAuditor(Protocol):
    """Protocol for independent accessibility auditors (F-127)."""

    def audit(self, tsx_code: str, config: AppConfig) -> LighthouseResult: ...


def find_local_chromium(config: AppConfig) -> Path | None:
    """Locate the local Playwright Chromium executable under ``src/.cache/playwright``."""
    browsers_dir = resolve_repo_path(config.validation.playwright_browsers_dir)
    if not browsers_dir.exists():
        return None
    for pattern in (
        "chromium-*/chrome-linux64/chrome",
        "chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell",
    ):
        matches = sorted(browsers_dir.glob(pattern), reverse=True)
        for match in matches:
            if match.is_file():
                return match
    return None


def parse_lighthouse_json(raw_json: str) -> LighthouseResult:
    """Parse Lighthouse JSON stdout into a typed ``LighthouseResult``."""
    payload = json.loads(raw_json)
    categories = payload.get("categories") or {}
    a11y_cat = categories.get("accessibility") or {}
    raw_score = a11y_cat.get("score")
    score = float(raw_score) if isinstance(raw_score, (int, float)) else None

    audits = payload.get("audits") or {}
    audit_refs = a11y_cat.get("auditRefs") or []
    ref_ids = {ref.get("id") for ref in audit_refs if isinstance(ref, dict) and ref.get("id")}

    failed: list[dict[str, Any]] = []
    for audit_id, audit_data in audits.items():
        if ref_ids and audit_id not in ref_ids:
            continue
        if not isinstance(audit_data, dict):
            continue
        a_score = audit_data.get("score")
        mode = audit_data.get("scoreDisplayMode")
        if mode in {"notApplicable", "informative", "manual"}:
            continue
        if isinstance(a_score, (int, float)) and a_score < 1.0:
            failed.append(
                {
                    "id": str(audit_id),
                    "title": str(audit_data.get("title", "")),
                    "score": float(a_score),
                    "description": str(audit_data.get("description", "")),
                }
            )

    return LighthouseResult(
        auditor="lighthouse",
        available=score is not None,
        accessibility_score=score,
        failed_audits=failed,
        error=None if score is not None else "Lighthouse output missing categories.accessibility.score",
    )


def _atexit_close_auditor(ref: weakref.ReferenceType[LocalLighthouseAuditor]) -> None:
    inst = ref()
    if inst is not None:
        inst.close()


class LocalLighthouseAuditor:
    """Runs local Lighthouse CLI against the isolated Vite sandbox + local Chromium."""

    def __init__(self, *, keep_warm: bool = True, timeout_s: float = 45.0) -> None:
        self.keep_warm = keep_warm
        self.timeout_s = timeout_s
        self._vite: ViteDevServer | None = None
        atexit.register(_atexit_close_auditor, weakref.ref(self))

    def close(self) -> None:
        if self._vite is not None:
            try:
                self._vite.close()
            except Exception:
                pass
            self._vite = None

    def __enter__(self) -> LocalLighthouseAuditor:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def audit(self, tsx_code: str, config: AppConfig) -> LighthouseResult:
        if not NODE_BIN.exists() or not LIGHTHOUSE_CLI_JS.exists():
            return LighthouseResult(
                available=False,
                error="Local Lighthouse CLI or Node binary is not installed under src/.",
            )
        chromium_bin = find_local_chromium(config)
        if chromium_bin is None:
            return LighthouseResult(
                available=False,
                error="Local Playwright Chromium binary was not found under src/.cache/playwright.",
            )

        _, version = write_candidate_versioned(tsx_code)

        ephemeral_vite: ViteDevServer | None = None
        try:
            if self.keep_warm:
                if self._vite is None or not self._vite.is_alive():
                    self._vite = ViteDevServer(
                        timeout_s=config.validation.vite_startup_timeout_s
                    ).start()
                server = self._vite
            else:
                ephemeral_vite = ViteDevServer(
                    timeout_s=config.validation.vite_startup_timeout_s
                ).start()
                server = ephemeral_vite

            # Give Vite's file watcher a brief moment to register the latest Candidate.tsx write.
            time.sleep(0.15)
            target_url = f"{server.validate_url}?v={version}&auditor=lighthouse"
            env = isolated_node_env(
                {
                    "CHROME_PATH": str(chromium_bin),
                    "XDG_CACHE_HOME": str(SRC_DIR / ".cache" / "xdg-cache"),
                    "XDG_CONFIG_HOME": str(SRC_DIR / ".cache" / "xdg-config"),
                }
            )
            chrome_flags = "--headless=new --no-sandbox --disable-gpu --disable-dev-shm-usage"
            proc = subprocess.run(
                [
                    str(NODE_BIN),
                    str(LIGHTHOUSE_CLI_JS),
                    target_url,
                    "--only-categories=accessibility",
                    "--output=json",
                    "--output-path=stdout",
                    "--quiet",
                    f"--chrome-flags={chrome_flags}",
                ],
                cwd=WEB_DIR,
                env=env,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
        except Exception as exc:
            return LighthouseResult(available=False, error=f"Lighthouse execution failed: {exc}")
        finally:
            if ephemeral_vite is not None:
                ephemeral_vite.close()

        if proc.returncode != 0 or not proc.stdout.strip():
            stderr_msg = (proc.stderr or proc.stdout or "").strip()[:300]
            return LighthouseResult(
                available=False,
                error=f"Lighthouse exited with code {proc.returncode}: {stderr_msg}",
            )

        try:
            return parse_lighthouse_json(proc.stdout)
        except Exception as exc:
            return LighthouseResult(available=False, error=f"Failed to parse Lighthouse JSON: {exc}")
