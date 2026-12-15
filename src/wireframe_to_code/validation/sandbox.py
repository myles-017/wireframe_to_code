"""Isolated Vite + strict TypeScript validation sandbox (F-080, F-081)."""

from __future__ import annotations

import hashlib
import os
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Protocol

from wireframe_to_code.config import AppConfig
from wireframe_to_code.emit.toolchain import NODE_BIN, SRC_DIR, TSC_JS, WEB_DIR
from wireframe_to_code.validation.models import CompileResult

VALIDATE_DIR = WEB_DIR / "validate"
CANDIDATE_TSX_PATH = VALIDATE_DIR / "Candidate.tsx"
CANDIDATE_META_PATH = VALIDATE_DIR / "candidateMeta.ts"
VALIDATE_TSCONFIG = VALIDATE_DIR / "tsconfig.json"
VITE_JS = WEB_DIR / "node_modules" / "vite" / "bin" / "vite.js"

_SANDBOX_LOCK = threading.Lock()
_CANDIDATE_SEQ = 0


class ComponentCompiler(Protocol):
    """Protocol for compiling a generated TSX component in strict mode (F-080)."""

    def compile(self, tsx_code: str, config: AppConfig) -> CompileResult: ...


def resolve_repo_path(path_str: str) -> Path:
    """Resolve config paths anchored at the repository root when relative."""
    p = Path(path_str)
    return p if p.is_absolute() else SRC_DIR.parent / p


def isolated_node_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Build an isolated environment pointing Node caches under ``src/.cache``."""
    env = {
        "PATH": f"{NODE_BIN.parent}:/usr/bin:/bin",
        "HOME": str(SRC_DIR / ".cache"),
        "npm_config_cache": str(SRC_DIR / ".cache" / "npm"),
    }
    if extra:
        env.update(extra)
    return env


def _write_candidate_locked(tsx_code: str) -> tuple[Path, str]:
    """Write ``Candidate.tsx`` and ``candidateMeta.ts``; caller must hold ``_SANDBOX_LOCK``."""
    global _CANDIDATE_SEQ
    VALIDATE_DIR.mkdir(parents=True, exist_ok=True)
    _CANDIDATE_SEQ += 1
    digest = hashlib.sha256(tsx_code.encode("utf-8")).hexdigest()[:8]
    version = f"{_CANDIDATE_SEQ}-{digest}"
    CANDIDATE_TSX_PATH.write_text(tsx_code, encoding="utf-8")
    CANDIDATE_META_PATH.write_text(
        f'export const CANDIDATE_VERSION = "{version}";\n',
        encoding="utf-8",
    )
    return CANDIDATE_TSX_PATH, version


def write_candidate_versioned(tsx_code: str) -> tuple[Path, str]:
    """Write ``Candidate.tsx`` + version token atomically under the sandbox lock."""
    with _SANDBOX_LOCK:
        return _write_candidate_locked(tsx_code)


def write_candidate(tsx_code: str) -> Path:
    """Write ``src/web/validate/Candidate.tsx`` atomically under the sandbox lock."""
    path, _ = write_candidate_versioned(tsx_code)
    return path


def compile_candidate(tsx_code: str, config: AppConfig | None = None) -> CompileResult:
    """Write Candidate.tsx and compile it with strict ``tsc --noEmit`` (F-080)."""
    del config
    if not NODE_BIN.exists() or not TSC_JS.exists():
        return CompileResult(
            ok=False,
            diagnostics=["Local Node/TypeScript toolchain is not installed under src/."],
        )

    VALIDATE_DIR.mkdir(parents=True, exist_ok=True)
    with _SANDBOX_LOCK:
        _write_candidate_locked(tsx_code)
        proc = subprocess.run(
            [str(NODE_BIN), str(TSC_JS), "--noEmit", "-p", str(VALIDATE_TSCONFIG)],
            cwd=WEB_DIR,
            env=isolated_node_env(),
            capture_output=True,
            text=True,
            check=False,
        )

    if proc.returncode == 0:
        return CompileResult(ok=True, diagnostics=[])

    combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part)
    diagnostics = [line.rstrip() for line in combined.splitlines() if line.strip()]
    if not diagnostics:
        diagnostics = [f"tsc failed with exit code {proc.returncode}"]
    return CompileResult(ok=False, diagnostics=diagnostics)


class SandboxCompiler:
    """Default ``ComponentCompiler`` adapter delegating to ``compile_candidate``."""

    def compile(self, tsx_code: str, config: AppConfig) -> CompileResult:
        return compile_candidate(tsx_code, config)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class ViteDevServer:
    """Context manager running an isolated Vite dev server against ``src/web/validate/``."""

    def __init__(self, *, timeout_s: float = 20.0) -> None:
        self.timeout_s = timeout_s
        self.port: int | None = None
        self._proc: subprocess.Popen[str] | None = None

    @property
    def base_url(self) -> str:
        if self.port is None:
            raise RuntimeError("ViteDevServer is not started.")
        return f"http://127.0.0.1:{self.port}"

    @property
    def validate_url(self) -> str:
        return f"{self.base_url}/validate/index.html"

    def is_alive(self) -> bool:
        """Return True if the Vite subprocess is still running."""
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> ViteDevServer:
        """Start the Vite dev server if not already running and wait until ready."""
        if self.is_alive():
            return self
        if not NODE_BIN.exists() or not VITE_JS.exists():
            raise RuntimeError("Local Node/Vite toolchain is not installed under src/.")

        self.port = _find_free_port()
        self._proc = subprocess.Popen(
            [
                str(NODE_BIN),
                str(VITE_JS),
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "--strictPort",
                "--bypass-lock",
            ],
            cwd=WEB_DIR,
            env=isolated_node_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )

        deadline = time.monotonic() + self.timeout_s
        last_err = ""
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                rc = self._proc.returncode
                output = self._proc.stdout.read() if self._proc.stdout else ""
                self._cleanup()
                raise RuntimeError(f"Vite dev server exited early ({rc}): {output.strip()}")
            try:
                with urllib.request.urlopen(self.validate_url, timeout=1.0) as resp:
                    if resp.status == 200:
                        return self
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = str(exc)
            time.sleep(0.1)

        self._cleanup()
        raise TimeoutError(
            f"Vite dev server did not become ready within {self.timeout_s:.1f}s: {last_err}"
        )

    def close(self) -> None:
        """Terminate the Vite dev server process group cleanly."""
        self._cleanup()

    def __enter__(self) -> ViteDevServer:
        return self.start()

    def _cleanup(self) -> None:
        proc = self._proc
        if proc is None:
            return
        try:
            if proc.poll() is None:
                if os.name == "posix":
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                else:
                    proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    if os.name == "posix":
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    else:
                        proc.kill()
                    proc.wait(timeout=2.0)
        finally:
            if proc.stdout is not None:
                proc.stdout.close()
            self._proc = None

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
