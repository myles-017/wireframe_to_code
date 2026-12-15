"""Warm Vite + Playwright runtime reused across consecutive validation requests (F-101)."""

from __future__ import annotations

import atexit
import os
import queue
import threading
import time
import weakref
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

from playwright.sync_api import Browser, Playwright, sync_playwright
from pydantic import BaseModel, Field

from wireframe_to_code.config import AppConfig
from wireframe_to_code.validation.models import RenderBundle
from wireframe_to_code.validation.sandbox import (
    ViteDevServer,
    resolve_repo_path,
    write_candidate_versioned,
)


class RuntimeStats(BaseModel):
    """Lifecycle counters and timings for warm Vite/Playwright reuse verification (F-101)."""

    is_warm: bool = False
    vite_starts: int = Field(default=0, ge=0)
    browser_launches: int = Field(default=0, ge=0)
    render_count: int = Field(default=0, ge=0)
    last_startup_ms: float = Field(default=0.0, ge=0.0)
    last_render_ms: float = Field(default=0.0, ge=0.0)


def _atexit_close(ref: weakref.ReferenceType[WarmValidationRuntime]) -> None:
    runtime = ref()
    if runtime is not None:
        try:
            runtime.close()
        except Exception:
            pass


class _BrowserDisconnectedError(RuntimeError):
    """Internal signal that the warm Chromium browser disconnected."""


class WarmValidationRuntime:
    """Thread-safe warm Vite dev server + dedicated Playwright Chromium worker thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._vite: ViteDevServer | None = None
        self._worker_thread: threading.Thread | None = None
        self._job_queue: queue.Queue[tuple[Callable[[Browser], Any] | None, Future[Any]]] | None = (
            None
        )
        self._vite_starts = 0
        self._browser_launches = 0
        self._render_count = 0
        self._last_startup_ms = 0.0
        self._last_render_ms = 0.0
        atexit.register(_atexit_close, weakref.ref(self))

    @property
    def is_warm(self) -> bool:
        with self._lock:
            return self._is_warm_locked()

    @property
    def stats(self) -> RuntimeStats:
        with self._lock:
            return RuntimeStats(
                is_warm=self._is_warm_locked(),
                vite_starts=self._vite_starts,
                browser_launches=self._browser_launches,
                render_count=self._render_count,
                last_startup_ms=self._last_startup_ms,
                last_render_ms=self._last_render_ms,
            )

    def _is_warm_locked(self) -> bool:
        vite_ok = self._vite is not None and self._vite.is_alive()
        worker_ok = (
            self._worker_thread is not None
            and self._worker_thread.is_alive()
            and self._job_queue is not None
        )
        return vite_ok and worker_ok

    def _start_worker_locked(self) -> None:
        job_queue: queue.Queue[tuple[Callable[[Browser], Any] | None, Future[Any]]] = queue.Queue()
        ready_future: Future[None] = Future()

        def _worker() -> None:
            pw: Playwright | None = None
            browser: Browser | None = None
            try:
                pw = sync_playwright().start()
                browser = pw.chromium.launch(headless=True)
            except Exception as exc:  # pragma: no cover - defensive startup failure
                if browser is not None:
                    try:
                        browser.close()
                    except Exception:
                        pass
                if pw is not None:
                    try:
                        pw.stop()
                    except Exception:
                        pass
                ready_future.set_exception(exc)
                return

            ready_future.set_result(None)

            try:
                while True:
                    job_fn, fut = job_queue.get()
                    if job_fn is None:
                        fut.set_result(None)
                        break
                    try:
                        if not browser.is_connected():
                            raise _BrowserDisconnectedError("Warm Chromium browser disconnected.")
                        result = job_fn(browser)
                    except Exception as exc:
                        fut.set_exception(exc)
                    else:
                        fut.set_result(result)
            finally:
                try:
                    browser.close()
                except Exception:
                    pass
                try:
                    pw.stop()
                except Exception:
                    pass

        thread = threading.Thread(
            target=_worker,
            name="wireframe-playwright-warm-worker",
            daemon=True,
        )
        thread.start()
        ready_future.result()
        self._worker_thread = thread
        self._job_queue = job_queue
        self._browser_launches += 1

    def _stop_worker_locked(self) -> None:
        job_queue = self._job_queue
        thread = self._worker_thread
        self._job_queue = None
        self._worker_thread = None
        if job_queue is not None and thread is not None and thread.is_alive():
            stop_future: Future[None] = Future()
            job_queue.put((None, stop_future))
            try:
                stop_future.result(timeout=10.0)
            except Exception:
                pass
            thread.join(timeout=5.0)

    def _ensure_warm_locked(self, config: AppConfig) -> float:
        browsers_dir = resolve_repo_path(config.validation.playwright_browsers_dir)
        os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(browsers_dir)

        t0 = time.perf_counter()
        started_any = False

        if self._vite is None or not self._vite.is_alive():
            if self._vite is not None:
                self._vite.close()
            self._vite = ViteDevServer(timeout_s=config.validation.vite_startup_timeout_s).start()
            self._vite_starts += 1
            started_any = True

        worker_alive = (
            self._worker_thread is not None
            and self._worker_thread.is_alive()
            and self._job_queue is not None
        )
        if worker_alive and self._job_queue is not None:
            ping_future: Future[bool] = Future()
            self._job_queue.put((lambda b: b.is_connected(), ping_future))
            try:
                if not ping_future.result(timeout=5.0):
                    worker_alive = False
            except Exception:
                worker_alive = False
            if not worker_alive:
                self._stop_worker_locked()

        if not worker_alive:
            self._start_worker_locked()
            started_any = True

        return round((time.perf_counter() - t0) * 1000.0, 3) if started_any else 0.0

    def warm_up(self, config: AppConfig | None = None) -> RuntimeStats:
        """Start Vite and Playwright Chromium if not already warm (F-101)."""
        cfg = config or AppConfig()
        with self._lock:
            startup_ms = self._ensure_warm_locked(cfg)
            self._last_startup_ms = startup_ms
            return RuntimeStats(
                is_warm=self._is_warm_locked(),
                vite_starts=self._vite_starts,
                browser_launches=self._browser_launches,
                render_count=self._render_count,
                last_startup_ms=self._last_startup_ms,
                last_render_ms=self._last_render_ms,
            )

    def render(
        self,
        tsx_code: str,
        config: AppConfig,
        capture_fn: Callable[[Browser, str, str, AppConfig], RenderBundle],
    ) -> RenderBundle:
        """Render ``tsx_code`` on the warm Vite + Chromium runtime."""
        with self._lock:
            startup_ms = self._ensure_warm_locked(config)
            _, version = write_candidate_versioned(tsx_code)
            assert self._vite is not None
            validate_url = self._vite.validate_url

            render_t0 = time.perf_counter()
            for attempt in range(2):
                job_queue = self._job_queue
                if job_queue is None:
                    startup_ms += self._ensure_warm_locked(config)
                    job_queue = self._job_queue
                    assert job_queue is not None

                fut: Future[RenderBundle] = Future()
                job_queue.put((lambda browser: capture_fn(browser, validate_url, version, config), fut))
                try:
                    bundle = fut.result()
                    break
                except _BrowserDisconnectedError:
                    if attempt == 1:
                        raise
                    self._stop_worker_locked()
                    startup_ms += self._ensure_warm_locked(config)

            self._render_count += 1
            self._last_startup_ms = round(startup_ms, 3)
            self._last_render_ms = round((time.perf_counter() - render_t0) * 1000.0, 3)
            return bundle

    def close(self) -> None:
        """Shut down warm Playwright Chromium and Vite dev server cleanly."""
        with self._lock:
            self._stop_worker_locked()
            if self._vite is not None:
                self._vite.close()
                self._vite = None

    def __enter__(self) -> WarmValidationRuntime:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
