"""Headless Playwright renderer and axe-core auditor (F-081, F-082)."""

from __future__ import annotations

import os
import time
import weakref
from typing import Any, Literal, Protocol

from playwright.sync_api import Browser, Page, sync_playwright

from wireframe_to_code.config import AppConfig
from wireframe_to_code.validation.axe import AXE_MIN_JS
from wireframe_to_code.validation.models import (
    AxeViolation,
    RenderBundle,
    RenderedBox,
    ViewportRender,
)
from wireframe_to_code.validation.runtime import RuntimeStats, WarmValidationRuntime
from wireframe_to_code.validation.sandbox import (
    ViteDevServer,
    resolve_repo_path,
    write_candidate_versioned,
)

_DOM_EXTRACT_JS = """
() => {
  const host = document.getElementById('root');
  if (!host || host.children.length === 0) {
    return {
      rootWidth: 0,
      rootHeight: 0,
      domNodeCount: 0,
      renderedDomXml: '',
      elementBoxes: {},
      allBoxes: [],
    };
  }

  const singleRoot = host.children.length === 1;
  const rootEl = singleRoot ? host.children[0] : host;
  const rootRect = rootEl.getBoundingClientRect();
  const rw = Math.max(rootRect.width, 1);
  const rh = Math.max(rootRect.height, 1);

  const esc = (s) => String(s)
    .replaceAll('&', '&amp;')
    .replaceAll('"', '&quot;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;');

  const serialize = (el) => {
    const tag = el.tagName.toLowerCase();
    const irId = el.getAttribute('data-ir-id');
    const attrs = irId ? ` data-ir-id="${esc(irId)}"` : '';
    const kids = Array.from(el.children).map(serialize).join('');
    return kids ? `<${tag}${attrs}>${kids}</${tag}>` : `<${tag}${attrs} />`;
  };

  let renderedDomXml = '';
  let domNodeCount = 0;
  let nodes = [];
  if (singleRoot) {
    renderedDomXml = serialize(rootEl);
    nodes = [rootEl, ...Array.from(rootEl.querySelectorAll('*'))];
    domNodeCount = nodes.length;
  } else {
    const inner = Array.from(host.children).map(serialize).join('');
    renderedDomXml = `<div data-synthetic="fragment">${inner}</div>`;
    nodes = Array.from(host.querySelectorAll('*'));
    domNodeCount = nodes.length;
  }

  const skipTags = new Set(['script', 'style', 'meta', 'link', 'title']);
  const elementBoxes = {};
  const allBoxes = [];

  for (const el of nodes) {
    const tag = el.tagName.toLowerCase();
    if (skipTags.has(tag)) continue;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) continue;

    const irId = el.getAttribute('data-ir-id');
    const hasText = Array.from(el.childNodes).some(
      (n) => n.nodeType === Node.TEXT_NODE && n.textContent && n.textContent.trim().length > 0
    );
    const box = {
      ir_id: irId,
      tag,
      x: rect.left - rootRect.left,
      y: rect.top - rootRect.top,
      w: rect.width,
      h: rect.height,
      norm_x: (rect.left - rootRect.left) / rw,
      norm_y: (rect.top - rootRect.top) / rh,
      norm_w: rect.width / rw,
      norm_h: rect.height / rh,
      role: el.getAttribute('role'),
      has_text: hasText,
    };
    allBoxes.push(box);
    if (irId && !(irId in elementBoxes)) {
      elementBoxes[irId] = box;
    }
  }

  return {
    rootWidth: rootRect.width,
    rootHeight: rootRect.height,
    domNodeCount,
    renderedDomXml,
    elementBoxes,
    allBoxes,
  };
}
"""

_AXE_RUN_JS = """
async (tags) => {
  const results = await window.axe.run(document, {
    runOnly: { type: 'tag', values: tags },
  });
  return results.violations.map((v) => ({
    id: v.id,
    impact: v.impact || 'moderate',
    description: v.description || '',
    help: v.help || '',
    help_url: v.helpUrl || '',
    tags: v.tags || [],
    node_count: Math.max(1, (v.nodes || []).length),
    nodes: (v.nodes || []).map((n) => {
      let irId = null;
      const target = Array.isArray(n.target) && n.target.length > 0 ? n.target[0] : null;
      if (typeof target === 'string') {
        try {
          const el = document.querySelector(target);
          const owner = el ? el.closest('[data-ir-id]') : null;
          irId = owner ? owner.getAttribute('data-ir-id') : null;
        } catch (_err) {
          irId = null;
        }
      }
      return {
        html: n.html || '',
        target: n.target || [],
        failure_summary: n.failureSummary || '',
        ir_id: irId,
      };
    }),
  }));
}
"""


class ComponentRenderer(Protocol):
    """Protocol for headless multi-viewport rendering + accessibility auditing."""

    def render(self, tsx_code: str, config: AppConfig) -> RenderBundle: ...


class PlaywrightRenderer:
    """Headless Chromium renderer + local axe-core runner across desktop and mobile viewports."""

    def __init__(
        self,
        *,
        keep_warm: bool = True,
        runtime: WarmValidationRuntime | None = None,
    ) -> None:
        self.keep_warm = keep_warm
        owns_runtime = runtime is None and keep_warm
        self._runtime: WarmValidationRuntime | None = (
            runtime if runtime is not None else (WarmValidationRuntime() if keep_warm else None)
        )
        self._finalizer = (
            weakref.finalize(self, self._runtime.close)
            if owns_runtime and self._runtime is not None
            else None
        )

    @property
    def is_warm(self) -> bool:
        return self._runtime.is_warm if self._runtime is not None else False

    @property
    def stats(self) -> RuntimeStats:
        if self._runtime is not None:
            return self._runtime.stats
        return RuntimeStats()

    def warm_up(self, config: AppConfig | None = None) -> RuntimeStats:
        """Eagerly start the warm Vite + Playwright runtime when ``keep_warm=True``."""
        if self._runtime is None:
            return RuntimeStats()
        return self._runtime.warm_up(config)

    def close(self) -> None:
        """Cleanly shut down the warm Vite + Playwright runtime if active."""
        if self._finalizer is not None:
            self._finalizer()
        elif self._runtime is not None:
            self._runtime.close()

    def __enter__(self) -> PlaywrightRenderer:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _capture_viewport(
        self,
        page: Page,
        url: str,
        viewport_name: Literal["desktop", "mobile"],
        viewport_size: tuple[int, int],
        config: AppConfig,
        runtime_errors: list[str],
        *,
        expected_version: str | None = None,
    ) -> ViewportRender:
        width, height = int(viewport_size[0]), int(viewport_size[1])
        page.set_viewport_size({"width": width, "height": height})

        errors_here: list[str] = []

        def _on_page_error(exc: Exception) -> None:
            errors_here.append(f"{viewport_name}: {exc}")

        page.on("pageerror", _on_page_error)
        try:
            target_url = (
                f"{url}?v={expected_version}&vp={viewport_name}"
                if expected_version is not None
                else url
            )
            page.goto(
                target_url,
                wait_until="networkidle",
                timeout=config.validation.render_timeout_ms,
            )
            if expected_version is not None:
                for retry in range(25):
                    actual_version = page.evaluate(
                        "() => document.documentElement.dataset.candidateVersion || null"
                    )
                    if actual_version == expected_version or errors_here:
                        break
                    time.sleep(0.04)
                    errors_here.clear()
                    page.goto(
                        f"{url}?v={expected_version}&vp={viewport_name}&r={retry}",
                        wait_until="networkidle",
                        timeout=config.validation.render_timeout_ms,
                    )

            try:
                page.wait_for_function(
                    "() => { const r = document.getElementById('root'); return Boolean(r && r.children.length > 0); }",
                    timeout=min(config.validation.render_timeout_ms, 5_000),
                )
            except Exception as exc:
                if not errors_here:
                    errors_here.append(f"{viewport_name}: root did not render children ({exc})")

            dom_data: dict[str, Any] = page.evaluate(_DOM_EXTRACT_JS)
            screenshot_png = page.screenshot(full_page=True, type="png")

            if not AXE_MIN_JS.exists():
                raise RuntimeError(f"axe-core bundle missing at {AXE_MIN_JS}")
            page.add_script_tag(path=str(AXE_MIN_JS))
            raw_violations: list[dict[str, Any]] = page.evaluate(_AXE_RUN_JS, config.validation.axe_tags)
        finally:
            page.remove_listener("pageerror", _on_page_error)

        runtime_errors.extend(errors_here)

        element_boxes = {
            ir_id: RenderedBox.model_validate(box_dict)
            for ir_id, box_dict in (dom_data.get("elementBoxes") or {}).items()
        }
        all_boxes = [RenderedBox.model_validate(b) for b in (dom_data.get("allBoxes") or [])]
        violations = [
            AxeViolation.model_validate({**v, "viewport": viewport_name})
            for v in raw_violations
        ]

        return ViewportRender(
            viewport_name=viewport_name,
            width=width,
            height=height,
            root_width=float(dom_data.get("rootWidth", 0.0)),
            root_height=float(dom_data.get("rootHeight", 0.0)),
            dom_node_count=int(dom_data.get("domNodeCount", 0)),
            screenshot_png=screenshot_png,
            element_boxes=element_boxes,
            all_boxes=all_boxes,
            rendered_dom_xml=str(dom_data.get("renderedDomXml", "")),
            axe_violations=violations,
        )

    def _render_with_browser(
        self,
        browser: Browser,
        validate_url: str,
        expected_version: str | None,
        config: AppConfig,
    ) -> RenderBundle:
        runtime_errors: list[str] = []
        context = browser.new_context(
            viewport={
                "width": config.layout.desktop_viewport[0],
                "height": config.layout.desktop_viewport[1],
            }
        )
        try:
            page = context.new_page()
            desktop = self._capture_viewport(
                page,
                validate_url,
                "desktop",
                config.layout.desktop_viewport,
                config,
                runtime_errors,
                expected_version=expected_version,
            )
            mobile = self._capture_viewport(
                page,
                validate_url,
                "mobile",
                config.layout.mobile_viewport,
                config,
                runtime_errors,
                expected_version=expected_version,
            )
        finally:
            context.close()

        return RenderBundle(desktop=desktop, mobile=mobile, runtime_errors=runtime_errors)

    def render(self, tsx_code: str, config: AppConfig) -> RenderBundle:
        if self._runtime is not None:
            return self._runtime.render(tsx_code, config, self._render_with_browser)

        _, version = write_candidate_versioned(tsx_code)
        browsers_dir = resolve_repo_path(config.validation.playwright_browsers_dir)
        os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(browsers_dir)

        with ViteDevServer(timeout_s=config.validation.vite_startup_timeout_s) as server:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=True)
                try:
                    return self._render_with_browser(browser, server.validate_url, version, config)
                finally:
                    browser.close()
