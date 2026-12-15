"""axe-core WCAG 2.1 A/AA scoring with DOM-size normalization (F-082, Q#9)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from wireframe_to_code.emit.toolchain import WEB_DIR
from wireframe_to_code.validation.models import AxeViolation, ViewportRender

AXE_MIN_JS = WEB_DIR / "node_modules" / "axe-core" / "axe.min.js"


def compute_axe_score(
    violations: Sequence[AxeViolation | Mapping[str, Any]],
    dom_node_count: int,
    weights: Mapping[str, float],
) -> float:
    """Compute severity-weighted violation sum normalized by rendered DOM size (F-082).

    Dividing by ``max(1, dom_node_count)`` prevents score improvement via DOM shrinkage:
    deleting clean elements shrinks the denominator and strictly increases (never lowers)
    the normalized score when any violation remains.
    """
    if not violations:
        return 0.0

    default_weight = float(weights.get("moderate", 0.2))
    total_weighted = 0.0
    for violation in violations:
        if isinstance(violation, AxeViolation):
            impact = violation.impact or "moderate"
            node_count = max(1, violation.node_count)
        else:
            impact = str(violation.get("impact") or "moderate")
            if "node_count" in violation and violation["node_count"] is not None:
                node_count = max(1, int(violation["node_count"]))
            else:
                nodes = violation.get("nodes")
                node_count = max(1, len(nodes)) if isinstance(nodes, Sequence) else 1
        weight = float(weights.get(impact, default_weight))
        total_weighted += weight * node_count

    return total_weighted / max(1, int(dom_node_count))


def aggregate_axe_results(
    desktop: ViewportRender,
    mobile: ViewportRender,
    weights: Mapping[str, float],
) -> tuple[list[dict[str, Any]], float, int]:
    """Combine desktop and mobile axe results, returning violations, max score, and DOM size."""
    desktop_score = compute_axe_score(desktop.axe_violations, desktop.dom_node_count, weights)
    mobile_score = compute_axe_score(mobile.axe_violations, mobile.dom_node_count, weights)

    combined = [v.model_dump(mode="json") for v in desktop.axe_violations] + [
        v.model_dump(mode="json") for v in mobile.axe_violations
    ]
    return combined, max(desktop_score, mobile_score), desktop.dom_node_count
