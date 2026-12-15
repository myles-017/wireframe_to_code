"""Pipeline stage adapter for the real layout planner (wired as default in P8)."""

from __future__ import annotations

from typing import Any

from wireframe_to_code.config import AppConfig
from wireframe_to_code.layout.planner import plan_layout
from wireframe_to_code.pipeline.contracts import LayoutDOM


class LxmlLayoutPlannerStage:
    """Implements ``LayoutPlannerStage`` using ``plan_layout``."""

    def run(self, ir: dict[str, Any], config: AppConfig) -> LayoutDOM:
        return plan_layout(ir, config)
