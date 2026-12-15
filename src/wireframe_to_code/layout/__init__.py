"""Layout planner: IR → DOM tree with Tailwind layout classes (P2, F-050–F-057)."""

from wireframe_to_code.layout.checks import check_class_conflicts, check_layout_dom, check_relative_sizing
from wireframe_to_code.layout.planner import (
    LayoutPlanningError,
    build_layout_tree,
    plan_layout,
    tree_to_dict,
)
from wireframe_to_code.layout.stage import LxmlLayoutPlannerStage

__all__ = [
    "LayoutPlanningError",
    "LxmlLayoutPlannerStage",
    "build_layout_tree",
    "check_class_conflicts",
    "check_layout_dom",
    "check_relative_sizing",
    "plan_layout",
    "tree_to_dict",
]
