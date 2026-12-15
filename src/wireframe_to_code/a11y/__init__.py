"""Accessibility-by-construction rules (P3, F-060–F-067)."""

from wireframe_to_code.a11y.apply import apply_a11y, apply_a11y_report
from wireframe_to_code.a11y.checks import check_a11y_dom, check_palette
from wireframe_to_code.a11y.palette import ALLOWED_COLOUR_CLASSES, VERIFIED_PAIRS, verify_aa
from wireframe_to_code.a11y.rules import RULES
from wireframe_to_code.a11y.stage import RuleA11yStage

__all__ = [
    "ALLOWED_COLOUR_CLASSES",
    "RULES",
    "VERIFIED_PAIRS",
    "RuleA11yStage",
    "apply_a11y",
    "apply_a11y_report",
    "check_a11y_dom",
    "check_palette",
    "verify_aa",
]
