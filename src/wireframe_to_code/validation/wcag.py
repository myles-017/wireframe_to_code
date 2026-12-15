"""WCAG 2.1 A/AA automated vs manual-review coverage statement (F-103)."""

from __future__ import annotations

from wireframe_to_code.pipeline.contracts import (
    DEFAULT_AXE_TAGS,
    WCAG_AUTOMATED_CRITERIA,
    WCAG_COVERAGE_NOTES,
    WCAG_MANUAL_REVIEW_CRITERIA,
    WCAGCoverage,
    build_wcag_coverage,
)

__all__ = [
    "DEFAULT_AXE_TAGS",
    "WCAG_AUTOMATED_CRITERIA",
    "WCAG_COVERAGE_NOTES",
    "WCAG_MANUAL_REVIEW_CRITERIA",
    "WCAGCoverage",
    "build_wcag_coverage",
]
