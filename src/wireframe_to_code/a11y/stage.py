"""Pipeline stage adapter for the accessibility rules (wired as default in P8)."""

from __future__ import annotations

from lxml import etree

from wireframe_to_code.a11y.apply import apply_a11y_report, summarize
from wireframe_to_code.config import AppConfig
from wireframe_to_code.pipeline.contracts import AccessibleDOM, LayoutDOM


class RuleA11yStage:
    """Implements ``A11yStage`` using ``apply_a11y``."""

    def run(self, dom: LayoutDOM, config: AppConfig) -> AccessibleDOM:
        tree, issues = apply_a11y_report(etree.fromstring(dom.xml_tree), config)
        return AccessibleDOM(
            xml_tree=etree.tostring(tree, encoding="unicode"),
            metadata={**dom.metadata, **summarize(tree, issues)},
        )
