"""Pipeline stage adapter for the emitter (wired as default in P8)."""

from __future__ import annotations

from typing import Any

from wireframe_to_code.config import AppConfig
from wireframe_to_code.emit.emitter import COMPONENT_NAME, emit
from wireframe_to_code.emit.toolchain import format_tsx, toolchain_available
from wireframe_to_code.pipeline.contracts import AccessibleDOM, EmittedComponent


class RuleEmitterStage:
    """Implements ``EmitterStage``: emit TSX and format it when the local toolchain is installed."""

    def run(self, dom: AccessibleDOM, ir: dict[str, Any], config: AppConfig) -> EmittedComponent:
        code = emit(dom, config)
        if toolchain_available():
            code = format_tsx(code)
        return EmittedComponent(
            tsx_code=code,
            component_name=COMPONENT_NAME,
            accessible_dom_xml=dom.xml_tree,
        )
