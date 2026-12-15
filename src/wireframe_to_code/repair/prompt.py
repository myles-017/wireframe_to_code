"""Prompt builder for the single bounded Vision-LLM IR-patch repair call (F-092, Q#11)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from wireframe_to_code.ir.vocabulary import ELEMENT_TYPES, FUNCTIONAL_TAGS
from wireframe_to_code.repair.diagnosis import DiagnosisReport


def build_repair_prompt(
    ir: Mapping[str, Any],
    diagnosis: DiagnosisReport,
) -> str:
    """Build a targeted IR-patch repair prompt single-sourced from ELEMENT_TYPES and FUNCTIONAL_TAGS."""
    vocab_str = ", ".join(f'"{t}"' for t in ELEMENT_TYPES)
    tags_str = ", ".join(f'"{t}"' for t in FUNCTIONAL_TAGS)

    localized_defects = [
        {
            "cause": d.cause.value,
            "element_ids": d.element_ids,
            "rule_id": d.rule_id,
            "severity": d.severity,
            "summary": d.summary,
            "details": d.details,
        }
        for d in diagnosis.defects
    ]

    compact_ir = json.dumps(ir, indent=2)
    compact_diag = json.dumps(
        {
            "localized_element_ids": diagnosis.localized_element_ids,
            "defects": localized_defects,
        },
        indent=2,
    )

    return "\n".join(
        [
            "You are repairing the Intermediate Representation (IR) of a hand-drawn website wireframe.",
            "NEVER emit React, HTML, CSS, or TypeScript code. Return ONLY a minimal JSON patch to the IR.",
            "",
            "## Closed Element Vocabulary (`type`)",
            f"Allowed values ONLY: [{vocab_str}]. (`\"page\"` is reserved strictly for the single root element.)",
            "",
            "## Canonical Functional Tags (`functional_tag`)",
            f"Preferred values: [{tags_str}].",
            "",
            "## Sketching Conventions",
            "- Crossed rectangle (X inside box) = `image` placeholder.",
            "- Wavy lines = `text` body copy; larger prominent line = `heading`.",
            "- Rounded/filled button box = `button`; empty field rectangle = `input` with nearby `label`.",
            "- Top bar = `header` / `nav`; repeated sibling boxes = `card` / `list`; bottom bar = `footer`.",
            "",
            "## Required JSON Patch Format (`IRPatch`)",
            "Return JSON matching `{\"operations\": [ ... ]}` where each item has:",
            "- `op`: one of `\"update\"`, `\"add\"`, `\"remove\"`",
            "- `element_id`: target element ID string (never remove the root `\"page\"` element)",
            "- Optional fields to set (`update` / `add`): `type`, `bbox` (`{\"x\": .., \"y\": .., \"w\": .., \"h\": ..}` in [0, 1] inside parent without overlapping siblings), `parent_id`, `label`, `functional_tag`.",
            "",
            "## Strict Constraints",
            "1. Modify ONLY the defective elements needed to resolve the localized defects below.",
            "2. Do NOT touch, delete, reorder, or re-type unaffected elements or subtrees.",
            "3. Ensure every child `bbox` lies inside its parent `bbox` and sibling `bbox`es do not overlap.",
            "4. Never nest interactive controls (`button`, `input`) inside another `button` or `input`.",
            "",
            "## Localized Defect Report",
            compact_diag,
            "",
            "## Current IR",
            compact_ir,
        ]
    )
