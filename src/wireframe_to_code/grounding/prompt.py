"""Prompt builder for Vision-LLM wireframe grounding (F-020, F-024, Q#12)."""

from __future__ import annotations

import json
from typing import Any

from wireframe_to_code.ir.vocabulary import ELEMENT_TYPES, FUNCTIONAL_TAGS, ROOT_TYPE

GROUNDING_SYSTEM_PROMPT = (
    "You are a hand-drawn website wireframe structure parser. "
    "Never write HTML, CSS, JavaScript, or React code. "
    "Output strictly valid JSON matching the requested schema and closed element vocabulary."
)

# Q#12: Standard hand-drawn wireframe conventions mapped to ElementType values.
SKETCHING_CONVENTIONS: tuple[tuple[str, str], ...] = (
    ("Outer page boundary / full canvas", "page (exactly one root, parent_id=null, bbox {x:0,y:0,w:1,h:1})"),
    ("Horizontal top bar across the page", "header (contains branding heading and/or nav)"),
    ("Row of short links or tabs (often separated by '|' or spaces)", "nav (combine link labels with ' | ' if one nav block)"),
    ("Large, bold, or underlined title text", "heading"),
    ("Wavy / squiggly horizontal lines or multi-line paragraph scribbles", "text"),
    ("Short text directly above or beside an input field", "label"),
    ("Rounded rectangle or pill containing a short action word", "button"),
    ("Empty or placeholder-labeled rectangle or underline for user entry", "input"),
    ("Box with an X / diagonal cross, or mountain/sun placeholder icon", "image"),
    ("Repeated bordered content box grouping image/heading/text/button", "card"),
    ("Stacked or bulleted repeated items", "list"),
    ("Horizontal bar along the bottom of the page", "footer"),
)

# Q#12: Two concise, schema-valid JSON few-shot examples (landing page + form).
FEW_SHOT_EXAMPLES: tuple[dict[str, Any], ...] = (
    {
        "name": "landing_page",
        "description": "Header (brand + nav), hero image + heading/text/CTA button, 2-card row, footer.",
        "output": {
            "elements": [
                {"id": "root", "type": "page", "bbox": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}, "parent_id": None, "label": None, "functional_tag": "page_root"},
                {"id": "hdr", "type": "header", "bbox": {"x": 0.02, "y": 0.02, "w": 0.96, "h": 0.1}, "parent_id": "root", "label": None, "functional_tag": "branding"},
                {"id": "brand", "type": "heading", "bbox": {"x": 0.04, "y": 0.04, "w": 0.25, "h": 0.06}, "parent_id": "hdr", "label": "Acme", "functional_tag": "branding"},
                {"id": "nav", "type": "nav", "bbox": {"x": 0.55, "y": 0.04, "w": 0.4, "h": 0.06}, "parent_id": "hdr", "label": "Home | Features | Pricing", "functional_tag": "navigation"},
                {"id": "hero_img", "type": "image", "bbox": {"x": 0.04, "y": 0.16, "w": 0.44, "h": 0.28}, "parent_id": "root", "label": "Product preview", "functional_tag": "hero_media"},
                {"id": "hero_title", "type": "heading", "bbox": {"x": 0.52, "y": 0.18, "w": 0.44, "h": 0.07}, "parent_id": "root", "label": "Build faster", "functional_tag": "page_title"},
                {"id": "hero_text", "type": "text", "bbox": {"x": 0.52, "y": 0.27, "w": 0.44, "h": 0.08}, "parent_id": "root", "label": "Turn sketches into code.", "functional_tag": "body_copy"},
                {"id": "hero_cta", "type": "button", "bbox": {"x": 0.52, "y": 0.37, "w": 0.22, "h": 0.07}, "parent_id": "root", "label": "Get Started", "functional_tag": "primary_action"},
                {"id": "card1", "type": "card", "bbox": {"x": 0.04, "y": 0.48, "w": 0.44, "h": 0.34}, "parent_id": "root", "label": None, "functional_tag": "content_card"},
                {"id": "card1_h", "type": "heading", "bbox": {"x": 0.07, "y": 0.52, "w": 0.38, "h": 0.06}, "parent_id": "card1", "label": "Fast", "functional_tag": "section_heading"},
                {"id": "card1_t", "type": "text", "bbox": {"x": 0.07, "y": 0.61, "w": 0.38, "h": 0.14}, "parent_id": "card1", "label": "Deterministic layout.", "functional_tag": "body_copy"},
                {"id": "card2", "type": "card", "bbox": {"x": 0.52, "y": 0.48, "w": 0.44, "h": 0.34}, "parent_id": "root", "label": None, "functional_tag": "content_card"},
                {"id": "card2_h", "type": "heading", "bbox": {"x": 0.55, "y": 0.52, "w": 0.38, "h": 0.06}, "parent_id": "card2", "label": "Accessible", "functional_tag": "section_heading"},
                {"id": "card2_t", "type": "text", "bbox": {"x": 0.55, "y": 0.61, "w": 0.38, "h": 0.14}, "parent_id": "card2", "label": "WCAG AA by construction.", "functional_tag": "body_copy"},
                {"id": "ftr", "type": "footer", "bbox": {"x": 0.02, "y": 0.88, "w": 0.96, "h": 0.1}, "parent_id": "root", "label": "Copyright 2026", "functional_tag": "footer_info"},
            ]
        },
    },
    {
        "name": "sign_in_form",
        "description": "Centered sign-in form with heading, email & password labels/inputs, submit button, and link.",
        "output": {
            "elements": [
                {"id": "root", "type": "page", "bbox": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}, "parent_id": None, "label": None, "functional_tag": "page_root"},
                {"id": "title", "type": "heading", "bbox": {"x": 0.25, "y": 0.08, "w": 0.5, "h": 0.08}, "parent_id": "root", "label": "Sign In", "functional_tag": "page_title"},
                {"id": "email_lbl", "type": "label", "bbox": {"x": 0.2, "y": 0.22, "w": 0.6, "h": 0.05}, "parent_id": "root", "label": "Email", "functional_tag": "input_label"},
                {"id": "email_in", "type": "input", "bbox": {"x": 0.2, "y": 0.28, "w": 0.6, "h": 0.08}, "parent_id": "root", "label": "you@example.com", "functional_tag": "email"},
                {"id": "pwd_lbl", "type": "label", "bbox": {"x": 0.2, "y": 0.42, "w": 0.6, "h": 0.05}, "parent_id": "root", "label": "Password", "functional_tag": "input_label"},
                {"id": "pwd_in", "type": "input", "bbox": {"x": 0.2, "y": 0.48, "w": 0.6, "h": 0.08}, "parent_id": "root", "label": "Enter password", "functional_tag": "password"},
                {"id": "submit_btn", "type": "button", "bbox": {"x": 0.2, "y": 0.62, "w": 0.6, "h": 0.09}, "parent_id": "root", "label": "Log In", "functional_tag": "form_submit"},
                {"id": "forgot_link", "type": "button", "bbox": {"x": 0.3, "y": 0.75, "w": 0.4, "h": 0.06}, "parent_id": "root", "label": "Forgot password?", "functional_tag": "link"},
            ]
        },
    },
)


def build_grounding_prompt(
    *,
    aspect_ratio: float | None = None,
    include_few_shot: bool = True,
    error_report: dict[str, Any] | None = None,
) -> str:
    """Build the Vision-LLM grounding prompt with single-sourced vocabulary and conventions (F-020)."""
    vocab_csv = ", ".join(ELEMENT_TYPES)
    tags_csv = ", ".join(FUNCTIONAL_TAGS)
    conventions_lines = "\n".join(
        f"- {cue} -> {meaning}" for cue, meaning in SKETCHING_CONVENTIONS
    )

    sections: list[str] = [
        "Parse the attached hand-drawn website wireframe into a flat JSON list of UI elements.",
        "",
        f"Closed element vocabulary (use ONLY these exact strings): {vocab_csv}",
        f"Root rule: Include exactly one '{ROOT_TYPE.value}' root element with parent_id=null and bbox {{x:0, y:0, w:1, h:1}}. Every other element must reference a valid parent_id.",
        "",
        "Coordinates & hierarchy:",
        "- Normalize every bbox {x, y, w, h} to [0, 1] relative to the full image (x+w <= 1, y+h <= 1, w > 0, h > 0).",
        "- Every child bbox must lie inside its parent bbox; sibling boxes must not significantly overlap.",
        "- Assign short, unique string IDs (e.g., 'root', 'hdr', 'nav', 'hero_img', 'card1').",
        "- Set 'label' to the exact handwritten text if legible, else null (do not invent long copy for wavy placeholder lines).",
        "",
        f"Functional tags (set 'functional_tag' to the best fit): {tags_csv}",
        "",
        "Sketching conventions:",
        conventions_lines,
    ]

    if aspect_ratio is not None:
        sections.extend(["", f"Image aspect ratio (width/height): {aspect_ratio:.4f}"])

    if include_few_shot:
        sections.extend(["", "Annotated JSON examples:"])
        for idx, example in enumerate(FEW_SHOT_EXAMPLES, start=1):
            example_json = json.dumps(example["output"], separators=(",", ":"))
            sections.append(
                f"Example {idx} ({example['name']} — {example['description']}):\n{example_json}"
            )

    if error_report is not None:
        report_json = json.dumps(error_report, indent=2)
        sections.extend(
            [
                "",
                "Previous output failed validation. Fix ALL of the following violations and return the complete corrected JSON:",
                report_json,
            ]
        )

    sections.extend(["", "Return ONLY the JSON object {\"elements\": [...]}. No markdown fences, no commentary."])
    return "\n".join(sections)
