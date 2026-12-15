"""Single source of truth for the closed IR element vocabulary (Q#1, F-042)."""

from __future__ import annotations

from enum import Enum


class ElementType(str, Enum):
    """Closed 12-type element vocabulary. ``page`` is reserved for the root."""

    PAGE = "page"
    HEADER = "header"
    NAV = "nav"
    FOOTER = "footer"
    HEADING = "heading"
    TEXT = "text"
    LABEL = "label"
    BUTTON = "button"
    INPUT = "input"
    IMAGE = "image"
    CARD = "card"
    LIST = "list"


ROOT_TYPE: ElementType = ElementType.PAGE
ELEMENT_TYPES: tuple[str, ...] = tuple(t.value for t in ElementType)

# Canonical functional tags (F-024), aligned with a11y/rules.py (F-060).
FUNCTIONAL_TAGS: tuple[str, ...] = (
    "page_root",
    "branding",
    "navigation",
    "link",
    "page_title",
    "section_heading",
    "body_copy",
    "input_label",
    "primary_action",
    "secondary_action",
    "form_submit",
    "text_input",
    "email",
    "password",
    "search",
    "phone",
    "url",
    "hero_media",
    "content_image",
    "decorative",
    "content_card",
    "item_list",
    "footer_info",
)
