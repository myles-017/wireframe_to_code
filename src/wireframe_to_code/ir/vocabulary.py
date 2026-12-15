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
