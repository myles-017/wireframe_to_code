"""Rule table as data: IR element type / functional tag → semantic element and colour role (F-060)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from wireframe_to_code.ir.vocabulary import ElementType

Role = Literal["root", "landmark", "heading", "text", "label", "control", "input", "media", "card", "list"]
Colour = Literal["fg", "muted", "none"]


@dataclass(frozen=True)
class Rule:
    tag: str  # default semantic tag
    role: Role
    colour: Colour = "none"


RULES: dict[ElementType, Rule] = {
    ElementType.PAGE: Rule("div", "root"),  # becomes <main> or wraps a <main> (F-061)
    ElementType.HEADER: Rule("header", "landmark"),
    ElementType.NAV: Rule("nav", "landmark"),
    ElementType.FOOTER: Rule("footer", "landmark"),
    ElementType.HEADING: Rule("h2", "heading", "fg"),  # level assigned by heading order (F-062)
    ElementType.TEXT: Rule("p", "text", "muted"),
    ElementType.LABEL: Rule("p", "label", "fg"),  # <label for> only when bound to an input (F-064)
    ElementType.BUTTON: Rule("button", "control"),
    ElementType.INPUT: Rule("input", "input"),
    ElementType.IMAGE: Rule("img", "media"),
    ElementType.CARD: Rule("div", "card"),
    ElementType.LIST: Rule("ul", "list"),
}

# Functional-tag driven choices.
LINK_TAGS: frozenset[str] = frozenset(
    {"link", "navigation_link", "nav_link", "secondary_action", "learn_more", "tertiary_action"}
)
SUBMIT_TAGS: frozenset[str] = frozenset({"form_submit", "form_submission", "submit", "submit_action"})
DECORATIVE_TAGS: frozenset[str] = frozenset({"decorative", "decoration", "divider", "background"})
INPUT_TYPE_BY_TAG: dict[str, str] = {
    "email": "email",
    "password": "password",
    "search": "search",
    "phone": "tel",
    "tel": "tel",
    "url": "url",
}

LANDMARK_TAGS: frozenset[str] = frozenset({"header", "nav", "footer"})
LANDMARK_TYPES: frozenset[str] = frozenset({"header", "nav", "footer"})
