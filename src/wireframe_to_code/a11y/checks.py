"""Structural checks for accessible DOM trees (acceptance criteria of F-061 – F-067)."""

from __future__ import annotations

import re

from lxml import etree

from wireframe_to_code.a11y.palette import ALLOWED_COLOUR_CLASSES, is_colour_utility
from wireframe_to_code.a11y.rules import LANDMARK_TAGS, LANDMARK_TYPES

Violation = dict[str, str]
_HEADING_RE = re.compile(r"^h([1-6])$")


def _v(rule: str, element: etree._Element, detail: str) -> Violation:
    return {"rule": rule, "element": element.get("data-ir-id", str(element.tag)), "detail": detail}


def check_landmarks(root: etree._Element) -> list[Violation]:
    out: list[Violation] = []
    mains = [n for n in root.iter("main")]
    if len(mains) > 1:
        out.append(_v("F-061", mains[1], "more than one main"))
    for n in root.iter(*LANDMARK_TAGS):
        if any(a.tag == "main" for a in n.iterancestors()):
            out.append(_v("F-061", n, f"{n.tag} inside main"))
    for n in root.iter():
        t = n.get("data-ir-type")
        if t in LANDMARK_TYPES and n.tag != t:
            out.append(_v("F-061", n, f"{t} element rendered as {n.tag}"))
    content = [
        n
        for n in root.iter()
        if n.get("data-ir-type") not in (None, "page") and not any(a.tag in LANDMARK_TAGS for a in n.iterancestors())
        and n.get("data-ir-type") not in LANDMARK_TYPES
    ]
    if content and len(mains) != 1:
        out.append(_v("F-061", root, f"expected exactly one main, found {len(mains)}"))
    return out


def check_headings(root: etree._Element) -> list[Violation]:
    levels = [(n, int(m.group(1))) for n in root.iter() if (m := _HEADING_RE.match(str(n.tag)))]
    out: list[Violation] = []
    if levels and sum(1 for _, lv in levels if lv == 1) != 1:
        out.append(_v("F-062", levels[0][0], "expected exactly one h1"))
    if levels and levels[0][1] != 1:
        out.append(_v("F-062", levels[0][0], "first heading is not h1"))
    for (_, prev), (n, cur) in zip(levels, levels[1:]):
        if cur > prev + 1:
            out.append(_v("F-062", n, f"heading level skipped (h{prev} → h{cur})"))
    return out


def check_controls(root: etree._Element) -> list[Violation]:
    out: list[Violation] = []
    for n in root.iter():
        t = n.get("data-ir-type")
        if t == "button" and n.tag not in ("button", "a"):
            out.append(_v("F-063", n, f"button rendered as {n.tag}"))
        if n.tag in ("div", "span") and (n.get("onclick") or n.get("role") in ("button", "link")):
            out.append(_v("F-063", n, "clickable non-interactive element"))
        if n.tag in ("button", "a") and not (n.get("aria-label", "").strip() or "".join(n.itertext()).strip()):
            out.append(_v("F-066", n, "unnamed control"))
    return out


def check_inputs(root: etree._Element) -> list[Violation]:
    out: list[Violation] = []
    bound = {n.get("for") for n in root.iter("label") if n.get("for")}
    for n in root.iter("input"):
        iid = n.get("id")
        if not iid:
            out.append(_v("F-064", n, "input without id"))
        elif iid not in bound and not n.get("aria-label", "").strip():
            out.append(_v("F-064", n, "input has neither a bound label nor aria-label"))
    ids = {n.get("id") for n in root.iter("input")}
    for n in root.iter("label"):
        if n.get("for") not in ids:
            out.append(_v("F-064", n, "label for= does not match an input"))
    return out


def check_images(root: etree._Element) -> list[Violation]:
    return [_v("F-065", n, "img without alt attribute") for n in root.iter("img") if n.get("alt") is None]


def check_palette(root: etree._Element) -> list[Violation]:
    """F-067: any colour utility outside the verified palette is a violation."""
    return [
        _v("F-067", n, f"colour class {c!r} not in palette")
        for n in root.iter()
        for c in n.get("class", "").split()
        if is_colour_utility(c) and c not in ALLOWED_COLOUR_CLASSES
    ]


def check_a11y_dom(root: etree._Element) -> list[Violation]:
    """Run every structural check; empty list means the tree satisfies F-061 – F-067."""
    return [
        *check_landmarks(root),
        *check_headings(root),
        *check_controls(root),
        *check_inputs(root),
        *check_images(root),
        *check_palette(root),
    ]
