"""``apply_a11y``: layout DOM tree → accessible DOM tree (F-060 – F-067). Pure and deterministic."""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass
from typing import Any

from lxml import etree

from wireframe_to_code.a11y import palette as pal
from wireframe_to_code.a11y.rules import (
    DECORATIVE_TAGS,
    INPUT_TYPE_BY_TAG,
    LANDMARK_TYPES,
    LINK_TAGS,
    RULES,
    SUBMIT_TAGS,
)
from wireframe_to_code.config import A11yConfig, AppConfig
from wireframe_to_code.ir.vocabulary import ElementType

_SIZING_RE = re.compile(r"^(?:md:)?(?:w-|flex-1$)|^self-")
_GAP_RE = re.compile(r"^gap-\d+$")


@dataclass
class _Info:
    id: str
    node: etree._Element
    type: ElementType
    parent: str | None
    idx: int
    center: tuple[float, float]
    label: str
    tag: str


def field_id(ir_id: str) -> str:
    """DOM id of an input derived from its IR id."""
    return "in-" + re.sub(r"[^A-Za-z0-9_-]", "_", ir_id)


def _add_classes(node: etree._Element, *classes: str) -> None:
    cur = node.get("class", "").split()
    for c in classes:
        if c and c not in cur:
            cur.append(c)
    node.set("class", " ".join(cur))


class _Pass:
    def __init__(self, tree: etree._Element, cfg: A11yConfig) -> None:
        self.tree = tree
        self.cfg = cfg
        self.info: dict[str, _Info] = {}
        self.issues: list[dict[str, str]] = []
        self.heading_level: dict[str, int] = {}
        self.input_label: dict[str, str] = {}  # input id → label id
        self.label_input: dict[str, str] = {}  # label id → input id
        self.nav_count = 0

    def issue(self, element: str, rule: str, detail: str) -> None:
        self.issues.append({"element": element, "rule": rule, "detail": detail})

    # ---- preparation --------------------------------------------------------------------------
    def prepare(self) -> None:
        for node in self.tree.iter():
            ir_id = node.get("data-ir-id")
            if ir_id is None:
                continue
            parent = None
            anc = node.getparent()
            while anc is not None:
                if anc.get("data-ir-id") is not None:
                    parent = anc.get("data-ir-id")
                    break
                anc = anc.getparent()
            x, y, w, h = (float(v) for v in node.get("data-bbox", "0,0,0,0").split(","))
            self.info[ir_id] = _Info(
                ir_id,
                node,
                ElementType(node.get("data-ir-type")),
                parent,
                len(self.info),
                (x + w / 2, y + h / 2),
                node.get("data-label", ""),
                node.get("data-tag", ""),
            )
        self._bind_labels()
        self._assign_heading_levels()

    def _of_type(self, t: ElementType) -> list[_Info]:
        return [i for i in self.info.values() if i.type == t]

    @staticmethod
    def _dist(a: _Info, b: _Info) -> float:
        return math.hypot(a.center[0] - b.center[0], a.center[1] - b.center[1])

    def _bind_labels(self) -> None:
        """F-064: closest preceding label in the same IR parent, else nearest by bbox distance."""
        labels = self._of_type(ElementType.LABEL)
        for inp in self._of_type(ElementType.INPUT):
            cands = [lb for lb in labels if lb.parent == inp.parent and lb.id not in self.label_input]
            if not cands:
                continue
            before = [lb for lb in cands if lb.idx < inp.idx]
            # Among preceding labels take the closest one (DOM order interleaves columns); else closest overall.
            pick = min(before or cands, key=lambda lb: (self._dist(lb, inp), lb.idx))
            self.input_label[inp.id] = pick.id
            self.label_input[pick.id] = inp.id

    def _assign_heading_levels(self) -> None:
        """F-062: first heading is h1; later ones nest by IR containment, never skipping a level."""
        prev: int | None = None
        earlier: list[_Info] = []
        for h in self._of_type(ElementType.HEADING):
            if prev is None:
                level = 1
            else:
                chain: list[str | None] = []
                cur: str | None = h.parent
                while cur is not None:
                    chain.append(cur)
                    cur = self.info[cur].parent
                best: _Info | None = None
                best_pos = len(chain)
                for e in earlier:
                    if e.parent in chain and chain.index(e.parent) <= best_pos:  # type: ignore[arg-type]
                        best, best_pos = e, chain.index(e.parent)  # type: ignore[arg-type]
                if best is None:
                    level = 2
                elif best.parent == h.parent:
                    level = max(self.heading_level[best.id], 2)
                else:
                    level = self.heading_level[best.id] + 1
                level = max(2, min(level, prev + 1, 6))
            self.heading_level[h.id] = level
            prev = level
            earlier.append(h)

    # ---- transformation -----------------------------------------------------------------------
    def run(self) -> None:
        self.walk(self.tree, pal.PAGE)
        self.restructure_root()

    def walk(self, node: etree._Element, surface: pal.Surface) -> None:
        ir_id = node.get("data-ir-id")
        if ir_id is not None:
            info = self.info[ir_id]
            surface = self.apply(node, info, surface)
        for child in list(node):
            self.walk(child, surface)
        if ir_id is not None and self.info[ir_id].type == ElementType.LIST:
            self.listify(node)

    def name(self, info: _Info) -> str:
        text = info.label.strip()
        if text:
            return text
        fallback = info.tag.replace("_", " ").strip() or info.id.replace("_", " ")
        self.issue(info.id, "F-066", f"no label text; fallback accessible name {fallback!r}")
        return fallback[:1].upper() + fallback[1:]

    def apply(self, node: etree._Element, info: _Info, surface: pal.Surface) -> pal.Surface:
        rule = RULES[info.type]
        role = rule.role
        node.tag = rule.tag
        if role == "root":
            _add_classes(node, pal.PAGE.bg, pal.PAGE.fg)
            return pal.PAGE
        if role == "landmark":
            if (
                self.cfg.dark_landmarks
                and not self.cfg.high_contrast_mode
                and info.type in (ElementType.HEADER, ElementType.FOOTER)
            ):
                _add_classes(node, pal.DARK.bg, pal.DARK.fg)
                surface = pal.DARK
            if info.type == ElementType.NAV:
                self.nav_count += 1
                node.set("aria-label", "Navigation" if self.nav_count == 1 else f"Navigation {self.nav_count}")
                self.nav_items(node, info, surface)
            return surface
        if role == "heading":
            node.tag = f"h{self.heading_level[info.id]}"
            _add_classes(node, surface.fg)
        elif role == "text":
            _add_classes(node, surface.fg if self.cfg.high_contrast_mode else surface.muted)
        elif role == "label":
            target = self.label_input.get(info.id)
            if target is not None:
                node.tag = "label"
                node.set("for", field_id(target))
            _add_classes(node, surface.fg)
        elif role == "control":
            self.control(node, info, surface)
        elif role == "input":
            self.input(node, info)
        elif role == "media":
            self.media(node, info)
        elif role == "card":
            _add_classes(node, pal.CARD.bg, pal.CARD.fg, "border", pal.CARD.border or "")
            return pal.CARD
        return surface

    def nav_items(self, node: etree._Element, info: _Info, surface: pal.Surface) -> None:
        if len(node):
            return
        items = [s.strip() for s in re.split(r"[|\n]", info.label) if s.strip()]
        if not items:
            return
        ul = etree.SubElement(node, "ul", {"class": "flex flex-wrap gap-4"})
        for item in items:
            li = etree.SubElement(ul, "li")
            a = etree.SubElement(li, "a", {"href": "#", "aria-label": item, "data-label": item})
            _add_classes(a, surface.link, *pal.LINK_EXTRA)

    def control(self, node: etree._Element, info: _Info, surface: pal.Surface) -> None:
        name = self.name(info)
        node.set("aria-label", name)
        if info.tag in LINK_TAGS:
            node.tag = "a"
            node.set("href", "#")
            _add_classes(node, surface.link, *pal.LINK_EXTRA)
        else:
            node.tag = "button"
            node.set("type", "submit" if info.tag in SUBMIT_TAGS else "button")
            _add_classes(node, *pal.PRIMARY_BUTTON)

    def input(self, node: etree._Element, info: _Info) -> None:
        node.set("id", field_id(info.id))
        node.set("type", next((t for k, t in INPUT_TYPE_BY_TAG.items() if k in info.tag), "text"))
        _add_classes(node, *pal.INPUT[:2], "border", pal.INPUT[2])
        if info.id not in self.input_label:
            node.set("aria-label", self.name(info))
            self.issue(info.id, "F-064", "no bound label; aria-label fallback used")

    def media(self, node: etree._Element, info: _Info) -> None:
        _add_classes(node, pal.CARD.bg, "border", pal.CARD.border or "")
        if len(node):  # container-like image: keep a div, no alt attribute applies
            node.tag = "div"
            return
        if info.tag in DECORATIVE_TAGS:
            alt = ""
        elif info.label.strip():
            alt = info.label.strip()
        else:
            near = [
                lb
                for lb in self._of_type(ElementType.LABEL)
                if lb.parent == info.parent and lb.id not in self.label_input and lb.label.strip()
            ]
            alt = min(near, key=lambda lb: (self._dist(lb, info), lb.idx)).label.strip() if near else ""
        node.set("alt", alt)

    def listify(self, node: etree._Element) -> None:
        """A ``ul`` may only contain ``li``: containers become ``li``, leaves are wrapped in one."""
        for child in list(node):
            if child.tag == "div":
                child.tag = "li"
                continue
            if child.tag == "li":
                continue
            classes = child.get("class", "").split()
            sizing = [c for c in classes if _SIZING_RE.match(c)]
            rest = [c for c in classes if c not in sizing]
            li = etree.Element("li", {"data-synthetic": "true"})
            _add_classes(li, "flex", "flex-col", *sizing)
            child.set("class", " ".join([*rest, "w-full"]))
            node.replace(child, li)
            li.append(child)

    # ---- landmarks (F-061) --------------------------------------------------------------------
    def _landmark_only(self, node: etree._Element) -> bool:
        t = node.get("data-ir-type")
        if t is not None:
            return t in LANDMARK_TYPES
        kids = list(node)
        return bool(kids) and all(self._landmark_only(k) for k in kids)

    def restructure_root(self) -> None:
        """Top-level header/nav/footer stay outside ``main``; remaining content is wrapped in it."""
        root = self.tree
        kids = list(root)
        flags = [self._landmark_only(k) for k in kids]
        if not kids or not any(flags):
            root.tag = "main"
            return
        if all(flags):
            return
        first = flags.index(False)
        last = len(flags) - 1 - flags[::-1].index(False)
        main = etree.Element("main", {"data-synthetic": "true", "data-a11y": "main"})
        if root.get("data-layout") == "stack":
            gap = [c for c in root.get("class", "").split() if _GAP_RE.match(c)]
            _add_classes(main, "flex", "flex-col", "w-full", *gap)
            main.set("data-layout", "stack")
        else:
            _add_classes(main, "contents")
        root.insert(first, main)
        for k in kids[first : last + 1]:
            main.append(k)


def apply_a11y_report(
    root: etree._Element, config: AppConfig | None = None
) -> tuple[etree._Element, list[dict[str, str]]]:
    """Return (accessible tree copy, issues). The input tree is never mutated."""
    cfg = (config or AppConfig()).a11y
    tree = copy.deepcopy(root)
    p = _Pass(tree, cfg)
    p.prepare()
    p.run()
    return tree, p.issues


def apply_a11y(root: etree._Element, config: AppConfig | None = None) -> etree._Element:
    """``apply_a11y(DOM tree) → DOM tree`` (P3 deliverable)."""
    return apply_a11y_report(root, config)[0]


def summarize(root: etree._Element, issues: list[dict[str, str]]) -> dict[str, Any]:
    return {
        "a11y_issues": issues,
        "heading_count": sum(1 for n in root.iter() if re.fullmatch(r"h[1-6]", str(n.tag))),
        "landmarks": sorted({str(n.tag) for n in root.iter() if n.tag in ("header", "nav", "main", "footer")}),
    }
