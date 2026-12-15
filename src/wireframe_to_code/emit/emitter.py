"""Template-based React/TypeScript emitter: accessible DOM tree → ``.tsx`` (F-070 – F-074, F-076).

All user-visible strings (visible text, ``alt``, ``aria-label``) are lifted into a typed ``Props`` interface and a
``defaultProps`` object. Runs of identical sibling cards / list items become one sub-component rendered with
``.map()`` over a typed array. The output is deterministic: every ordering follows tree order.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from lxml import etree

from wireframe_to_code.config import AppConfig
from wireframe_to_code.emit.classes import sort_classes
from wireframe_to_code.pipeline.contracts import AccessibleDOM

COMPONENT_NAME = "GeneratedWireframe"

TEXT_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6", "p", "label", "button", "a"})
VOID_TAGS = frozenset({"input", "img"})
DROP_ATTRS = frozenset(
    {"data-bbox", "data-label", "data-tag", "data-layout", "data-synthetic", "data-a11y", "data-ir-type"}
)
ATTR_RENAME = {"class": "className", "for": "htmlFor"}
ATTR_ORDER = ("data-ir-id", "id", "htmlFor", "type", "href", "role", "src", "alt", "aria-label")
# Neutral wireframe-style placeholder (slate-50 fill, slate-300 cross) used as default ``src`` of every image.
PLACEHOLDER_SRC = (
    "data:image/svg+xml,"
    "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 160 90' preserveAspectRatio='none'%3E"
    "%3Crect width='160' height='90' fill='%23f8fafc'/%3E"
    "%3Cpath d='M0 0L160 90M160 0L0 90' stroke='%23cbd5e1' stroke-width='1' fill='none' "
    "vector-effect='non-scaling-stroke'/%3E%3C/svg%3E"
)
_SAFE_LITERAL = re.compile(r"^[A-Za-z0-9 _:/#.,\-]*$")


def _lit(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _camel(text: str) -> str:
    parts = [p for p in re.split(r"[^A-Za-z0-9]+", text) if p]
    out = parts[0][:1].lower() + parts[0][1:] if parts else "x"
    out += "".join(p[:1].upper() + p[1:] for p in parts[1:])
    return out if not out[0].isdigit() else "n" + out


def _upper_first(text: str) -> str:
    return text[:1].upper() + text[1:]


def _owner_id(node: etree._Element) -> str:
    cur: etree._Element | None = node
    while cur is not None:
        if cur.get("data-ir-id"):
            return cur.get("data-ir-id", "")
        cur = cur.getparent()
    return "root"


def _retained_aria(node: etree._Element) -> str | None:
    """``aria-label`` unless it only repeats the visible text."""
    aria = node.get("aria-label")
    if aria is None:
        return None
    if node.tag in TEXT_TAGS and aria == node.get("data-label", "").strip() and aria:
        return None
    return aria


def _has_text(node: etree._Element) -> bool:
    return node.tag in TEXT_TAGS and bool(node.get("data-label", "").strip())


# ---- slot allocation -----------------------------------------------------------------------------
class _RootCtx:
    """Top-level context: strings become named ``Props`` entries read as ``p.<key>``."""

    SUFFIX = {"text": "Text", "alt": "Alt", "aria": "AriaLabel"}

    def __init__(self) -> None:
        self.props: dict[str, Any] = {}
        self._parts: dict[etree._Element, str] = {}
        self._part_counts: dict[str, int] = {}

    def _unique(self, key: str) -> str:
        if key not in self.props:
            return key
        n = 2
        while f"{key}{n}" in self.props:
            n += 1
        return f"{key}{n}"

    def _part(self, node: etree._Element, owner: str) -> str:
        if node.get("data-ir-id"):
            return ""
        if node not in self._parts:
            self._part_counts[owner] = self._part_counts.get(owner, 0) + 1
            self._parts[node] = f"Item{self._part_counts[owner] - 1}"
        return self._parts[node]

    def slot(self, kind: str, value: str, node: etree._Element) -> str:
        owner = _owner_id(node)
        key = self._unique(_camel(owner) + self._part(node, owner) + self.SUFFIX[kind])
        self.props[key] = value
        return f"p.{key}"

    def ir_id(self, ir_id: str) -> str | None:
        return None  # literal

    def dom_id(self, value: str) -> str | None:
        return None  # literal


class _ItemCtx:
    """Context for one instance of a repeated sub-tree: strings become fields of ``item``."""

    def __init__(self, key: str, ir_ids: list[str]) -> None:
        # ``id`` is the React key: the member's own IR id, or a positional key when it has none.
        self.fields: dict[str, str] = {"id": key}
        self._counts: dict[str, int] = {}
        self._dom_ids: dict[str, str] = {}
        self._ord: dict[str, int] = {}
        for i, ir in enumerate(ir_ids):
            if i == 0 and ir == key:
                self._ord[ir] = 0
                continue
            idx = len(self.fields)
            self.fields[f"id{idx}"] = ir
            self._ord[ir] = idx

    def slot(self, kind: str, value: str, node: etree._Element) -> str:
        n = self._counts.get(kind, 0)
        self._counts[kind] = n + 1
        name = f"{kind}{n}"
        self.fields[name] = value
        return f"item.{name}"

    def ir_id(self, ir_id: str) -> str | None:
        i = self._ord[ir_id]
        return "item.id" if i == 0 else f"item.id{i}"

    def dom_id(self, value: str) -> str | None:
        if value not in self._dom_ids:
            name = f"domId{len(self._dom_ids)}"
            self._dom_ids[value] = name
            self.fields[name] = value
        return f"item.{self._dom_ids[value]}"


_Ctx = _RootCtx | _ItemCtx


@dataclass
class _Component:
    name: str
    jsx: list[str]
    fields: list[str]


@dataclass
class _Array:
    key: str
    component: _Component
    items: list[dict[str, str]] = field(default_factory=list)


class _Emitter:
    def __init__(self, root: etree._Element) -> None:
        self.root = root
        self.ctx = _RootCtx()
        self.components: dict[tuple[Any, ...], _Component] = {}
        self.arrays: list[_Array] = []
        self._sigs: dict[etree._Element, tuple[Any, ...]] = {}
        self.uses_placeholder = False

    # ---- signatures (identity of repeated structure, ignoring ids and text) -------------------
    def sig(self, node: etree._Element) -> tuple[Any, ...]:
        if node in self._sigs:
            return self._sigs[node]
        static = tuple(
            sorted(
                (k, v)
                for k, v in node.attrib.items()
                if k not in DROP_ATTRS and k not in ("data-ir-id", "id", "for", "aria-label", "alt", "class")
            )
        )
        flags = (
            _has_text(node),
            "alt-set" if node.get("alt") else ("alt-empty" if node.get("alt") is not None else ""),
            _retained_aria(node) is not None,
            node.get("id") is not None,
            node.get("for") is not None,
            node.get("data-ir-id") is not None,
        )
        result = (
            node.tag,
            node.get("data-ir-type"),
            tuple(sort_classes(node.get("class", "").split())),
            static,
            flags,
            tuple(self.sig(c) for c in node),
        )
        self._sigs[node] = result
        return result

    @staticmethod
    def _candidate(node: etree._Element) -> bool:
        return node.get("data-ir-type") == "card" or node.tag == "li"

    def _run_at(self, kids: list[etree._Element], i: int) -> list[etree._Element]:
        if not self._candidate(kids[i]):
            return []
        s = self.sig(kids[i])
        j = i + 1
        while j < len(kids) and self._candidate(kids[j]) and self.sig(kids[j]) == s:
            j += 1
        return kids[i:j] if j - i >= 2 else []

    # ---- rendering ---------------------------------------------------------------------------
    def attrs(self, node: etree._Element, ctx: _Ctx) -> list[str]:
        items: dict[str, str] = {}  # name → rendered ``name=...``

        def put(name: str, value: str, expr: str | None) -> None:
            if expr is not None:
                items[name] = f"{name}={{{expr}}}"
            elif _SAFE_LITERAL.match(value):
                items[name] = f'{name}="{value}"'
            else:
                items[name] = f"{name}={{{_lit(value)}}}"

        for key, value in node.attrib.items():
            if key in DROP_ATTRS or key in ("aria-label", "alt"):
                continue
            name = ATTR_RENAME.get(key, key)
            if key == "class":
                classes = sort_classes(value.split())
                if classes:
                    put(name, " ".join(classes), None)
            elif key == "data-ir-id":
                put(name, value, ctx.ir_id(value))
            elif key in ("id", "for"):
                put(name, value, ctx.dom_id(value))
            else:
                put(name, value, None)
        if node.tag == "img":
            self.uses_placeholder = True
            put("src", "", "PLACEHOLDER_SRC")
        alt = node.get("alt")
        if alt is not None:
            if alt == "":
                put("alt", "", None)
            else:
                put("alt", alt, ctx.slot("alt", alt, node))
        aria = _retained_aria(node)
        if aria is not None:
            put("aria-label", aria, ctx.slot("aria", aria, node))
        rank = {n: i for i, n in enumerate(ATTR_ORDER)}
        names = sorted((n for n in items if n != "className"), key=lambda n: (rank.get(n, len(rank)), n))
        if "className" in items:
            names.append("className")
        return [items[n] for n in names]

    def render_node(self, node: etree._Element, ctx: _Ctx, indent: int, groups: bool) -> list[str]:
        pad = "  " * indent
        tag = str(node.tag)
        head = "".join([f"<{tag}", *(" " + a for a in self.attrs(node, ctx))])
        if tag in VOID_TAGS:
            return [f"{pad}{head} />"]
        text = ctx.slot("text", node.get("data-label", "").strip(), node) if _has_text(node) else None
        kids = list(node)
        if not kids and text is None:
            return [f"{pad}{head} />"]
        lines = [f"{pad}{head}>"]
        if text is not None:
            lines.append(f"{pad}  {{{text}}}")
        lines += self.render_children(node, ctx, indent + 1, groups)
        lines.append(f"{pad}</{tag}>")
        return lines

    def render_children(self, node: etree._Element, ctx: _Ctx, indent: int, groups: bool) -> list[str]:
        kids = list(node)
        lines: list[str] = []
        i = 0
        while i < len(kids):
            run = self._run_at(kids, i) if groups else []
            if run:
                lines += self.render_run(run, indent)
                i += len(run)
            else:
                lines += self.render_node(kids[i], ctx, indent, groups)
                i += 1
        return lines

    def _component_name(self, node: etree._Element) -> str:
        base = "Card" if node.get("data-ir-type") == "card" else "ListItem" if node.tag == "li" else "Group"
        existing = {c.name for c in self.components.values()}
        name, n = base, 2
        while name in existing:
            name, n = f"{base}{n}", n + 1
        return name

    def render_run(self, run: list[etree._Element], indent: int) -> list[str]:
        sig = self.sig(run[0])
        instances: list[tuple[list[str], dict[str, str]]] = []
        for pos, member in enumerate(run):
            ir_ids = [n.get("data-ir-id", "") for n in member.iter() if n.get("data-ir-id")]
            ictx = _ItemCtx(member.get("data-ir-id") or f"item-{pos}", ir_ids)
            jsx = self.render_node(member, ictx, 2, groups=False)
            instances.append((jsx, ictx.fields))
        comp = self.components.get(sig)
        if comp is None:
            comp = _Component(self._component_name(run[0]), instances[0][0], list(instances[0][1]))
            self.components[sig] = comp
        key = self.ctx._unique(_camel(comp.name) + "Items")
        arr = _Array(key, comp, [fields for _, fields in instances])
        self.ctx.props[key] = arr  # placeholder keeps key unique and order stable
        self.arrays.append(arr)
        pad = "  " * indent
        return [
            f"{pad}{{p.{key}.map((item) => (",
            f"{pad}  <{comp.name} key={{item.id}} item={{item}} />",
            f"{pad}))}}",
        ]

    # ---- file assembly -----------------------------------------------------------------------
    def build(self) -> str:
        body = self.render_node(self.root, self.ctx, 2, groups=True)
        out: list[str] = ["// Generated by wireframe_to_code. Do not edit by hand.", ""]
        if self.uses_placeholder:
            out += [f"const PLACEHOLDER_SRC = {_lit(PLACEHOLDER_SRC)};", ""]
        for comp in self.components.values():
            out.append(f"export interface {comp.name}Data {{")
            out += [f"  {f}: string;" for f in comp.fields]
            out += ["}", ""]
        out.append("export interface Props {")
        for key, val in self.ctx.props.items():
            out.append(f"  {key}: {val.component.name}Data[];" if isinstance(val, _Array) else f"  {key}: string;")
        out += ["}", "", "export const defaultProps: Props = {"]
        for key, val in self.ctx.props.items():
            if isinstance(val, _Array):
                out.append(f"  {key}: [")
                for item in val.items:
                    fields = ", ".join(f"{k}: {_lit(v)}" for k, v in item.items())
                    out.append(f"    {{ {fields} }},")
                out.append("  ],")
            else:
                out.append(f"  {key}: {_lit(val)},")
        out += ["};", ""]
        for comp in self.components.values():
            out.append(f"function {comp.name}({{ item }}: {{ item: {comp.name}Data }}) {{")
            out.append("  return (")
            out += comp.jsx
            out += ["  );", "}", ""]
        out.append(f"export default function {COMPONENT_NAME}(props: Partial<Props> = {{}}) {{")
        out.append("  const p: Props = { ...defaultProps, ...props };")
        out.append("  return (")
        out += body
        out += ["  );", "}", ""]
        return "\n".join(out)


def emit(dom: etree._Element | AccessibleDOM | str, config: AppConfig | None = None) -> str:
    """``emit(DOM tree) → .tsx`` (P4 deliverable). Pure and deterministic; formatting is a separate step."""
    if isinstance(dom, AccessibleDOM):
        dom = dom.xml_tree
    root = etree.fromstring(dom) if isinstance(dom, str) else dom
    return _Emitter(root).build()
