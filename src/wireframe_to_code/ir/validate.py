"""IR validation: schema + structural + geometric rules with a JSON error report (F-042–F-046)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from wireframe_to_code.config import IRValidationConfig
from wireframe_to_code.ir.models import IR, Element
from wireframe_to_code.ir.vocabulary import ELEMENT_TYPES, ROOT_TYPE


class Rule(str, Enum):
    """Machine-readable rule identifiers used in error reports."""

    SCHEMA_JSON = "schema.json"
    SCHEMA_ENUM = "schema.enum"
    SCHEMA_COORDINATE_RANGE = "schema.coordinate_range"
    SCHEMA_INVALID = "schema.invalid"
    UNIQUE_ID = "unique_id"
    PARENT_EXISTS = "parent_exists"
    ACYCLIC = "acyclic"
    SINGLE_ROOT = "single_root"
    ROOT_TYPE = "root_type"
    CONTAINMENT = "containment"
    SIBLING_OVERLAP = "sibling_overlap"


class Violation(BaseModel):
    rule: Rule
    element_ids: list[str] = Field(default_factory=list)
    message: str
    detail: dict[str, Any] = Field(default_factory=dict)


class ErrorReport(BaseModel):
    """Machine-readable list of every violated constraint (F-046)."""

    valid: Literal[False] = False
    violations: list[Violation]

    @property
    def rules(self) -> set[str]:
        return {v.rule.value for v in self.violations}

    def to_json(self, **kwargs: Any) -> str:
        return self.model_dump_json(**kwargs)


# --------------------------------------------------------------------------- schema


def _schema_violations(err: ValidationError, raw: Any) -> list[Violation]:
    raw_elements = raw.get("elements") if isinstance(raw, Mapping) else None
    out: list[Violation] = []
    for e in err.errors(include_url=False):
        loc = tuple(e.get("loc", ()))
        element_ids: list[str] = []
        if len(loc) >= 2 and loc[0] == "elements" and isinstance(loc[1], int):
            idx = loc[1]
            if isinstance(raw_elements, list) and idx < len(raw_elements):
                item = raw_elements[idx]
                if isinstance(item, Mapping) and isinstance(item.get("id"), str):
                    element_ids = [item["id"]]
                else:
                    element_ids = [f"#{idx}"]
        if "bbox" in loc:
            rule = Rule.SCHEMA_COORDINATE_RANGE
        elif e.get("type") == "enum":
            rule = Rule.SCHEMA_ENUM
        else:
            rule = Rule.SCHEMA_INVALID
        detail: dict[str, Any] = {
            "loc": [str(p) for p in loc],
            "error_type": e.get("type"),
        }
        if rule is Rule.SCHEMA_ENUM:
            detail["allowed"] = list(ELEMENT_TYPES)
            detail["input"] = e.get("input")
        out.append(Violation(rule=rule, element_ids=element_ids, message=e.get("msg", ""), detail=detail))
    return out


# --------------------------------------------------------------------------- structure


def _structure_violations(ir: IR) -> tuple[list[Violation], set[str]]:
    """Return violations and the set of element ids whose ancestry is sound."""
    out: list[Violation] = []
    seen: dict[str, int] = {}
    for el in ir.elements:
        seen[el.id] = seen.get(el.id, 0) + 1
    for el_id, n in seen.items():
        if n > 1:
            out.append(Violation(rule=Rule.UNIQUE_ID, element_ids=[el_id],
                                 message=f"id '{el_id}' used {n} times", detail={"count": n}))

    by_id = {el.id: el for el in ir.elements}

    roots = [el for el in ir.elements if el.parent_id is None]
    if len(roots) != 1:
        out.append(Violation(rule=Rule.SINGLE_ROOT, element_ids=[r.id for r in roots],
                             message=f"expected exactly one root (parent_id=null), found {len(roots)}",
                             detail={"root_count": len(roots)}))
    for el in ir.elements:
        is_root = el.parent_id is None
        if is_root and el.type is not ROOT_TYPE:
            out.append(Violation(rule=Rule.ROOT_TYPE, element_ids=[el.id],
                                 message=f"root must have type '{ROOT_TYPE.value}', got '{el.type.value}'"))
        elif not is_root and el.type is ROOT_TYPE:
            out.append(Violation(rule=Rule.ROOT_TYPE, element_ids=[el.id],
                                 message=f"type '{ROOT_TYPE.value}' is reserved for the root"))

    for el in ir.elements:
        if el.parent_id is not None and el.parent_id not in by_id:
            out.append(Violation(rule=Rule.PARENT_EXISTS, element_ids=[el.id],
                                 message=f"parent_id '{el.parent_id}' does not exist",
                                 detail={"parent_id": el.parent_id}))

    # Cycle detection: walk each ancestor chain.
    sound: set[str] = set()
    reported_cycles: set[frozenset[str]] = set()
    for el in ir.elements:
        chain: list[str] = []
        cur: Element | None = el
        while cur is not None and cur.id not in chain:
            if cur.id in sound:
                break
            chain.append(cur.id)
            cur = by_id.get(cur.parent_id) if cur.parent_id is not None else None
        if cur is not None and cur.id in chain:
            cycle = chain[chain.index(cur.id):]
            key = frozenset(cycle)
            if key not in reported_cycles:
                reported_cycles.add(key)
                out.append(Violation(rule=Rule.ACYCLIC, element_ids=sorted(cycle),
                                     message="parent_id references form a cycle",
                                     detail={"cycle": cycle}))
        else:
            sound.update(chain)
    return out, sound


# --------------------------------------------------------------------------- geometry


def _containment_violations(ir: IR, tol: float) -> list[Violation]:
    by_id = {el.id: el for el in ir.elements}
    out: list[Violation] = []
    for el in ir.elements:
        parent = by_id.get(el.parent_id) if el.parent_id is not None else None
        if parent is None or parent.id == el.id:
            continue
        c, p = el.bbox, parent.bbox
        overflow = {
            "left": p.x - c.x,
            "top": p.y - c.y,
            "right": c.x2 - p.x2,
            "bottom": c.y2 - p.y2,
        }
        worst = max(overflow.values())
        if worst > tol + 1e-9:
            out.append(Violation(
                rule=Rule.CONTAINMENT, element_ids=[el.id, parent.id],
                message=(f"'{el.id}' extends {worst:.4f} outside parent '{parent.id}' "
                         f"(tolerance {tol})"),
                detail={"child": el.id, "parent": parent.id,
                        "overflow": {k: round(max(v, 0.0), 6) for k, v in overflow.items()},
                        "tolerance": tol},
            ))
    return out


def _sibling_overlap_violations(ir: IR, threshold: float) -> list[Violation]:
    groups: dict[str, list[Element]] = {}
    for el in ir.elements:
        if el.parent_id is not None:
            groups.setdefault(el.parent_id, []).append(el)
    out: list[Violation] = []
    for parent_id, sibs in groups.items():
        for i in range(len(sibs)):
            for j in range(i + 1, len(sibs)):
                a, b = sibs[i], sibs[j]
                inter = a.bbox.intersection_area(b.bbox)
                if inter <= 0.0:
                    continue
                ratio = inter / min(a.bbox.area, b.bbox.area)
                if ratio > threshold + 1e-9:
                    out.append(Violation(
                        rule=Rule.SIBLING_OVERLAP, element_ids=[a.id, b.id],
                        message=(f"siblings '{a.id}' and '{b.id}' overlap {ratio:.3f} "
                                 f"of the smaller box (threshold {threshold})"),
                        detail={"parent": parent_id, "overlap_ratio": round(ratio, 6),
                                "threshold": threshold, "measure": "intersection/min_area"},
                    ))
    return out


# --------------------------------------------------------------------------- entry point


def validate_ir(
    data: str | bytes | Mapping[str, Any] | IR,
    config: IRValidationConfig | None = None,
) -> IR | ErrorReport:
    """Validate a candidate IR. Returns the typed ``IR`` or an ``ErrorReport`` listing all violations."""
    cfg = config or IRValidationConfig()

    raw: Any = data
    if isinstance(data, (str, bytes)):
        try:
            raw = json.loads(data)
        except json.JSONDecodeError as exc:
            return ErrorReport(violations=[Violation(rule=Rule.SCHEMA_JSON, message=str(exc))])

    if isinstance(raw, IR):
        ir = raw
    else:
        try:
            ir = IR.model_validate(raw)
        except ValidationError as exc:
            return ErrorReport(violations=_schema_violations(exc, raw))

    violations, _sound = _structure_violations(ir)
    violations += _containment_violations(ir, cfg.parent_containment_tolerance)
    violations += _sibling_overlap_violations(ir, cfg.sibling_overlap_threshold)
    if violations:
        return ErrorReport(violations=violations)
    return ir
