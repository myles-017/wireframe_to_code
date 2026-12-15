"""Structured ID-keyed IR patch models, recovery parser, and patch applier (F-092, Q#11)."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from wireframe_to_code.grounding.parser import JSONRecoveryError, recover_json
from wireframe_to_code.ir.vocabulary import ELEMENT_TYPES

PatchOpType = Literal["update", "add", "remove"]


class PatchParseError(ValueError):
    """Raised when raw LLM repair output cannot be recovered or validated as an IRPatch."""

    def __init__(
        self,
        message: str,
        *,
        raw_text: str,
        reason: str,
        call_result: Any | None = None,
    ) -> None:
        super().__init__(message)
        self.raw_text = raw_text
        self.reason = reason
        self.call_result = call_result


class PatchApplyError(ValueError):
    """Raised when an IRPatch cannot be applied structurally to the current IR."""


class PatchBBox(BaseModel):
    """Numeric bounding-box payload in an IRPatch; geometric bounds are checked by validate_ir."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x: float
    y: float
    w: float
    h: float

    @model_validator(mode="before")
    @classmethod
    def _accept_sequence(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            if len(value) != 4:
                raise ValueError("bbox sequence must have exactly 4 numbers [x, y, w, h]")
            return dict(zip(("x", "y", "w", "h"), value))
        return value


class IRPatchOp(BaseModel):
    """Single atomic ID-keyed operation on the IR element list (Q#11)."""

    model_config = ConfigDict(extra="forbid")

    op: PatchOpType
    element_id: str = Field(min_length=1)
    type: str | None = None
    bbox: PatchBBox | None = None
    parent_id: str | None = None
    label: str | None = None
    functional_tag: str | None = None


class IRPatch(BaseModel):
    """Minimal structured patch to the Intermediate Representation (F-092, Q#11)."""

    model_config = ConfigDict(extra="forbid")

    operations: list[IRPatchOp] = Field(default_factory=list)


class PatchApplyResult(BaseModel):
    """Patched IR copy together with element-ID provenance for subtree gating."""

    ir: dict[str, Any]
    touched_ids: list[str] = Field(default_factory=list)
    added_ids: list[str] = Field(default_factory=list)
    removed_ids: list[str] = Field(default_factory=list)
    applied_ops: list[str] = Field(default_factory=list)


def ir_patch_response_schema() -> dict[str, Any]:
    """Return a flat, $ref-free JSON schema for IRPatch single-sourced from ELEMENT_TYPES (Q#11)."""
    return {
        "type": "object",
        "properties": {
            "operations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "op": {
                            "type": "string",
                            "enum": ["update", "add", "remove"],
                        },
                        "element_id": {"type": "string"},
                        "type": {
                            "type": "string",
                            "enum": list(ELEMENT_TYPES),
                            "nullable": True,
                        },
                        "bbox": {
                            "type": "object",
                            "nullable": True,
                            "properties": {
                                "x": {"type": "number"},
                                "y": {"type": "number"},
                                "w": {"type": "number"},
                                "h": {"type": "number"},
                            },
                            "required": ["x", "y", "w", "h"],
                        },
                        "parent_id": {"type": "string", "nullable": True},
                        "label": {"type": "string", "nullable": True},
                        "functional_tag": {"type": "string", "nullable": True},
                    },
                    "required": ["op", "element_id"],
                },
            }
        },
        "required": ["operations"],
    }


def parse_ir_patch(raw_text: str) -> IRPatch:
    """Recover JSON from raw LLM text (F-022) and validate it into an IRPatch (F-092)."""
    try:
        recovered = recover_json(raw_text)
    except JSONRecoveryError as exc:
        raise PatchParseError(
            str(exc),
            raw_text=raw_text,
            reason=exc.reason,
        ) from exc

    if isinstance(recovered, list):
        payload: dict[str, Any] = {"operations": recovered}
    elif isinstance(recovered, dict):
        payload = recovered
    else:
        raise PatchParseError(
            f"Expected JSON object or list for IRPatch, got {type(recovered).__name__}.",
            raw_text=raw_text,
            reason="invalid_root_type",
        )

    try:
        return IRPatch.model_validate(payload)
    except ValidationError as exc:
        raise PatchParseError(
            f"Recovered JSON failed IRPatch validation: {exc}",
            raw_text=raw_text,
            reason="patch_schema_invalid",
        ) from exc


def apply_ir_patch(ir: Mapping[str, Any], patch: IRPatch) -> PatchApplyResult:
    """Apply an IRPatch to a deep copy of ``ir``, never mutating ``ir`` in place."""
    if not patch.operations:
        raise PatchApplyError("IRPatch contains zero operations.")

    ir_copy: dict[str, Any] = copy.deepcopy(dict(ir))
    raw_elements = ir_copy.get("elements")
    if not isinstance(raw_elements, Sequence) or isinstance(raw_elements, (str, bytes)):
        raise PatchApplyError("Target IR has no 'elements' list.")

    elements: list[dict[str, Any]] = [dict(el) for el in raw_elements if isinstance(el, Mapping)]
    ir_copy["elements"] = elements

    root_id: str | None = None
    for el in elements:
        if el.get("parent_id") is None:
            root_id = str(el.get("id", "")) or None
            break

    touched: list[str] = []
    added: list[str] = []
    removed: list[str] = []
    applied_ops: list[str] = []

    def _record(bucket: list[str], eid: str) -> None:
        if eid not in bucket:
            bucket.append(eid)

    for op in patch.operations:
        eid = op.element_id
        if op.op == "update":
            target = next((el for el in elements if el.get("id") == eid), None)
            if target is None:
                raise PatchApplyError(f"Cannot update unknown element_id {eid!r}.")
            if op.type is not None:
                target["type"] = op.type
            if op.bbox is not None:
                target["bbox"] = op.bbox.model_dump(mode="json")
            # Ignore None parent_id on update so nullable schema outputs do not detach children into extra roots.
            if op.parent_id is not None and target.get("parent_id") is not None:
                target["parent_id"] = op.parent_id
            if op.label is not None:
                target["label"] = op.label if op.label != "" else None
            if op.functional_tag is not None:
                target["functional_tag"] = op.functional_tag if op.functional_tag != "" else None
            _record(touched, eid)
            applied_ops.append(f"update:{eid}")

        elif op.op == "add":
            if op.type is None or op.bbox is None:
                raise PatchApplyError(
                    f"Operation 'add' for {eid!r} requires both 'type' and 'bbox'."
                )
            parent_id = op.parent_id
            if parent_id is None and op.type != "page":
                parent_id = root_id
            new_el: dict[str, Any] = {
                "id": eid,
                "type": op.type,
                "bbox": op.bbox.model_dump(mode="json"),
                "parent_id": parent_id,
                "label": op.label if op.label not in (None, "") else None,
                "functional_tag": op.functional_tag if op.functional_tag not in (None, "") else None,
                "uncertain": False,
                "ocr_confidence": None,
            }
            elements.append(new_el)
            _record(touched, eid)
            _record(added, eid)
            applied_ops.append(f"add:{eid}")

        elif op.op == "remove":
            idx = next((i for i, el in enumerate(elements) if el.get("id") == eid), None)
            if idx is None:
                raise PatchApplyError(f"Cannot remove unknown element_id {eid!r}.")
            removed_el = elements.pop(idx)
            removed_parent = removed_el.get("parent_id")
            if removed_parent is not None:
                for child in elements:
                    if child.get("parent_id") == eid:
                        child["parent_id"] = removed_parent
            _record(touched, eid)
            _record(removed, eid)
            applied_ops.append(f"remove:{eid}")

    return PatchApplyResult(
        ir=ir_copy,
        touched_ids=touched,
        added_ids=added,
        removed_ids=removed,
        applied_ops=applied_ops,
    )
