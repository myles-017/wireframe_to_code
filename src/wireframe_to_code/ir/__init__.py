"""Intermediate representation: vocabulary, models, tree helpers and validation (P1)."""

from wireframe_to_code.ir.models import IR, BBox, Element
from wireframe_to_code.ir.tree import children_map, get_root, iter_depth_first, to_nested, tree_depth
from wireframe_to_code.ir.validate import ErrorReport, Rule, Violation, validate_ir
from wireframe_to_code.ir.vocabulary import ELEMENT_TYPES, ROOT_TYPE, ElementType

__all__ = [
    "BBox",
    "ELEMENT_TYPES",
    "Element",
    "ElementType",
    "ErrorReport",
    "IR",
    "ROOT_TYPE",
    "Rule",
    "Violation",
    "children_map",
    "get_root",
    "iter_depth_first",
    "to_nested",
    "tree_depth",
    "validate_ir",
]
