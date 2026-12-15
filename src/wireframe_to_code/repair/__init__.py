"""P10 diagnosis, IR-level repair, and 3-condition acceptance gate (F-090 – F-096)."""

from wireframe_to_code.repair.deterministic import DeterministicFixResult, apply_deterministic_fixes
from wireframe_to_code.repair.diagnosis import (
    AXE_RULE_CAUSE_TABLE,
    DETERMINISTIC_CAUSES,
    DefectCause,
    DiagnosedDefect,
    DiagnosisReport,
    diagnose,
)
from wireframe_to_code.repair.gate import (
    GateDecision,
    compute_unaffected_dom_similarity,
    evaluate_acceptance_gate,
)
from wireframe_to_code.repair.models import (
    IRPatch,
    IRPatchOp,
    PatchApplyError,
    PatchApplyResult,
    PatchBBox,
    PatchParseError,
    apply_ir_patch,
    ir_patch_response_schema,
    parse_ir_patch,
)
from wireframe_to_code.repair.prompt import build_repair_prompt
from wireframe_to_code.repair.stage import BoundedRepairStage

__all__ = [
    "AXE_RULE_CAUSE_TABLE",
    "BoundedRepairStage",
    "DETERMINISTIC_CAUSES",
    "DefectCause",
    "DeterministicFixResult",
    "DiagnosedDefect",
    "DiagnosisReport",
    "GateDecision",
    "IRPatch",
    "IRPatchOp",
    "PatchApplyError",
    "PatchApplyResult",
    "PatchBBox",
    "PatchParseError",
    "apply_deterministic_fixes",
    "apply_ir_patch",
    "build_repair_prompt",
    "compute_unaffected_dom_similarity",
    "diagnose",
    "evaluate_acceptance_gate",
    "ir_patch_response_schema",
    "parse_ir_patch",
]
