"""Pipeline stage adapter for the real IR validator (wired as default in P8)."""

from __future__ import annotations

from wireframe_to_code.config import AppConfig
from wireframe_to_code.ir.validate import ErrorReport, validate_ir
from wireframe_to_code.pipeline.contracts import CandidateIR, IRValidationResult


class SchemaIRValidatorStage:
    """Implements ``IRValidatorStage`` using ``validate_ir``."""

    def run(self, candidate: CandidateIR, config: AppConfig) -> IRValidationResult:
        result = validate_ir(candidate.data, config.ir_validation)
        if isinstance(result, ErrorReport):
            return IRValidationResult(valid=False, ir=None, error_report=result.model_dump(mode="json"))
        return IRValidationResult(valid=True, ir=result.model_dump(mode="json"), error_report=None)
