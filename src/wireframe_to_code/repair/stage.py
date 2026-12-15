"""Bounded diagnosis, deterministic repair, single LLM IR patch, and best-candidate fallback (F-090–F-096)."""

from __future__ import annotations

import copy
from typing import Any

from wireframe_to_code.config import AppConfig
from wireframe_to_code.pipeline.contracts import (
    A11yStage,
    EmittedComponent,
    EmitterStage,
    IRValidatorStage,
    LayoutPlannerStage,
    PreprocessedImage,
    RepairOutcome,
    StageTrace,
    ValidationReport,
    ValidatorStage,
)
from wireframe_to_code.providers.base import (
    ChainExhaustedError,
    PinnedModelUnavailableError,
    ProviderError,
    VisionRequest,
)
from wireframe_to_code.providers.chain import (
    BudgetExceededError,
    CallBudgetTracker,
    ChainCallResult,
    ModelChainClient,
)
from wireframe_to_code.providers.registry import ProviderRegistry
from wireframe_to_code.repair.deterministic import apply_deterministic_fixes
from wireframe_to_code.repair.diagnosis import DiagnosisReport, diagnose
from wireframe_to_code.repair.gate import evaluate_acceptance_gate
from wireframe_to_code.repair.models import (
    PatchApplyError,
    PatchParseError,
    apply_ir_patch,
    ir_patch_response_schema,
    parse_ir_patch,
)
from wireframe_to_code.repair.prompt import build_repair_prompt


def _finalize_residual_issues(
    report: ValidationReport,
    diagnosis: DiagnosisReport,
    repair_notes: list[str],
) -> ValidationReport:
    """Return a copy of ``report`` guaranteed to list residual issues when ``not report.passed`` (F-096)."""
    updated = report.model_copy(deep=True)
    if updated.passed:
        return updated

    issues = list(updated.residual_issues)
    if not issues:
        for defect in diagnosis.defects:
            if defect.summary not in issues:
                issues.append(defect.summary)
    for note in repair_notes:
        if note.startswith(("Repair stopped:", "Patch rejected:", "LLM repair failed:")):
            if note not in issues:
                issues.append(note)
    if not issues:
        issues.append("Validation checks did not pass after bounded repair.")
    updated.residual_issues = issues
    return updated


class BoundedRepairStage:
    """Implements ``RepairStage`` with deterministic-first fixes, <=1 LLM patch, 3-way gate, and fallback."""

    def __init__(
        self,
        *,
        ir_validator: IRValidatorStage | None = None,
        layout_planner: LayoutPlannerStage | None = None,
        a11y: A11yStage | None = None,
        emitter: EmitterStage | None = None,
        validator: ValidatorStage | None = None,
        registry: ProviderRegistry | None = None,
        model_client: ModelChainClient | None = None,
    ) -> None:
        if ir_validator is None:
            from wireframe_to_code.ir.stage import SchemaIRValidatorStage

            ir_validator = SchemaIRValidatorStage()
        if layout_planner is None:
            from wireframe_to_code.layout.stage import LxmlLayoutPlannerStage

            layout_planner = LxmlLayoutPlannerStage()
        if a11y is None:
            from wireframe_to_code.a11y.stage import RuleA11yStage

            a11y = RuleA11yStage()
        if emitter is None:
            from wireframe_to_code.emit.stage import RuleEmitterStage

            emitter = RuleEmitterStage()
        if validator is None:
            from wireframe_to_code.validation.stage import ValidationStage

            validator = ValidationStage()

        self.ir_validator: IRValidatorStage = ir_validator
        self.layout_planner: LayoutPlannerStage = layout_planner
        self.a11y: A11yStage = a11y
        self.emitter: EmitterStage = emitter
        self.validator: ValidatorStage = validator
        self.registry: ProviderRegistry = registry or ProviderRegistry.default()
        self._custom_model_client = model_client

    def _resolve_model_client(self, config: AppConfig) -> ModelChainClient:
        # Q#16: optional quality escalation switches weak_to_strong -> strong_to_weak on repair
        # while respecting pinned_model (F-115).
        chain_cfg = config.provider_chain
        if (
            config.repair.escalate_on_repair
            and chain_cfg.pinned_model is None
            and chain_cfg.direction == "weak_to_strong"
        ):
            escalated = chain_cfg.model_copy(deep=True)
            escalated.direction = "strong_to_weak"
            return ModelChainClient(escalated, registry=self.registry)

        if self._custom_model_client is not None and self._custom_model_client.config == chain_cfg:
            return self._custom_model_client
        return ModelChainClient(chain_cfg, registry=self.registry)

    def _synthesize_component_only(
        self,
        ir: dict[str, Any],
        config: AppConfig,
    ) -> EmittedComponent:
        layout_dom = self.layout_planner.run(ir, config)
        accessible_dom = self.a11y.run(layout_dom, config)
        return self.emitter.run(accessible_dom, ir, config)

    def run(
        self,
        ir: dict[str, Any],
        report: ValidationReport,
        image: PreprocessedImage,
        config: AppConfig,
        *,
        call_budget: CallBudgetTracker | None = None,
        baseline_component: EmittedComponent | None = None,
    ) -> RepairOutcome:
        """Run diagnosis -> deterministic fixes -> <=1 LLM IR patch -> acceptance gate -> best fallback."""
        best_ir: dict[str, Any] = copy.deepcopy(ir)
        best_cfg: AppConfig = config.model_copy(deep=True)
        best_report: ValidationReport = report.model_copy(deep=True)

        if best_report.passed:
            return RepairOutcome(
                repaired=False,
                ir=best_ir,
                validation_report=best_report,
                notes=["Validation already passed; no repair needed."],
            )

        best_component = (
            baseline_component.model_copy(deep=True)
            if baseline_component is not None
            else self._synthesize_component_only(best_ir, best_cfg)
        )

        budget = call_budget if call_budget is not None else CallBudgetTracker(best_cfg.budgets)
        notes: list[str] = []
        gate_decisions: list[dict[str, Any]] = []
        stage_traces: list[StageTrace] = []
        accepted_overrides: dict[str, Any] = {}
        deterministic_applied = False
        llm_patch_applied = False
        llm_call_result: ChainCallResult | None = None

        # Step 1: Diagnose initial ValidationReport (F-090).
        initial_diag = diagnose(best_report, best_ir, best_cfg)
        current_diag = initial_diag

        # Step 2: Zero-LLM deterministic fixes first for known axe rules (F-091).
        if current_diag.has_deterministic_fixes:
            det_res = apply_deterministic_fixes(best_ir, current_diag, best_cfg)
            if det_res.applied:
                cand_cfg = best_cfg.with_overrides(det_res.config_overrides or None)
                det_gate = evaluate_acceptance_gate(
                    baseline_ir=best_ir,
                    baseline_component=best_component,
                    baseline_report=best_report,
                    baseline_config=best_cfg,
                    candidate_ir=det_res.ir,
                    candidate_config=cand_cfg,
                    image=image,
                    affected_ids=det_res.affected_ids,
                    ir_validator=self.ir_validator,
                    layout_planner=self.layout_planner,
                    a11y=self.a11y,
                    emitter=self.emitter,
                    validator=self.validator,
                    label="deterministic_repair",
                )
                stage_traces.extend(det_gate.stage_traces)
                gate_decisions.append(
                    det_gate.model_dump(
                        mode="json",
                        exclude={"ir", "component", "report", "stage_traces"},
                    )
                )
                if det_gate.accepted and det_gate.ir is not None and det_gate.component is not None and det_gate.report is not None:
                    best_ir = det_gate.ir
                    best_cfg = cand_cfg
                    best_component = det_gate.component
                    best_report = det_gate.report
                    accepted_overrides = dict(det_res.config_overrides)
                    deterministic_applied = True
                    notes.append(
                        f"Deterministic fixes accepted ({', '.join(det_res.actions)})."
                    )
                    if best_report.passed:
                        return RepairOutcome(
                            repaired=True,
                            ir=best_ir,
                            call_result=None,
                            notes=notes,
                            component=best_component,
                            validation_report=best_report,
                            config_overrides=accepted_overrides,
                            diagnosis=initial_diag.model_dump(mode="json"),
                            deterministic_applied=True,
                            llm_patch_applied=False,
                            gate_decisions=gate_decisions,
                            stage_traces=stage_traces,
                        )
                    current_diag = diagnose(best_report, best_ir, best_cfg)
                else:
                    notes.append(
                        f"Deterministic candidate rejected ({det_gate.failed_condition}): {det_gate.reason}"
                    )

        # Step 3: At most ONE Vision-LLM IR patch call for remaining defects (F-092).
        if not best_report.passed:
            if not budget.can_consume("repair_patch"):
                notes.append(
                    "Repair stopped: repair_patch semantic LLM budget exhausted (0 calls remaining)."
                )
            else:
                prompt = build_repair_prompt(best_ir, current_diag)
                schema = ir_patch_response_schema() if best_cfg.repair.strict_schema else None
                client = self._resolve_model_client(best_cfg)

                try:
                    llm_call_result = client.call(
                        VisionRequest(
                            prompt=prompt,
                            image_bytes=image.image_bytes,
                            image_mime_type=image.mime_type,
                            json_mode=True,
                            response_schema=schema,
                            temperature=best_cfg.repair.temperature,
                        ),
                        purpose="repair_patch",
                        budget=budget,
                    )
                except PinnedModelUnavailableError:
                    raise
                except (BudgetExceededError, ChainExhaustedError, ProviderError) as exc:
                    notes.append(f"LLM repair failed: {type(exc).__name__}: {exc}")
                    llm_call_result = None

                if llm_call_result is not None:
                    try:
                        patch = parse_ir_patch(llm_call_result.response.text)
                        patch_applied = apply_ir_patch(best_ir, patch)
                    except (PatchParseError, PatchApplyError) as exc:
                        notes.append(f"Patch rejected: malformed or inapplicable IRPatch ({exc}).")
                        gate_decisions.append(
                            {
                                "accepted": False,
                                "label": "llm_patch",
                                "failed_condition": "schema_validation",
                                "reason": str(exc),
                                "schema_valid": False,
                                "score_improved": False,
                                "unaffected_dom_ok": False,
                            }
                        )
                    else:
                        # Determine localized exempt subtrees for Condition (iii):
                        # Only diagnosed elements are exempt; if diagnosis was unlocalized (e.g. global
                        # perception_wrong_element_type), allow at most a single-element update op.
                        if current_diag.localized_element_ids:
                            exempt_ids = list(current_diag.localized_element_ids)
                        elif (
                            len(patch.operations) == 1
                            and patch.operations[0].op == "update"
                        ):
                            exempt_ids = [patch.operations[0].element_id]
                        else:
                            exempt_ids = []

                        llm_gate = evaluate_acceptance_gate(
                            baseline_ir=best_ir,
                            baseline_component=best_component,
                            baseline_report=best_report,
                            baseline_config=best_cfg,
                            candidate_ir=patch_applied.ir,
                            candidate_config=best_cfg,
                            image=image,
                            affected_ids=exempt_ids,
                            ir_validator=self.ir_validator,
                            layout_planner=self.layout_planner,
                            a11y=self.a11y,
                            emitter=self.emitter,
                            validator=self.validator,
                            label="llm_patch",
                        )
                        stage_traces.extend(llm_gate.stage_traces)
                        gate_decisions.append(
                            llm_gate.model_dump(
                                mode="json",
                                exclude={"ir", "component", "report", "stage_traces"},
                            )
                        )
                        if (
                            llm_gate.accepted
                            and llm_gate.ir is not None
                            and llm_gate.component is not None
                            and llm_gate.report is not None
                        ):
                            best_ir = llm_gate.ir
                            best_component = llm_gate.component
                            best_report = llm_gate.report
                            llm_patch_applied = True
                            notes.append(
                                f"LLM IR patch accepted ({', '.join(patch_applied.applied_ops)})."
                            )
                        else:
                            notes.append(
                                f"Patch rejected: {llm_gate.failed_condition} — {llm_gate.reason}"
                            )

        final_diag = diagnose(best_report, best_ir, best_cfg)
        final_report = _finalize_residual_issues(best_report, final_diag, notes)
        repaired = bool(deterministic_applied or llm_patch_applied)

        return RepairOutcome(
            repaired=repaired,
            ir=best_ir,
            call_result=llm_call_result,
            notes=notes,
            component=best_component if repaired else None,
            validation_report=final_report,
            config_overrides=accepted_overrides,
            diagnosis=initial_diag.model_dump(mode="json"),
            deterministic_applied=deterministic_applied,
            llm_patch_applied=llm_patch_applied,
            gate_decisions=gate_decisions,
            stage_traces=stage_traces,
        )
