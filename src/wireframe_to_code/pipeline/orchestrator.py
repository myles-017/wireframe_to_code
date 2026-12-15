"""End-to-end pipeline orchestrator wiring stages in ROADMAP §3 order (F-001)."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from wireframe_to_code.config import AppConfig
from wireframe_to_code.pipeline.contracts import (
    A11yStage,
    DraftElements,
    EmitterStage,
    GrounderStage,
    IRBuilderStage,
    IRValidatorStage,
    LayoutPlannerStage,
    OCRStage,
    PipelineResult,
    PreprocessorStage,
    RepairStage,
    StageTrace,
    ValidatorStage,
)
from wireframe_to_code.pipeline.stubs import (
    StubA11yStage,
    StubEmitterStage,
    StubGrounderStage,
    StubIRBuilderStage,
    StubIRValidatorStage,
    StubLayoutPlannerStage,
    StubOCRStage,
    StubPreprocessorStage,
    StubRepairStage,
    StubValidatorStage,
)
from wireframe_to_code.providers.chain import CallBudgetTracker, ChainCallResult, ModelChainClient
from wireframe_to_code.providers.registry import ProviderRegistry


def _parse_error_report(exc: Exception) -> dict[str, Any]:
    """Convert an unrecoverable GroundingParseError into a machine-readable ErrorReport dict."""
    return {
        "valid": False,
        "violation_count": 1,
        "violations": [
            {
                "rule": "json_parse",
                "element_id": None,
                "message": str(exc),
                "details": {"reason": getattr(exc, "reason", "parse_error")},
            }
        ],
    }


class IRSchemaExhaustedError(RuntimeError):
    """Raised when IR validation still fails after exhausting schema re-prompts."""

    def __init__(
        self,
        message: str,
        error_report: dict[str, Any] | None = None,
        *,
        attempts: int = 0,
        call_records: list[ChainCallResult] | None = None,
    ) -> None:
        super().__init__(message)
        self.error_report = error_report
        self.attempts = attempts
        self.call_records = call_records or []


class Pipeline:
    """Orchestrates preprocessing, parallel perception, deterministic synthesis, and validation."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        registry: ProviderRegistry | None = None,
        model_client: ModelChainClient | None = None,
        use_stub_grounder: bool = False,
        use_model_client_in_stub: bool = False,
        preprocessor: PreprocessorStage | None = None,
        grounder: GrounderStage | None = None,
        ocr: OCRStage | None = None,
        ir_builder: IRBuilderStage | None = None,
        ir_validator: IRValidatorStage | None = None,
        layout_planner: LayoutPlannerStage | None = None,
        a11y: A11yStage | None = None,
        emitter: EmitterStage | None = None,
        validator: ValidatorStage | None = None,
        repairer: RepairStage | None = None,
    ) -> None:
        self.config = config or AppConfig()
        self.registry = registry or ProviderRegistry.default()
        self._custom_model_client = model_client
        self._use_stub_grounder = use_stub_grounder
        self._use_model_client_in_stub = use_model_client_in_stub

        if preprocessor is None:
            from wireframe_to_code.preprocess.pipeline import ImagePreprocessorStage

            preprocessor = ImagePreprocessorStage()
        if ocr is None:
            from wireframe_to_code.ocr.engines import OCRChannelStage

            ocr = OCRChannelStage()
        if ir_builder is None:
            from wireframe_to_code.fusion.stage import FusionIRBuilderStage

            ir_builder = FusionIRBuilderStage()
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
        if repairer is None:
            from wireframe_to_code.repair.stage import BoundedRepairStage

            repairer = BoundedRepairStage(
                ir_validator=ir_validator,
                layout_planner=layout_planner,
                a11y=a11y,
                emitter=emitter,
                validator=validator,
                registry=self.registry,
                model_client=self._custom_model_client,
            )

        self.preprocessor: PreprocessorStage = preprocessor
        self._custom_grounder = grounder
        self.ocr: OCRStage = ocr
        self.ir_builder: IRBuilderStage = ir_builder
        self.ir_validator: IRValidatorStage = ir_validator
        self.layout_planner: LayoutPlannerStage = layout_planner
        self.a11y: A11yStage = a11y
        self.emitter: EmitterStage = emitter
        self.validator: ValidatorStage = validator
        self.repairer: RepairStage = repairer

    @classmethod
    def stubbed(
        cls,
        config: AppConfig | None = None,
        *,
        registry: ProviderRegistry | None = None,
        model_client: ModelChainClient | None = None,
        use_model_client_in_stub: bool = False,
        preprocessor: PreprocessorStage | None = None,
        grounder: GrounderStage | None = None,
        ocr: OCRStage | None = None,
        ir_builder: IRBuilderStage | None = None,
        ir_validator: IRValidatorStage | None = None,
        layout_planner: LayoutPlannerStage | None = None,
        a11y: A11yStage | None = None,
        emitter: EmitterStage | None = None,
        validator: ValidatorStage | None = None,
        repairer: RepairStage | None = None,
    ) -> Pipeline:
        """Create a Pipeline with all stages stubbed by default (F-001 swappability helper)."""
        return cls(
            config=config,
            registry=registry,
            model_client=model_client,
            use_stub_grounder=True,
            use_model_client_in_stub=use_model_client_in_stub,
            preprocessor=preprocessor or StubPreprocessorStage(),
            grounder=grounder,
            ocr=ocr or StubOCRStage(),
            ir_builder=ir_builder or StubIRBuilderStage(),
            ir_validator=ir_validator or StubIRValidatorStage(),
            layout_planner=layout_planner or StubLayoutPlannerStage(),
            a11y=a11y or StubA11yStage(),
            emitter=emitter or StubEmitterStage(),
            validator=validator or StubValidatorStage(),
            repairer=repairer or StubRepairStage(),
        )

    def _resolve_grounder(
        self,
        cfg: AppConfig,
        has_override: bool,
    ) -> GrounderStage:
        if self._custom_grounder is not None:
            return self._custom_grounder
        if self._custom_model_client is not None and not has_override:
            client = self._custom_model_client
        else:
            client = ModelChainClient(cfg.provider_chain, registry=self.registry)
        if self._use_stub_grounder:
            return StubGrounderStage(
                model_client=client,
                use_model_client=self._use_model_client_in_stub,
            )
        from wireframe_to_code.grounding.stage import VisionGroundingStage

        return VisionGroundingStage(client=client)

    def _run_synthesis_and_validation(
        self,
        ir: dict[str, Any],
        preprocessed: Any,
        cfg: AppConfig,
        traces: list[StageTrace],
        *,
        suffix: str = "",
    ) -> tuple[Any, Any]:
        t0 = time.perf_counter()
        layout_dom = self.layout_planner.run(ir, cfg)
        traces.append(
            StageTrace(
                stage=f"layout_planner{suffix}",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )
        )

        t0 = time.perf_counter()
        accessible_dom = self.a11y.run(layout_dom, cfg)
        traces.append(
            StageTrace(
                stage=f"a11y{suffix}",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )
        )

        t0 = time.perf_counter()
        component = self.emitter.run(accessible_dom, ir, cfg)
        traces.append(
            StageTrace(
                stage=f"emitter{suffix}",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )
        )

        t0 = time.perf_counter()
        report = self.validator.run(component, ir, preprocessed, cfg)
        traces.append(
            StageTrace(
                stage=f"validator{suffix}",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                details={"passed": report.passed},
            )
        )
        return component, report

    def run(
        self,
        image: bytes | Path,
        config_override: dict[str, Any] | AppConfig | None = None,
    ) -> PipelineResult:
        """Run the full pipeline from input sketch bytes/path to PipelineResult."""
        cfg = self.config.with_overrides(config_override)
        image_bytes = image.read_bytes() if isinstance(image, Path) else image
        grounder = self._resolve_grounder(cfg, has_override=config_override is not None)

        budget = CallBudgetTracker(cfg.budgets)
        traces: list[StageTrace] = []
        call_records: list[ChainCallResult] = []

        # 1. Pre-processing
        t0 = time.perf_counter()
        preprocessed = self.preprocessor.run(image_bytes, cfg)
        traces.append(
            StageTrace(
                stage="preprocess",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                details={"width": preprocessed.width, "height": preprocessed.height},
            )
        )

        # 2. Parallel perception: Vision LLM || OCR (OCR runs once and is reused on re-prompts)
        from wireframe_to_code.grounding.parser import GroundingParseError

        t0 = time.perf_counter()
        draft: DraftElements | None = None
        parse_error: GroundingParseError | None = None
        with ThreadPoolExecutor(max_workers=2) as pool:
            ground_future = pool.submit(
                grounder.run,
                preprocessed,
                cfg,
                error_report=None,
                call_budget=budget,
            )
            ocr_future = pool.submit(self.ocr.run, preprocessed, cfg)
            ocr_result = ocr_future.result()
            try:
                draft = ground_future.result()
            except GroundingParseError as exc:
                parse_error = exc
        if draft is not None:
            if draft.call_result is not None:
                call_records.append(draft.call_result)
            traces.append(
                StageTrace(
                    stage="perception_parallel",
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                    details={
                        "model_id": draft.model_id,
                        "provider": draft.provider,
                        "ocr_engine": ocr_result.engine,
                    },
                )
            )
        else:
            assert parse_error is not None
            if parse_error.call_result is not None:
                call_records.append(parse_error.call_result)
            traces.append(
                StageTrace(
                    stage="perception_parallel",
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                    status="failed",
                    details={
                        "parse_error": parse_error.reason,
                        "ocr_engine": ocr_result.engine,
                    },
                )
            )

        # 3. Fusion, post-processing, and bounded schema validation (<= 2 re-prompts, F-047)
        validated_ir: dict[str, Any] | None = None
        last_error_report: dict[str, Any] | None = None
        for attempt in range(cfg.budgets.max_schema_reprompts + 1):
            if draft is None:
                assert parse_error is not None
                last_error_report = _parse_error_report(parse_error)
            else:
                t0 = time.perf_counter()
                candidate = self.ir_builder.run(draft, ocr_result, cfg)
                traces.append(
                    StageTrace(
                        stage="ir_builder",
                        duration_ms=(time.perf_counter() - t0) * 1000.0,
                        details={"attempt": attempt},
                    )
                )

                t0 = time.perf_counter()
                validation = self.ir_validator.run(candidate, cfg)
                traces.append(
                    StageTrace(
                        stage="ir_validator",
                        duration_ms=(time.perf_counter() - t0) * 1000.0,
                        status="ok" if validation.valid else "failed",
                        details={"attempt": attempt, "valid": validation.valid},
                    )
                )
                if validation.valid and validation.ir is not None:
                    validated_ir = validation.ir
                    break

                last_error_report = validation.error_report

            if attempt >= cfg.budgets.max_schema_reprompts:
                raise IRSchemaExhaustedError(
                    "IR schema validation failed after exhausting schema re-prompts.",
                    error_report=last_error_report,
                    attempts=attempt + 1,
                    call_records=call_records,
                )

            t0 = time.perf_counter()
            draft = None
            parse_error = None
            try:
                draft = grounder.run(
                    preprocessed,
                    cfg,
                    error_report=last_error_report,
                    call_budget=budget,
                )
            except GroundingParseError as exc:
                parse_error = exc
            if draft is not None:
                if draft.call_result is not None:
                    call_records.append(draft.call_result)
                traces.append(
                    StageTrace(
                        stage="ground_reprompt",
                        duration_ms=(time.perf_counter() - t0) * 1000.0,
                        details={"attempt": attempt + 1, "model_id": draft.model_id},
                    )
                )
            else:
                assert parse_error is not None
                if parse_error.call_result is not None:
                    call_records.append(parse_error.call_result)
                traces.append(
                    StageTrace(
                        stage="ground_reprompt",
                        duration_ms=(time.perf_counter() - t0) * 1000.0,
                        status="failed",
                        details={"attempt": attempt + 1, "parse_error": parse_error.reason},
                    )
                )

        assert validated_ir is not None

        # 4-7. Layout planner -> Accessibility rules -> Emitter -> Validation
        best_ir = validated_ir
        best_component, best_report = self._run_synthesis_and_validation(
            best_ir, preprocessed, cfg, traces
        )

        # 8. Diagnosis and bounded IR-level repair (<= 1 LLM patch, F-090–F-096)
        if not best_report.passed:
            from wireframe_to_code.repair.stage import BoundedRepairStage

            t0 = time.perf_counter()
            if isinstance(self.repairer, BoundedRepairStage):
                repair_outcome = self.repairer.run(
                    best_ir,
                    best_report,
                    preprocessed,
                    cfg,
                    call_budget=budget,
                    baseline_component=best_component,
                )
            else:
                repair_outcome = self.repairer.run(
                    best_ir,
                    best_report,
                    preprocessed,
                    cfg,
                    call_budget=budget,
                )
            if repair_outcome.call_result is not None:
                call_records.append(repair_outcome.call_result)
            traces.extend(repair_outcome.stage_traces)
            traces.append(
                StageTrace(
                    stage="repair",
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                    status="repaired" if repair_outcome.repaired else "ok",
                    details={
                        "repaired": repair_outcome.repaired,
                        "deterministic_applied": repair_outcome.deterministic_applied,
                        "llm_patch_applied": repair_outcome.llm_patch_applied,
                    },
                )
            )
            if repair_outcome.repaired:
                best_ir = repair_outcome.ir
                if repair_outcome.config_overrides:
                    cfg = cfg.with_overrides(repair_outcome.config_overrides)
                if (
                    repair_outcome.component is not None
                    and repair_outcome.validation_report is not None
                ):
                    best_component = repair_outcome.component
                    best_report = repair_outcome.validation_report
                else:
                    best_component, best_report = self._run_synthesis_and_validation(
                        best_ir, preprocessed, cfg, traces, suffix="_post_repair"
                    )
            elif repair_outcome.validation_report is not None:
                best_report = repair_outcome.validation_report

            if not best_report.passed and not best_report.residual_issues:
                best_report = best_report.model_copy(
                    update={"residual_issues": ["Validation checks did not pass after bounded repair."]}
                )

        return PipelineResult(
            tsx_code=best_component.tsx_code,
            ir=best_ir,
            validation_report=best_report,
            stage_traces=traces,
            call_records=call_records,
            semantic_calls_used=budget.total_used,
            config_used=cfg,
        )
