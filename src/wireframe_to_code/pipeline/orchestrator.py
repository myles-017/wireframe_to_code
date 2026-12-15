"""End-to-end pipeline orchestrator wiring stages in ROADMAP §3 order (F-001)."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from wireframe_to_code.config import AppConfig
from wireframe_to_code.fusion.fuse import extract_uncertain_labels
from wireframe_to_code.pipeline.contracts import (
    A11yStage,
    DraftElements,
    EmitterStage,
    GrounderStage,
    IRBuilderStage,
    IRValidatorStage,
    LayoutPlannerStage,
    ModelCallAttribution,
    OCRStage,
    PipelineResult,
    PreprocessorStage,
    RepairStage,
    StageTrace,
    TokenUsage,
    ValidatorStage,
    build_wcag_coverage,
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
from wireframe_to_code.providers.chain import (
    HARD_MAX_SEMANTIC_CALLS,
    BudgetExceededError,
    CallBudgetTracker,
    ChainCallResult,
    ModelChainClient,
)
from wireframe_to_code.providers.registry import ProviderRegistry


def _call_token_counts(call_result: ChainCallResult | None) -> tuple[int, int, int]:
    """Return non-negative (input, output, total) token counts for one ChainCallResult."""
    if call_result is None:
        return (0, 0, 0)
    resp = call_result.response
    in_tok = resp.input_tokens or 0
    out_tok = resp.output_tokens or 0
    tot_tok = resp.total_tokens if resp.total_tokens is not None else (in_tok + out_tok)
    return (in_tok, out_tok, tot_tok)


def _build_model_attribution(
    call_result: ChainCallResult,
    *,
    pinned: bool,
) -> ModelCallAttribution:
    """Convert a ChainCallResult into a per-call report attribution entry (F-115)."""
    resp = call_result.response
    if resp.total_tokens is not None:
        total_tokens: int | None = resp.total_tokens
    elif resp.input_tokens is not None or resp.output_tokens is not None:
        total_tokens = (resp.input_tokens or 0) + (resp.output_tokens or 0)
    else:
        total_tokens = None

    return ModelCallAttribution(
        purpose=call_result.purpose,
        serving_model_id=call_result.serving_model_id,
        serving_provider=call_result.serving_provider,
        input_tokens=resp.input_tokens,
        output_tokens=resp.output_tokens,
        total_tokens=total_tokens,
        latency_ms=resp.latency_ms,
        failover_count=call_result.failover_count,
        pinned=pinned,
    )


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
        self._default_model_client: ModelChainClient | None = None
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
                model_client=self._resolve_model_client(self.config),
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

    def _resolve_model_client(self, cfg: AppConfig) -> ModelChainClient:
        if (
            self._custom_model_client is not None
            and self._custom_model_client.config == cfg.provider_chain
        ):
            return self._custom_model_client
        if (
            self._default_model_client is None
            or self._default_model_client.config != cfg.provider_chain
        ):
            self._default_model_client = ModelChainClient(cfg.provider_chain, registry=self.registry)
        return self._default_model_client

    def warm_up(self, config_override: dict[str, Any] | AppConfig | None = None) -> Any:
        """Warm up long-lived validator resources (Vite dev server + Playwright Chromium)."""
        cfg = self.config.with_overrides(config_override)
        warm_fn = getattr(self.validator, "warm_up", None)
        if callable(warm_fn):
            return warm_fn(cfg)
        return None

    def close(self) -> None:
        """Cleanly shut down warm validator resources."""
        close_fn = getattr(self.validator, "close", None)
        if callable(close_fn):
            close_fn()

    def __enter__(self) -> Pipeline:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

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
        has_override: bool = False,
    ) -> GrounderStage:
        del has_override
        if self._custom_grounder is not None:
            return self._custom_grounder
        client = self._resolve_model_client(cfg)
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
        run_t0 = time.perf_counter()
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
        channel_timings: dict[str, float] = {}

        def _timed_ground() -> DraftElements:
            gt0 = time.perf_counter()
            try:
                return grounder.run(
                    preprocessed,
                    cfg,
                    error_report=None,
                    call_budget=budget,
                )
            finally:
                channel_timings["ground_duration_ms"] = round((time.perf_counter() - gt0) * 1000.0, 3)

        def _timed_ocr():
            ot0 = time.perf_counter()
            try:
                return self.ocr.run(preprocessed, cfg)
            finally:
                channel_timings["ocr_duration_ms"] = round((time.perf_counter() - ot0) * 1000.0, 3)

        with ThreadPoolExecutor(max_workers=2) as pool:
            ground_future = pool.submit(_timed_ground)
            ocr_future = pool.submit(_timed_ocr)
            ocr_result = ocr_future.result()
            try:
                draft = ground_future.result()
            except GroundingParseError as exc:
                parse_error = exc
        if draft is not None:
            if draft.call_result is not None:
                call_records.append(draft.call_result)
            in_tok, out_tok, tot_tok = _call_token_counts(draft.call_result)
            traces.append(
                StageTrace(
                    stage="perception_parallel",
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    total_tokens=tot_tok,
                    details={
                        "model_id": draft.model_id,
                        "provider": draft.provider,
                        "ocr_engine": ocr_result.engine,
                        **channel_timings,
                    },
                )
            )
        else:
            assert parse_error is not None
            if parse_error.call_result is not None:
                call_records.append(parse_error.call_result)
            in_tok, out_tok, tot_tok = _call_token_counts(parse_error.call_result)
            traces.append(
                StageTrace(
                    stage="perception_parallel",
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                    status="failed",
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    total_tokens=tot_tok,
                    details={
                        "parse_error": parse_error.reason,
                        "ocr_engine": ocr_result.engine,
                        **channel_timings,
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

            if (
                attempt >= cfg.budgets.max_schema_reprompts
                or not budget.can_consume("schema_reprompt")
            ):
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
                in_tok, out_tok, tot_tok = _call_token_counts(draft.call_result)
                traces.append(
                    StageTrace(
                        stage="ground_reprompt",
                        duration_ms=(time.perf_counter() - t0) * 1000.0,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        total_tokens=tot_tok,
                        details={"attempt": attempt + 1, "model_id": draft.model_id},
                    )
                )
            else:
                assert parse_error is not None
                if parse_error.call_result is not None:
                    call_records.append(parse_error.call_result)
                in_tok, out_tok, tot_tok = _call_token_counts(parse_error.call_result)
                traces.append(
                    StageTrace(
                        stage="ground_reprompt",
                        duration_ms=(time.perf_counter() - t0) * 1000.0,
                        status="failed",
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        total_tokens=tot_tok,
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
            in_tok, out_tok, tot_tok = _call_token_counts(repair_outcome.call_result)
            traces.append(
                StageTrace(
                    stage="repair",
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                    status="repaired" if repair_outcome.repaired else "ok",
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    total_tokens=tot_tok,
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

        if budget.total_used > HARD_MAX_SEMANTIC_CALLS:
            raise BudgetExceededError(
                f"Semantic call count ({budget.total_used}) exceeded hard cap ({HARD_MAX_SEMANTIC_CALLS})."
            )

        uncertain_labels = list(best_report.uncertain_labels)
        if not uncertain_labels and isinstance(best_ir, dict) and isinstance(best_ir.get("elements"), list):
            uncertain_labels = extract_uncertain_labels(best_ir)

        residual_issues = list(best_report.residual_issues)
        if not best_report.passed and not residual_issues:
            residual_issues = ["Validation checks did not pass after bounded repair."]

        wcag_coverage = best_report.wcag_coverage
        if wcag_coverage.axe_rule_sets != list(cfg.validation.axe_tags):
            wcag_coverage = build_wcag_coverage(cfg.validation.axe_tags)

        total_in = 0
        total_out = 0
        total_tok = 0
        for cr in call_records:
            c_in, c_out, c_tot = _call_token_counts(cr)
            total_in += c_in
            total_out += c_out
            total_tok += c_tot

        is_pinned = cfg.provider_chain.pinned_model is not None
        model_calls = [_build_model_attribution(cr, pinned=is_pinned) for cr in call_records]
        total_duration_ms = round((time.perf_counter() - run_t0) * 1000.0, 3)

        best_report = best_report.model_copy(
            update={
                "uncertain_labels": uncertain_labels,
                "residual_issues": residual_issues,
                "wcag_coverage": wcag_coverage,
                "stage_timings": list(traces),
                "total_duration_ms": total_duration_ms,
                "token_usage": TokenUsage(
                    input_tokens=total_in,
                    output_tokens=total_out,
                    total_tokens=total_tok,
                ),
                "model_calls": model_calls,
                "pinned_model": cfg.provider_chain.pinned_model,
            }
        )

        return PipelineResult(
            tsx_code=best_component.tsx_code,
            ir=best_ir,
            outcome="accepted" if best_report.passed else "fallback",
            validation_report=best_report,
            stage_traces=traces,
            call_records=call_records,
            semantic_calls_used=budget.total_used,
            config_used=cfg,
        )
