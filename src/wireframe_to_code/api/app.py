"""FastAPI service exposing shared Pydantic request/response contracts (F-005, F-101, F-115)."""

from __future__ import annotations

import base64
import binascii
import json
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from wireframe_to_code.api.models import (
    AppConfig,
    ErrorDetail,
    GenerateSketchRequest,
    HealthResponse,
    IR,
    IRValidationResult,
    PipelineResult,
)
from wireframe_to_code.ir.validate import ErrorReport, validate_ir
from wireframe_to_code.pipeline.orchestrator import IRSchemaExhaustedError, Pipeline
from wireframe_to_code.providers.base import (
    ChainExhaustedError,
    PinnedModelUnavailableError,
    ProviderAuthError,
    ProviderRequestError,
)
from wireframe_to_code.providers.chain import BudgetExceededError
from wireframe_to_code.validation.runtime import RuntimeStats


def _decode_image_base64(raw_b64: str) -> bytes:
    payload = raw_b64.strip()
    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1].strip()
    if not payload:
        raise ValueError("image_base64 payload is empty.")
    try:
        decoded = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 image payload.") from exc
    if not decoded:
        raise ValueError("Decoded image payload is empty.")
    return decoded


def _merge_pinned_override(
    config_override: dict[str, Any] | AppConfig | None,
    pinned_model: str | None,
) -> dict[str, Any] | AppConfig | None:
    if pinned_model is None:
        return config_override
    if config_override is None:
        return {"provider_chain": {"pinned_model": pinned_model}}
    if isinstance(config_override, AppConfig):
        return config_override.with_overrides({"provider_chain": {"pinned_model": pinned_model}})
    merged = dict(config_override)
    chain_override = dict(merged.get("provider_chain") or {})
    chain_override["pinned_model"] = pinned_model
    merged["provider_chain"] = chain_override
    return merged


def _error_response(status_code: int, payload: ErrorDetail) -> JSONResponse:
    return JSONResponse(status_code=status_code, content=payload.model_dump(mode="json"))


def create_app(
    pipeline: Pipeline | None = None,
    *,
    config: AppConfig | None = None,
    warm_on_startup: bool = False,
    close_on_shutdown: bool = True,
) -> FastAPI:
    """Create a configured FastAPI application using the shared Pydantic contracts (F-005)."""
    default_config = config or AppConfig()

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        active_pipeline = pipeline if pipeline is not None else Pipeline(config=default_config)
        fastapi_app.state.pipeline = active_pipeline
        if warm_on_startup:
            await run_in_threadpool(active_pipeline.warm_up)
        try:
            yield
        finally:
            if close_on_shutdown:
                await run_in_threadpool(active_pipeline.close)

    fastapi_app = FastAPI(
        title="Wireframe-to-Code API",
        version="0.1.0",
        description="Hand-drawn website wireframe to type-safe React/TS + Tailwind CSS service.",
        lifespan=lifespan,
    )

    def _get_pipeline(request: Request) -> Pipeline:
        existing = getattr(request.app.state, "pipeline", None)
        if existing is None:
            existing = pipeline if pipeline is not None else Pipeline(config=default_config)
            request.app.state.pipeline = existing
        return existing

    @fastapi_app.exception_handler(PinnedModelUnavailableError)
    async def _handle_pinned_unavailable(
        _request: Request, exc: PinnedModelUnavailableError
    ) -> JSONResponse:
        status = 429 if exc.failure_kind == "rate_limit" else 503
        return _error_response(
            status,
            ErrorDetail(
                error="pinned_model_unavailable",
                detail=str(exc),
                model_id=exc.model_id,
                provider=exc.provider,
                failure_kind=exc.failure_kind,
                retryable=True,
            ),
        )

    @fastapi_app.exception_handler(ChainExhaustedError)
    async def _handle_chain_exhausted(_request: Request, exc: ChainExhaustedError) -> JSONResponse:
        if isinstance(exc, PinnedModelUnavailableError):
            status = 429 if exc.failure_kind == "rate_limit" else 503
            return _error_response(
                status,
                ErrorDetail(
                    error="pinned_model_unavailable",
                    detail=str(exc),
                    model_id=exc.model_id,
                    provider=exc.provider,
                    failure_kind=exc.failure_kind,
                    retryable=True,
                ),
            )
        return _error_response(
            503,
            ErrorDetail(
                error="model_chain_exhausted",
                detail=str(exc),
                retryable=True,
            ),
        )

    @fastapi_app.exception_handler(BudgetExceededError)
    async def _handle_budget_exceeded(_request: Request, exc: BudgetExceededError) -> JSONResponse:
        return _error_response(
            429,
            ErrorDetail(
                error="budget_exceeded",
                detail=str(exc),
                retryable=False,
            ),
        )

    @fastapi_app.exception_handler(IRSchemaExhaustedError)
    async def _handle_ir_exhausted(_request: Request, exc: IRSchemaExhaustedError) -> JSONResponse:
        return _error_response(
            422,
            ErrorDetail(
                error="ir_schema_exhausted",
                detail=str(exc),
                error_report=exc.error_report,
            ),
        )

    @fastapi_app.exception_handler(ProviderAuthError)
    async def _handle_provider_auth(_request: Request, exc: ProviderAuthError) -> JSONResponse:
        return _error_response(
            503,
            ErrorDetail(
                error="provider_auth_error",
                detail=str(exc),
                model_id=exc.model_id,
                provider=exc.provider,
                failure_kind=exc.failure_kind,
                retryable=False,
            ),
        )

    @fastapi_app.exception_handler(ProviderRequestError)
    async def _handle_provider_request(
        _request: Request, exc: ProviderRequestError
    ) -> JSONResponse:
        return _error_response(
            400,
            ErrorDetail(
                error="provider_request_error",
                detail=str(exc),
                model_id=exc.model_id,
                provider=exc.provider,
                failure_kind=exc.failure_kind,
                retryable=False,
            ),
        )

    @fastapi_app.exception_handler(ValidationError)
    async def _handle_pydantic_validation(
        _request: Request, exc: ValidationError
    ) -> JSONResponse:
        return _error_response(
            422,
            ErrorDetail(
                error="validation_error",
                detail=str(exc),
            ),
        )

    @fastapi_app.exception_handler(ValueError)
    async def _handle_value_error(_request: Request, exc: ValueError) -> JSONResponse:
        return _error_response(
            422,
            ErrorDetail(
                error="invalid_request",
                detail=str(exc),
            ),
        )

    @fastapi_app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        pipe = _get_pipeline(request)
        stats = getattr(pipe.validator, "runtime_stats", None)
        if isinstance(stats, RuntimeStats):
            return HealthResponse(
                status="ok",
                warm_runtime=stats.is_warm,
                vite_starts=stats.vite_starts,
                browser_launches=stats.browser_launches,
                render_count=stats.render_count,
            )
        return HealthResponse(status="ok")

    @fastapi_app.get("/v1/config", response_model=AppConfig)
    def get_config(request: Request) -> AppConfig:
        pipe = _get_pipeline(request)
        return pipe.config

    @fastapi_app.post(
        "/v1/generate",
        response_model=PipelineResult,
        responses={
            422: {"model": ErrorDetail},
            429: {"model": ErrorDetail},
            503: {"model": ErrorDetail},
        },
    )
    async def generate_from_upload(
        request: Request,
        file: UploadFile = File(...),
        config_override: str | None = Form(default=None),
        pinned_model: str | None = Form(default=None),
    ) -> PipelineResult:
        pipe = _get_pipeline(request)
        image_bytes = await file.read()
        if not image_bytes:
            raise ValueError("Uploaded sketch file is empty.")

        parsed_override: dict[str, Any] | None = None
        if config_override is not None and config_override.strip():
            loaded = json.loads(config_override)
            if not isinstance(loaded, dict):
                raise ValueError("config_override must decode to a JSON object.")
            parsed_override = loaded

        merged = _merge_pinned_override(parsed_override, pinned_model)
        return await run_in_threadpool(pipe.run, image_bytes, merged)

    @fastapi_app.post(
        "/v1/generate/json",
        response_model=PipelineResult,
        responses={
            422: {"model": ErrorDetail},
            429: {"model": ErrorDetail},
            503: {"model": ErrorDetail},
        },
    )
    async def generate_from_json(
        request: Request,
        payload: GenerateSketchRequest,
    ) -> PipelineResult:
        pipe = _get_pipeline(request)
        image_bytes = _decode_image_base64(payload.image_base64)
        merged = _merge_pinned_override(payload.config_override, payload.pinned_model)
        return await run_in_threadpool(pipe.run, image_bytes, merged)

    @fastapi_app.post(
        "/v1/validate-ir",
        response_model=IRValidationResult,
        responses={422: {"model": ErrorDetail}},
    )
    def validate_ir_endpoint(request: Request, ir: IR) -> IRValidationResult:
        pipe = _get_pipeline(request)
        outcome = validate_ir(ir.model_dump(mode="python"), pipe.config.ir_validation)
        if isinstance(outcome, ErrorReport):
            return IRValidationResult(
                valid=False,
                ir=None,
                error_report=outcome.model_dump(mode="json"),
            )
        return IRValidationResult(
            valid=True,
            ir=outcome.model_dump(mode="json"),
            error_report=None,
        )

    return fastapi_app


app = create_app()
