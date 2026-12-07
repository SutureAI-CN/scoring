"""FastAPI application factory with standardized error handling and lifecycle management."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from suture_scoring import __version__
from suture_scoring.api import debug as debug_api
from suture_scoring.api import v1 as v1_api
from suture_scoring.api.v1 import ApiError
from suture_scoring.config import Settings
from suture_scoring.engines.base import ScoringEngine
from suture_scoring.engines.registry import EngineRegistry, default_registry
from suture_scoring.schemas import ErrorBody, ErrorResponse
from suture_scoring.store import JobStore
from suture_scoring.worker import JobRunner


def _error_response(
    *,
    status_code: int,
    code: str,
    message: str,
    retryable: bool = False,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    payload = ErrorResponse(
        error=ErrorBody(code=code, message=message, retryable=retryable)
    ).model_dump(exclude_none=True)
    return JSONResponse(status_code=status_code, content=payload, headers=headers)


def create_app(
    settings: Settings | None = None,
    *,
    engine: ScoringEngine | None = None,
    registry: EngineRegistry | None = None,
) -> FastAPI:
    """Build and configure the SutureAI scoring FastAPI application."""
    resolved_settings = settings if settings is not None else Settings.from_env()
    resolved_settings.ensure_directories()

    active_registry = registry if registry is not None else default_registry
    resolved_engine = engine if engine is not None else active_registry.get(resolved_settings.engine)
    store = JobStore(resolved_settings.db_path)
    runner = JobRunner(resolved_settings, store, resolved_engine)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        runner.start()
        try:
            yield
        finally:
            runner.shutdown(wait=True)
            store.close()

    app = FastAPI(
        title="SutureAI Video Scoring Service",
        version=__version__,
        lifespan=lifespan,
    )

    app.state.settings = resolved_settings
    app.state.engine = resolved_engine
    app.state.store = store
    app.state.runner = runner

    if resolved_settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(resolved_settings.cors_origins),
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @app.exception_handler(ApiError)
    async def handle_api_error(_request: Request, exc: ApiError) -> JSONResponse:
        return _error_response(
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
            retryable=exc.retryable,
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        summary = "; ".join(
            f"{'.'.join(str(p) for p in err.get('loc', ()))}: {err.get('msg', 'invalid')}"
            for err in exc.errors()
        )
        return _error_response(
            status_code=status.HTTP_400_BAD_REQUEST,
            code="bad_request",
            message=summary or "Invalid request payload.",
            retryable=False,
        )

    @app.exception_handler(HTTPException)
    async def handle_http_exception(_request: Request, exc: HTTPException) -> JSONResponse:
        code_map = {
            400: "bad_request",
            401: "unauthorized",
            403: "unauthorized",
            404: "not_found",
            413: "video_too_large",
            415: "unsupported_format",
            422: "unsupported_task",
            429: "rate_limited",
        }
        code = code_map.get(exc.status_code, "internal_error")
        return _error_response(
            status_code=exc.status_code,
            code=code,
            message=str(exc.detail),
            retryable=exc.status_code >= 500 or exc.status_code == 429,
            headers=exc.headers,
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, _exc: Exception) -> JSONResponse:
        return _error_response(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="internal_error",
            message="Internal server error.",
            retryable=True,
        )

    app.include_router(v1_api.router)

    if resolved_settings.enable_debug_ui:
        app.include_router(debug_api.router)
        app.mount(
            "/uploads",
            StaticFiles(directory=str(resolved_settings.uploads_dir)),
            name="uploads",
        )
        if resolved_settings.static_dir.is_dir():
            app.mount(
                "/static",
                StaticFiles(directory=str(resolved_settings.static_dir)),
                name="static",
            )

    return app


def app_factory() -> FastAPI:
    """Uvicorn factory entrypoint (`uvicorn suture_scoring.main:app_factory --factory`)."""
    return create_app()
