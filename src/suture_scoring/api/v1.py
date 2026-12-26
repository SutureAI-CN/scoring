"""Contract-compliant `/v1/*` endpoints per `video-scoring-api.md`."""

from __future__ import annotations

import hmac
import json
import math
import re
from typing import Any

from fastapi import APIRouter, Depends, File, Form, Header, Request, UploadFile, status

from suture_scoring.config import Settings
from suture_scoring.engines.base import ScoringEngine
from suture_scoring.media import (
    MediaValidationError,
    safe_delete_file,
    sanitize_filename,
    save_uploaded_stream,
    validate_video_extension,
)
from suture_scoring.schemas import (
    CapabilitiesResponse,
    HealthResponse,
    JobCreateResponse,
    JobStatusResponse,
)
from suture_scoring.store import JobStore
from suture_scoring.worker import JobRunner

JOB_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{3,63}$")


class ApiError(Exception):
    """HTTP-layer error serialized into `{ "error": { "code", "message", "retryable" } }`."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.retryable = retryable
        self.headers = headers or {}


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_store(request: Request) -> JobStore:
    return request.app.state.store


def get_engine(request: Request) -> ScoringEngine:
    return request.app.state.engine


def get_runner(request: Request) -> JobRunner:
    return request.app.state.runner


def require_bearer_auth(
    authorization: str | None = Header(default=None),
    settings: Settings = Depends(get_settings),
) -> None:
    """Enforce optional Bearer API key auth when `SCORING_API_KEY` is configured."""
    if not settings.api_key:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise ApiError(
            status_code=status.HTTP_401_UNAUTHORIZED,
            code="unauthorized",
            message="Missing or malformed Authorization Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = authorization[len("Bearer ") :].strip()
    if not token or not hmac.compare_digest(token, settings.api_key):
        raise ApiError(
            status_code=status.HTTP_401_UNAUTHORIZED,
            code="unauthorized",
            message="Invalid API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def _validate_job_id(job_id: str) -> str:
    cleaned = (job_id or "").strip()
    if not JOB_ID_PATTERN.match(cleaned):
        raise ApiError(
            status_code=status.HTTP_400_BAD_REQUEST,
            code="bad_request",
            message="Invalid jobId format. Expected 4-64 characters of [A-Za-z0-9_-].",
        )
    return cleaned


def _parse_options(raw_options: str | None) -> dict[str, Any]:
    if raw_options is None or not raw_options.strip():
        return {}
    try:
        parsed = json.loads(raw_options)
    except json.JSONDecodeError as exc:
        raise ApiError(
            status_code=status.HTTP_400_BAD_REQUEST,
            code="bad_request",
            message=f"Invalid options JSON: {exc.msg}",
        ) from exc
    if not isinstance(parsed, dict):
        raise ApiError(
            status_code=status.HTTP_400_BAD_REQUEST,
            code="bad_request",
            message="options must be a JSON object.",
        )
    return parsed


router = APIRouter(prefix="/v1", tags=["v1"])


@router.get("/health", response_model=HealthResponse)
def health(
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_store),
    engine: ScoringEngine = Depends(get_engine),
) -> HealthResponse:
    queued, running = store.queue_stats()
    ffmpeg_ok = settings.resolve_ffmpeg() is not None
    ffprobe_ok = settings.resolve_ffprobe() is not None
    model_loaded = engine.is_ready(settings)
    overall_status = "ok" if (ffmpeg_ok and ffprobe_ok and model_loaded) else "degraded"
    return HealthResponse(
        status=overall_status,
        engine=settings.engine,
        model=engine.model_info(),
        modelLoaded=model_loaded,
        queueLength=queued,
        runningJobs=running,
        ffmpegAvailable=ffmpeg_ok,
        ffprobeAvailable=ffprobe_ok,
    )


@router.get(
    "/capabilities",
    response_model=CapabilitiesResponse,
    dependencies=[Depends(require_bearer_auth)],
)
def capabilities(
    settings: Settings = Depends(get_settings),
    engine: ScoringEngine = Depends(get_engine),
) -> CapabilitiesResponse:
    return CapabilitiesResponse(
        schemaVersions=[1],
        model=engine.model_info(),
        tasks=engine.task_capabilities(),
        maxVideoBytes=settings.max_video_bytes,
        maxDurationSeconds=settings.max_duration_seconds,
    )


@router.post(
    "/jobs",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=JobCreateResponse,
    dependencies=[Depends(require_bearer_auth)],
)
def create_job(
    video: UploadFile = File(...),
    jobId: str = Form(...),
    taskId: str = Form(...),
    durationSeconds: float | None = Form(default=None),
    sha256: str | None = Form(default=None),
    options: str | None = Form(default=None),
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_store),
    engine: ScoringEngine = Depends(get_engine),
    runner: JobRunner = Depends(get_runner),
) -> JobCreateResponse:
    validated_job_id = _validate_job_id(jobId)

    normalized_task_id = (taskId or "").strip()
    if not engine.supports_task(normalized_task_id):
        raise ApiError(
            status_code=422,
            code="unsupported_task",
            message=f"Unsupported taskId '{normalized_task_id}'.",
        )

    parsed_options = _parse_options(options)

    if durationSeconds is not None and (
        not math.isfinite(durationSeconds) or durationSeconds < 0.0
    ):
        raise ApiError(
            status_code=status.HTTP_400_BAD_REQUEST,
            code="bad_request",
            message="durationSeconds must be a finite non-negative number.",
        )

    try:
        validate_video_extension(video.filename)
    except MediaValidationError as exc:
        raise ApiError(
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
            retryable=exc.retryable,
        ) from exc

    # Idempotent short-circuit: return existing job without re-uploading or re-running.
    existing = store.get_job(validated_job_id)
    if existing is not None:
        return JobCreateResponse(
            jobId=existing.job_id,
            status=existing.status,
            createdAt=existing.created_at,
        )

    queued, _running = store.queue_stats()
    if queued >= settings.max_queue_size:
        raise ApiError(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            code="rate_limited",
            message="Scoring queue is full. Please retry later.",
            retryable=True,
            headers={"Retry-After": "10"},
        )

    try:
        saved = save_uploaded_stream(
            video.file,
            settings.uploads_dir,
            original_filename=video.filename,
            max_bytes=settings.max_video_bytes,
            expected_sha256=sha256,
        )
    except MediaValidationError as exc:
        raise ApiError(
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
            retryable=exc.retryable,
        ) from exc

    try:
        record, created = store.create_or_get_job(
            job_id=validated_job_id,
            task_id=normalized_task_id,
            video_path=saved.path,
            original_filename=sanitize_filename(video.filename) or saved.path.name,
            sha256=saved.sha256,
            client_duration_seconds=durationSeconds,
            options=parsed_options,
        )
    except Exception:
        safe_delete_file(saved.path)
        raise
    if not created:
        # Lost a race against an identical concurrent jobId submission.
        safe_delete_file(saved.path)
    else:
        runner.submit(record.job_id)

    return JobCreateResponse(
        jobId=record.job_id,
        status=record.status,
        createdAt=record.created_at,
    )


@router.get(
    "/jobs/{jobId}",
    response_model=JobStatusResponse,
    dependencies=[Depends(require_bearer_auth)],
)
def get_job(
    jobId: str,
    store: JobStore = Depends(get_store),
) -> JobStatusResponse:
    validated_job_id = _validate_job_id(jobId)
    record = store.get_job(validated_job_id)
    if record is None:
        raise ApiError(
            status_code=status.HTTP_404_NOT_FOUND,
            code="not_found",
            message=f"Job '{validated_job_id}' not found.",
        )
    return record.to_status_response()


@router.delete(
    "/jobs/{jobId}",
    response_model=JobStatusResponse,
    dependencies=[Depends(require_bearer_auth)],
)
def delete_job(
    jobId: str,
    runner: JobRunner = Depends(get_runner),
) -> JobStatusResponse:
    validated_job_id = _validate_job_id(jobId)
    record = runner.cancel_and_cleanup(validated_job_id)
    if record is None:
        raise ApiError(
            status_code=status.HTTP_404_NOT_FOUND,
            code="not_found",
            message=f"Job '{validated_job_id}' not found.",
        )
    return record.to_status_response()
