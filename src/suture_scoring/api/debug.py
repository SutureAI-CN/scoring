"""Optional local debug UI & legacy endpoint compatibility adapter.

Mounted ONLY when `SCORING_ENABLE_DEBUG_UI=true`.
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, UploadFile, status
from fastapi.responses import HTMLResponse

from suture_scoring.api.v1 import ApiError, get_runner, get_settings, get_store
from suture_scoring.config import Settings
from suture_scoring.engines.vlm_events import format_mm_ss
from suture_scoring.media import (
    MediaValidationError,
    save_uploaded_stream,
    validate_video_extension,
)
from suture_scoring.schemas import ScoringResultV1
from suture_scoring.store import JobRecord, JobStore
from suture_scoring.worker import JobRunner

router = APIRouter(tags=["debug"])

_SEVERITY_TO_ZH = {
    "normal": "正常",
    "warning": "警告",
    "error": "问题",
}

_STATUS_TO_LEGACY = {
    "queued": "pending",
    "running": "processing",
    "succeeded": "completed",
    "failed": "failed",
    "cancelled": "failed",
}


def _adapt_result_for_debug_ui(result: ScoringResultV1) -> dict[str, Any]:
    legacy_events = [
        {
            "time": format_mm_ss(ev.t),
            "time_sec": ev.t,
            "event": ev.labelZh or ev.label,
            "type": _SEVERITY_TO_ZH[ev.severity],
            "description": ev.detailZh or ev.detail,
            "is_key": ev.clip,
            "code": ev.code,
        }
        for ev in result.events
    ]
    key_events = [
        ev for ev in legacy_events if ev["is_key"] or ev["type"] in {"警告", "问题"}
    ]
    return {
        "video_duration": result.durationSeconds,
        "overall_score": result.overallScore,
        "confidence": result.confidence,
        "completed": result.completed,
        "notes": result.notes,
        "events": legacy_events,
        "key_events": key_events,
    }


def _adapt_job_for_debug_ui(record: JobRecord) -> dict[str, Any]:
    video_url = f"/uploads/{record.video_path.name}" if record.video_path is not None else None
    message = record.stage_message or record.status
    if record.status == "failed" and record.error is not None:
        message = record.error.userMessage or record.error.message
    elif record.status == "succeeded":
        message = "分析完成"

    return {
        "task_id": record.job_id,
        "status": _STATUS_TO_LEGACY[record.status],
        "progress": int(round(record.progress * 100)),
        "message": message,
        "video_url": video_url,
        "filename": record.original_filename,
        "result": _adapt_result_for_debug_ui(record.result) if record.result is not None else None,
    }


@router.get("/debug", response_class=HTMLResponse)
def debug_index(settings: Settings = Depends(get_settings)) -> HTMLResponse:
    index_html = settings.static_dir / "index.html"
    if index_html.is_file():
        return HTMLResponse(index_html.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>SutureAI Debug UI (static/index.html not found)</h1>")


@router.post("/api/v1/analyze-video")
def legacy_analyze_video(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_store),
    runner: JobRunner = Depends(get_runner),
) -> dict[str, Any]:
    try:
        saved = save_uploaded_stream(
            file.file,
            settings.uploads_dir,
            original_filename=file.filename,
            max_bytes=settings.max_video_bytes,
        )
    except MediaValidationError as exc:
        raise ApiError(
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
            retryable=exc.retryable,
        ) from exc

    job_id = f"dbg_{uuid.uuid4().hex[:12]}"
    record, _created = store.create_or_get_job(
        job_id=job_id,
        task_id="simple-suturing",
        video_path=saved.path,
        original_filename=Path(file.filename or saved.path.name).name,
        sha256=saved.sha256,
    )
    runner.submit(record.job_id)
    return {
        "code": 200,
        "message": "Task created successfully",
        "task_id": record.job_id,
        "status_url": f"/api/v1/tasks/{record.job_id}",
    }


@router.get("/api/v1/tasks/{task_id}")
def legacy_get_task(
    task_id: str,
    store: JobStore = Depends(get_store),
) -> dict[str, Any]:
    record = store.get_job(task_id)
    if record is None:
        raise ApiError(
            status_code=status.HTTP_404_NOT_FOUND,
            code="not_found",
            message=f"Task '{task_id}' not found.",
        )
    return _adapt_job_for_debug_ui(record)


@router.post("/api/v1/load-sample")
def legacy_load_sample(
    sample_name: str,
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_store),
    runner: JobRunner = Depends(get_runner),
) -> dict[str, Any]:
    if settings.sample_dir is None or not settings.sample_dir.is_dir():
        raise ApiError(
            status_code=status.HTTP_404_NOT_FOUND,
            code="not_found",
            message="SCORING_SAMPLE_DIR is not configured.",
        )

    safe_name = Path(sample_name).name
    try:
        ext = validate_video_extension(safe_name)
    except MediaValidationError as exc:
        raise ApiError(
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
        ) from exc

    source_path = (settings.sample_dir / safe_name).resolve()
    sample_root = settings.sample_dir.resolve()
    if sample_root not in source_path.parents or not source_path.is_file():
        raise ApiError(
            status_code=status.HTTP_404_NOT_FOUND,
            code="not_found",
            message=f"Sample video '{safe_name}' not found in SCORING_SAMPLE_DIR.",
        )

    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    target_path = settings.uploads_dir / f"{uuid.uuid4().hex}{ext}"
    shutil.copyfile(source_path, target_path)

    job_id = f"smp_{uuid.uuid4().hex[:12]}"
    record, _created = store.create_or_get_job(
        job_id=job_id,
        task_id="simple-suturing",
        video_path=target_path,
        original_filename=safe_name,
    )
    runner.submit(record.job_id)
    return {
        "code": 200,
        "task_id": record.job_id,
        "status_url": f"/api/v1/tasks/{record.job_id}",
    }
