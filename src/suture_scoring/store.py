"""Thread-safe SQLite-backed job store with idempotency, monotonic progress, and restart recovery."""

from __future__ import annotations

import json
import math
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from suture_scoring.media import safe_delete_file
from suture_scoring.schemas import (
    STAGE_ORDER,
    ErrorBody,
    JobStatus,
    JobStatusResponse,
    ScoringResultV1,
    StageName,
)

TERMINAL_STATUSES: frozenset[JobStatus] = frozenset({"succeeded", "failed", "cancelled"})


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


@dataclass(slots=True)
class JobRecord:
    job_id: str
    task_id: str
    status: JobStatus
    progress: float
    stage: StageName | None
    stage_message: str | None
    video_path: Path | None
    original_filename: str | None
    sha256: str | None
    client_duration_seconds: float | None
    options: dict[str, Any]
    result: ScoringResultV1 | None
    error: ErrorBody | None
    created_at: str
    updated_at: str

    def to_status_response(self) -> JobStatusResponse:
        return JobStatusResponse(
            jobId=self.job_id,
            status=self.status,
            progress=round(self.progress, 4),
            stage=self.stage,
            stageMessage=self.stage_message,
            createdAt=self.created_at,
            updatedAt=self.updated_at,
            result=self.result,
            error=self.error,
        )


class JobStore:
    """Persistent SQLite job registry safe for concurrent FastAPI + worker thread access."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=30.0,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress REAL NOT NULL DEFAULT 0.0,
                    stage TEXT,
                    stage_message TEXT,
                    video_path TEXT,
                    original_filename TEXT,
                    sha256 TEXT,
                    client_duration_seconds REAL,
                    options_json TEXT NOT NULL DEFAULT '{}',
                    result_json TEXT,
                    error_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_status_updated ON jobs (status, updated_at);"
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> JobRecord:
        result = (
            ScoringResultV1.model_validate_json(row["result_json"])
            if row["result_json"]
            else None
        )
        error = ErrorBody.model_validate_json(row["error_json"]) if row["error_json"] else None
        options = json.loads(row["options_json"]) if row["options_json"] else {}
        return JobRecord(
            job_id=row["job_id"],
            task_id=row["task_id"],
            status=row["status"],
            progress=float(row["progress"]),
            stage=row["stage"],
            stage_message=row["stage_message"],
            video_path=Path(row["video_path"]) if row["video_path"] else None,
            original_filename=row["original_filename"],
            sha256=row["sha256"],
            client_duration_seconds=row["client_duration_seconds"],
            options=options,
            result=result,
            error=error,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?;",
                (job_id,),
            ).fetchone()
            return self._row_to_record(row) if row is not None else None

    def create_or_get_job(
        self,
        *,
        job_id: str,
        task_id: str,
        video_path: Path,
        original_filename: str | None = None,
        sha256: str | None = None,
        client_duration_seconds: float | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[JobRecord, bool]:
        """Atomically create a new queued job or return the existing job for idempotency."""
        with self._lock:
            existing = self.get_job(job_id)
            if existing is not None:
                return existing, False

            now = utc_now_iso()
            options_json = json.dumps(options or {}, ensure_ascii=False)
            clean_duration = (
                float(client_duration_seconds)
                if (
                    client_duration_seconds is not None
                    and not isinstance(client_duration_seconds, bool)
                    and isinstance(client_duration_seconds, (int, float))
                    and math.isfinite(client_duration_seconds)
                    and client_duration_seconds >= 0.0
                )
                else None
            )
            self._conn.execute(
                """
                INSERT INTO jobs (
                    job_id, task_id, status, progress, stage, stage_message,
                    video_path, original_filename, sha256, client_duration_seconds,
                    options_json, result_json, error_json, created_at, updated_at
                )
                VALUES (?, ?, 'queued', 0.0, NULL, NULL, ?, ?, ?, ?, ?, NULL, NULL, ?, ?);
                """,
                (
                    job_id,
                    task_id,
                    str(video_path),
                    original_filename,
                    sha256,
                    clean_duration,
                    options_json,
                    now,
                    now,
                ),
            )
            self._conn.commit()
            created = self.get_job(job_id)
            assert created is not None
            return created, True

    def mark_running(
        self,
        job_id: str,
        *,
        stage: StageName = "verify",
        stage_message: str | None = None,
        progress: float = 0.02,
    ) -> bool:
        with self._lock:
            record = self.get_job(job_id)
            if record is None or record.status != "queued":
                return False

            next_progress = self._monotonic_progress(record.progress, progress)
            next_stage = self._monotonic_stage(record.stage, stage)
            now = utc_now_iso()
            self._conn.execute(
                """
                UPDATE jobs
                SET status = 'running', progress = ?, stage = ?, stage_message = ?, updated_at = ?
                WHERE job_id = ? AND status = 'queued';
                """,
                (next_progress, next_stage, stage_message, now, job_id),
            )
            self._conn.commit()
            return True

    def update_progress(
        self,
        job_id: str,
        *,
        progress: float,
        stage: StageName | None = None,
        stage_message: str | None = None,
    ) -> bool:
        """Update job progress monotonically; ignores updates for terminal jobs."""
        with self._lock:
            record = self.get_job(job_id)
            if record is None or record.status in TERMINAL_STATUSES:
                return False

            next_progress = self._monotonic_progress(record.progress, progress)
            next_stage = self._monotonic_stage(record.stage, stage)
            next_message = stage_message if stage_message is not None else record.stage_message
            now = utc_now_iso()
            self._conn.execute(
                """
                UPDATE jobs
                SET progress = ?, stage = ?, stage_message = ?, updated_at = ?
                WHERE job_id = ? AND status IN ('queued', 'running');
                """,
                (next_progress, next_stage, next_message, now, job_id),
            )
            self._conn.commit()
            return True

    def mark_succeeded(self, job_id: str, result: ScoringResultV1) -> bool:
        with self._lock:
            record = self.get_job(job_id)
            if record is None or record.status in TERMINAL_STATUSES:
                return False

            now = utc_now_iso()
            self._conn.execute(
                """
                UPDATE jobs
                SET status = 'succeeded',
                    progress = 1.0,
                    stage = 'score_dimensions',
                    stage_message = 'Scoring completed',
                    result_json = ?,
                    error_json = NULL,
                    updated_at = ?
                WHERE job_id = ? AND status IN ('queued', 'running');
                """,
                (result.model_dump_json(exclude_none=True), now, job_id),
            )
            self._conn.commit()
            return True

    def mark_failed(self, job_id: str, error: ErrorBody) -> bool:
        with self._lock:
            record = self.get_job(job_id)
            if record is None or record.status in TERMINAL_STATUSES:
                return False

            now = utc_now_iso()
            self._conn.execute(
                """
                UPDATE jobs
                SET status = 'failed',
                    stage_message = ?,
                    result_json = NULL,
                    error_json = ?,
                    updated_at = ?
                WHERE job_id = ? AND status IN ('queued', 'running');
                """,
                (error.userMessage or error.message, error.model_dump_json(exclude_none=True), now, job_id),
            )
            self._conn.commit()
            return True

    def cancel_job(self, job_id: str) -> tuple[JobRecord | None, Path | None]:
        """Cancel an active job (or detach video on any job) and return the video path to delete."""
        with self._lock:
            record = self.get_job(job_id)
            if record is None:
                return None, None

            video_to_delete = record.video_path
            now = utc_now_iso()
            if record.status in {"queued", "running"}:
                self._conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'cancelled',
                        stage_message = 'Cancelled by client',
                        video_path = NULL,
                        updated_at = ?
                    WHERE job_id = ?;
                    """,
                    (now, job_id),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE jobs
                    SET video_path = NULL,
                        updated_at = ?
                    WHERE job_id = ?;
                    """,
                    (now, job_id),
                )
            self._conn.commit()
            updated = self.get_job(job_id)
            return updated, video_to_delete

    def is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT status FROM jobs WHERE job_id = ?;",
                (job_id,),
            ).fetchone()
            return row is not None and row["status"] == "cancelled"

    def recover_incomplete_jobs(self) -> list[JobRecord]:
        """Recover queued/running jobs after a process restart.

        - Jobs whose uploaded video still exists are reset to 'queued' (preserving monotonic
          progress) and returned so the worker pool can resume them.
        - Jobs whose uploaded video is missing are marked 'failed' (retryable=True).
        """
        recoverable: list[JobRecord] = []
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM jobs WHERE status IN ('queued', 'running') ORDER BY created_at ASC;"
            ).fetchall()
            now = utc_now_iso()
            for row in rows:
                record = self._row_to_record(row)
                if record.video_path is not None and record.video_path.is_file():
                    if record.status == "running":
                        self._conn.execute(
                            """
                            UPDATE jobs
                            SET status = 'queued',
                                stage_message = 'Re-queued after service restart',
                                updated_at = ?
                            WHERE job_id = ?;
                            """,
                            (now, record.job_id),
                        )
                    refreshed = self.get_job(record.job_id)
                    if refreshed is not None:
                        recoverable.append(refreshed)
                else:
                    err = ErrorBody(
                        code="internal_error",
                        message="Service restarted before job completed and uploaded video is no longer available.",
                        userMessage="The scoring service restarted while processing your video. Please retry.",
                        retryable=True,
                    )
                    self._conn.execute(
                        """
                        UPDATE jobs
                        SET status = 'failed',
                            error_json = ?,
                            updated_at = ?
                        WHERE job_id = ?;
                        """,
                        (err.model_dump_json(exclude_none=True), now, record.job_id),
                    )
            self._conn.commit()
        return recoverable

    def queue_stats(self) -> tuple[int, int]:
        """Return (queued_count, running_count)."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT status, COUNT(*) AS cnt
                FROM jobs
                WHERE status IN ('queued', 'running')
                GROUP BY status;
                """
            ).fetchall()
            counts = {row["status"]: int(row["cnt"]) for row in rows}
            return counts.get("queued", 0), counts.get("running", 0)

    def cleanup_expired_videos(self, retention_days: int) -> int:
        """Delete stored video files for terminal jobs older than retention_days."""
        if retention_days < 0:
            return 0
        cutoff = (
            (datetime.now(timezone.utc) - timedelta(days=retention_days))
            .replace(microsecond=0)
            .isoformat()
            .replace("+00:00", "Z")
        )
        removed = 0
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT job_id, video_path
                FROM jobs
                WHERE status IN ('succeeded', 'failed', 'cancelled')
                  AND video_path IS NOT NULL
                  AND updated_at <= ?;
                """,
                (cutoff,),
            ).fetchall()
            for row in rows:
                safe_delete_file(row["video_path"])
                self._conn.execute(
                    "UPDATE jobs SET video_path = NULL WHERE job_id = ?;",
                    (row["job_id"],),
                )
                removed += 1
            if removed:
                self._conn.commit()
        return removed

    @staticmethod
    def _monotonic_progress(current: float, candidate: Any) -> float:
        base = current if math.isfinite(current) and 0.0 <= current <= 1.0 else 0.0
        if (
            isinstance(candidate, bool)
            or not isinstance(candidate, (int, float))
            or not math.isfinite(candidate)
        ):
            return base
        return max(base, min(1.0, max(0.0, float(candidate))))

    @staticmethod
    def _monotonic_stage(
        current: StageName | None,
        candidate: StageName | None,
    ) -> StageName | None:
        if candidate is None or candidate not in STAGE_ORDER:
            return current
        if current is None or current not in STAGE_ORDER:
            return candidate
        if STAGE_ORDER[candidate] >= STAGE_ORDER[current]:
            return candidate
        return current
