"""Background worker pool executing scoring jobs with cancellation and cleanup."""

from __future__ import annotations

import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor

from suture_scoring.config import Settings
from suture_scoring.engines.base import (
    AnalysisContext,
    JobCancelledError,
    ScoringEngine,
    ScoringError,
)
from suture_scoring.media import safe_delete_dir, safe_delete_file
from suture_scoring.schemas import ErrorBody, StageName
from suture_scoring.store import JobRecord, JobStore

logger = logging.getLogger(__name__)


class JobRunner:
    """ThreadPool-backed asynchronous job executor."""

    def __init__(self, settings: Settings, store: JobStore, engine: ScoringEngine) -> None:
        self.settings = settings
        self.store = store
        self.engine = engine
        self._executor = ThreadPoolExecutor(
            max_workers=settings.max_concurrent_jobs,
            thread_name_prefix="scoring-worker",
        )
        self._lock = threading.Lock()
        self._futures: dict[str, Future[None]] = {}
        self._closed = False

    def start(self) -> int:
        """Recover incomplete jobs from previous runs and clean up expired video files."""
        self.store.cleanup_expired_videos(self.settings.retention_days)
        recoverable = self.store.recover_incomplete_jobs()
        for record in recoverable:
            self.submit(record.job_id)
        return len(recoverable)

    def shutdown(self, *, wait: bool = True) -> None:
        self._closed = True
        self._executor.shutdown(wait=wait, cancel_futures=not wait)

    def submit(self, job_id: str) -> None:
        with self._lock:
            if self._closed:
                return
            existing = self._futures.get(job_id)
            if existing is not None and not existing.done():
                return
            future = self._executor.submit(self._run_job, job_id)
            self._futures[job_id] = future
            future.add_done_callback(lambda _fut, jid=job_id: self._forget_future(jid))

    def _forget_future(self, job_id: str) -> None:
        with self._lock:
            self._futures.pop(job_id, None)

    def cancel_and_cleanup(self, job_id: str) -> JobRecord | None:
        """Cancel a job (if active) and immediately remove its uploaded video & temp files."""
        with self._lock:
            future = self._futures.get(job_id)
            if future is not None:
                future.cancel()

        record, video_path = self.store.cancel_job(job_id)
        if record is None:
            return None

        safe_delete_file(video_path)
        safe_delete_dir(self.settings.temp_dir / job_id)
        return record

    def wait_for_job(self, job_id: str, timeout: float = 10.0) -> None:
        """Wait for a submitted job's future to finish (useful in tests and graceful shutdown)."""
        with self._lock:
            future = self._futures.get(job_id)
        if future is not None:
            future.result(timeout=timeout)

    def _run_job(self, job_id: str) -> None:
        temp_dir = self.settings.temp_dir / job_id
        try:
            record = self.store.get_job(job_id)
            if record is None or record.status != "queued":
                return

            if record.video_path is None or not record.video_path.is_file():
                self.store.mark_failed(
                    job_id,
                    ErrorBody(
                        code="internal_error",
                        message=f"Uploaded video file missing for job {job_id}.",
                        userMessage="Uploaded video could not be found on server. Please retry.",
                        retryable=True,
                    ),
                )
                return

            if not self.store.mark_running(
                job_id,
                stage="verify",
                stage_message="Starting video verification",
                progress=0.02,
            ):
                return

            temp_dir.mkdir(parents=True, exist_ok=True)

            def report_progress(progress: float, stage: StageName, stage_message: str | None) -> None:
                self.store.update_progress(
                    job_id,
                    progress=progress,
                    stage=stage,
                    stage_message=stage_message,
                )

            ctx = AnalysisContext(
                job_id=record.job_id,
                task_id=record.task_id,
                video_path=record.video_path,
                temp_dir=temp_dir,
                settings=self.settings,
                options=dict(record.options),
                report_progress=report_progress,
                is_cancelled=lambda: self.store.is_cancelled(job_id),
            )

            result = self.engine.analyze(ctx)
            if not self.store.is_cancelled(job_id):
                self.store.mark_succeeded(job_id, result)
        except JobCancelledError:
            logger.info("Job %s stopped because it was cancelled.", job_id)
        except ScoringError as exc:
            logger.warning("Job %s failed with scoring error (%s): %s", job_id, exc.code, exc.message)
            if not self.store.is_cancelled(job_id):
                self.store.mark_failed(job_id, exc.to_error_body())
        except Exception as exc:  # pragma: no cover - defensive fallback
            logger.exception("Job %s failed with unexpected error", job_id)
            if not self.store.is_cancelled(job_id):
                self.store.mark_failed(
                    job_id,
                    ErrorBody(
                        code="internal_error",
                        message=f"Unexpected worker failure: {exc}",
                        userMessage="An unexpected internal error occurred while scoring this video. Please retry.",
                        retryable=True,
                    ),
                )
        finally:
            safe_delete_dir(temp_dir)
