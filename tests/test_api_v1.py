"""Contract tests for `/v1/health`, `/v1/capabilities`, and `/v1/jobs`."""

from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from suture_scoring.engines.base import TASK_DIMENSIONS, AnalysisContext, ScoringEngine
from suture_scoring.main import create_app
from suture_scoring.schemas import DimensionScore, ModelInfo, ScoringResultV1
from tests.conftest import make_test_settings, mock_media_extraction, poll_until_terminal


def test_health_and_capabilities(tmp_path: Path, sample_vlm_engine) -> None:
    settings = make_test_settings(tmp_path)
    app = create_app(settings=settings, engine=sample_vlm_engine)

    with TestClient(app) as client:
        health_resp = client.get("/v1/health")
        assert health_resp.status_code == 200
        health = health_resp.json()
        assert health["status"] == "ok"
        assert health["engine"] == "vlm_events"
        assert health["model"] == {"name": "vlm-events-scorer", "version": "0.2.0"}
        assert health["modelLoaded"] is True
        assert health["queueLength"] == 0
        assert health["runningJobs"] == 0
        assert health["ffmpegAvailable"] is True
        assert health["ffprobeAvailable"] is True

        cap_resp = client.get("/v1/capabilities")
        assert cap_resp.status_code == 200
        cap = cap_resp.json()
        assert cap["schemaVersions"] == [1]
        assert cap["maxVideoBytes"] == settings.max_video_bytes
        assert cap["maxDurationSeconds"] == settings.max_duration_seconds
        task_map = {t["taskId"]: t["dimensions"] for t in cap["tasks"]}
        assert task_map == TASK_DIMENSIONS


def test_post_jobs_validation_errors(tmp_path: Path, sample_vlm_engine) -> None:
    settings = make_test_settings(tmp_path, max_video_bytes=64)
    app = create_app(settings=settings, engine=sample_vlm_engine)

    with TestClient(app) as client:
        # 422 unsupported_task
        r = client.post(
            "/v1/jobs",
            data={"jobId": "job0001", "taskId": "unknown-task"},
            files={"video": ("clip.mp4", b"fake-video-bytes", "video/mp4")},
        )
        assert r.status_code == 422
        assert r.json()["error"]["code"] == "unsupported_task"
        assert r.json()["error"]["retryable"] is False

        # 415 unsupported_format
        r = client.post(
            "/v1/jobs",
            data={"jobId": "job0002", "taskId": "simple-suturing"},
            files={"video": ("notes.txt", b"not-a-video", "text/plain")},
        )
        assert r.status_code == 415
        assert r.json()["error"]["code"] == "unsupported_format"

        # 413 video_too_large
        r = client.post(
            "/v1/jobs",
            data={"jobId": "job0003", "taskId": "simple-suturing"},
            files={"video": ("large.mp4", b"x" * 128, "video/mp4")},
        )
        assert r.status_code == 413
        assert r.json()["error"]["code"] == "video_too_large"
        assert list(settings.uploads_dir.iterdir()) == []

        # 400 invalid jobId (path traversal / illegal characters)
        r = client.post(
            "/v1/jobs",
            data={"jobId": "../evil", "taskId": "simple-suturing"},
            files={"video": ("clip.mp4", b"fake-video", "video/mp4")},
        )
        assert r.status_code == 400
        assert r.json()["error"]["code"] == "bad_request"

        # 400 invalid options JSON
        r = client.post(
            "/v1/jobs",
            data={"jobId": "job0004", "taskId": "simple-suturing", "options": "{broken"},
            files={"video": ("clip.mp4", b"fake-video", "video/mp4")},
        )
        assert r.status_code == 400
        assert r.json()["error"]["code"] == "bad_request"

        # 400 sha256 mismatch
        r = client.post(
            "/v1/jobs",
            data={"jobId": "job0005", "taskId": "simple-suturing", "sha256": "0" * 64},
            files={"video": ("clip.mp4", b"fake-video", "video/mp4")},
        )
        assert r.status_code == 400
        assert r.json()["error"]["code"] == "bad_request"

        # 404 unknown jobId
        r = client.get("/v1/jobs/doesnotexist")
        assert r.status_code == 404
        assert r.json()["error"]["code"] == "not_found"


def test_post_jobs_lifecycle_idempotency_and_safe_filename(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sample_vlm_engine,
) -> None:
    extract_calls = mock_media_extraction(monkeypatch, duration_seconds=20.0)
    settings = make_test_settings(tmp_path)
    app = create_app(settings=settings, engine=sample_vlm_engine)

    video_bytes = b"fake-mp4-stream-content"
    digest = hashlib.sha256(video_bytes).hexdigest()

    with TestClient(app) as client:
        # Submit with traversal filename to verify UUID sanitization
        first = client.post(
            "/v1/jobs",
            data={
                "jobId": "e7bd7c1d000011112222333344445555",
                "taskId": "simple-suturing",
                "durationSeconds": "20.0",
                "sha256": digest,
                "options": '{"fps": 1}',
            },
            files={"video": ("../../escape/evil.mp4", video_bytes, "video/mp4")},
        )
        assert first.status_code == 202
        first_body = first.json()
        assert first_body["jobId"] == "e7bd7c1d000011112222333344445555"
        assert first_body["status"] in {"queued", "running", "succeeded"}

        # Idempotent re-submission returns same job without re-running or duplicating upload
        second = client.post(
            "/v1/jobs",
            data={
                "jobId": "e7bd7c1d000011112222333344445555",
                "taskId": "simple-suturing",
            },
            files={"video": ("retry.mp4", video_bytes, "video/mp4")},
        )
        assert second.status_code == 202
        assert second.json()["jobId"] == first_body["jobId"]
        assert second.json()["createdAt"] == first_body["createdAt"]

        final = poll_until_terminal(client, first_body["jobId"])
        assert final["status"] == "succeeded"
        assert final["progress"] == 1.0
        assert final["stage"] == "score_dimensions"
        assert final["error"] is None

        # Strict schemaVersion == 1 validation (also verifies no extra fields like 'narrative')
        result = ScoringResultV1.model_validate(final["result"])
        assert result.schemaVersion == 1
        assert result.durationSeconds == 20.0
        assert result.completed is True
        assert [d.key for d in result.dimensions] == TASK_DIMENSIONS["simple-suturing"]
        assert any("preliminary v0 event-derived heuristics" in n for n in result.notes)

        codes = [e.code for e in result.events]
        assert "wrong_tool" in codes
        assert "threading_failed" in codes
        assert "threading_success" in codes
        assert "segment_complete" in codes
        wrong_tool_ev = next(e for e in result.events if e.code == "wrong_tool")
        assert wrong_tool_ev.severity == "error"
        assert wrong_tool_ev.labelZh == "左手拿错器械"
        assert wrong_tool_ev.impact is not None and wrong_tool_ev.impact > 0

        # Only 1 upload saved, with safe UUID name inside uploads_dir, and 1 extraction call at 1 FPS
        uploaded_files = list(settings.uploads_dir.iterdir())
        assert len(uploaded_files) == 1
        assert "evil" not in uploaded_files[0].name
        assert uploaded_files[0].suffix == ".mp4"
        assert len(extract_calls) == 1
        assert extract_calls[0]["fps"] == 1.0


def test_task_specific_dimensions_omit_inapplicable_ones(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sample_vlm_engine,
) -> None:
    mock_media_extraction(monkeypatch, duration_seconds=10.0)
    settings = make_test_settings(tmp_path)
    app = create_app(settings=settings, engine=sample_vlm_engine)

    with TestClient(app) as client:
        resp = client.post(
            "/v1/jobs",
            data={"jobId": "needle_job_01", "taskId": "needle-handling"},
            files={"video": ("clip.webm", b"webm-bytes", "video/webm")},
        )
        assert resp.status_code == 202
        final = poll_until_terminal(client, "needle_job_01")
        assert final["status"] == "succeeded"
        dims = [d["key"] for d in final["result"]["dimensions"]]
        assert dims == ["efficiency", "accuracy", "safety"]


class _BlockingEngine(ScoringEngine):
    name = "blocking-test-engine"
    version = "0.1.0"
    supported_tasks = TASK_DIMENSIONS

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()

    def analyze(self, ctx: AnalysisContext) -> ScoringResultV1:
        self.started.set()
        while not self.release.is_set():
            if ctx.is_cancelled():
                from suture_scoring.engines.base import JobCancelledError

                raise JobCancelledError()
            time.sleep(0.01)
        return ScoringResultV1(
            schemaVersion=1,
            overallScore=80,
            confidence=0.7,
            completed=True,
            durationSeconds=10.0,
            dimensions=[DimensionScore(key=k, score=80) for k in self.supported_tasks[ctx.task_id]],
            events=[],
            notes=[],
            model=ModelInfo(name=self.name, version=self.version),
            processingMs=10,
        )


def test_delete_job_cancels_and_deletes_uploaded_video(tmp_path: Path) -> None:
    settings = make_test_settings(tmp_path)
    engine = _BlockingEngine()
    app = create_app(settings=settings, engine=engine)

    with TestClient(app) as client:
        r = client.post(
            "/v1/jobs",
            data={"jobId": "cancel_job_01", "taskId": "simple-suturing"},
            files={"video": ("clip.mp4", b"video-data-to-delete", "video/mp4")},
        )
        assert r.status_code == 202
        assert engine.started.wait(timeout=3.0)
        assert len(list(settings.uploads_dir.iterdir())) == 1

        del_resp = client.delete("/v1/jobs/cancel_job_01")
        assert del_resp.status_code == 200
        assert del_resp.json()["status"] == "cancelled"

        # Uploaded file must be removed immediately on DELETE
        assert list(settings.uploads_dir.iterdir()) == []

        status_resp = client.get("/v1/jobs/cancel_job_01")
        assert status_resp.status_code == 200
        assert status_resp.json()["status"] == "cancelled"

        # Wait briefly so background thread exits cleanly
        engine.release.set()
        app.state.runner.wait_for_job("cancel_job_01", timeout=3.0)
        assert list(settings.temp_dir.iterdir()) == []
