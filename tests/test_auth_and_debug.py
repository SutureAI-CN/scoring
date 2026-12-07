"""Tests for optional Bearer authentication and optional debug UI mounting."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from suture_scoring.main import create_app
from tests.conftest import make_test_settings, mock_media_extraction


def test_bearer_auth_disabled_when_unset(tmp_path: Path, sample_vlm_engine) -> None:
    settings = make_test_settings(tmp_path, api_key=None)
    app = create_app(settings=settings, engine=sample_vlm_engine)

    with TestClient(app) as client:
        assert client.get("/v1/capabilities").status_code == 200


def test_bearer_auth_enforced_when_configured(tmp_path: Path, sample_vlm_engine) -> None:
    settings = make_test_settings(tmp_path, api_key="super-secret-token")
    app = create_app(settings=settings, engine=sample_vlm_engine)

    with TestClient(app) as client:
        # Health stays accessible for probes
        assert client.get("/v1/health").status_code == 200

        # Missing Authorization header -> 401 unauthorized
        r = client.get("/v1/capabilities")
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "unauthorized"

        # Wrong token -> 401 unauthorized
        r = client.post(
            "/v1/jobs",
            headers={"Authorization": "Bearer wrong-token"},
            data={"jobId": "auth_job_01", "taskId": "simple-suturing"},
            files={"video": ("clip.mp4", b"data", "video/mp4")},
        )
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "unauthorized"

        # Valid Bearer token -> authorized
        r = client.get(
            "/v1/capabilities",
            headers={"Authorization": "Bearer super-secret-token"},
        )
        assert r.status_code == 200


def test_debug_ui_disabled_by_default(tmp_path: Path, sample_vlm_engine) -> None:
    settings = make_test_settings(tmp_path, enable_debug_ui=False)
    app = create_app(settings=settings, engine=sample_vlm_engine)

    with TestClient(app) as client:
        assert client.get("/debug").status_code == 404
        assert client.get("/uploads/anything.mp4").status_code == 404
        assert (
            client.post(
                "/api/v1/analyze-video",
                files={"file": ("clip.mp4", b"video", "video/mp4")},
            ).status_code
            == 404
        )
        assert client.get("/api/v1/tasks/abc123").status_code == 404


def test_debug_ui_enabled_and_legacy_adapter_works(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sample_vlm_engine,
) -> None:
    mock_media_extraction(monkeypatch, duration_seconds=20.0)
    sample_dir = tmp_path / "samples"
    sample_dir.mkdir()
    (sample_dir / "demo.mp4").write_bytes(b"sample-video-bytes")

    settings = make_test_settings(
        tmp_path,
        enable_debug_ui=True,
        sample_dir=sample_dir,
    )
    app = create_app(settings=settings, engine=sample_vlm_engine)

    with TestClient(app) as client:
        debug_page = client.get("/debug")
        assert debug_page.status_code == 200
        assert "SutureAI" in debug_page.text

        upload_resp = client.post(
            "/api/v1/analyze-video",
            files={"file": ("clip.mp4", b"video-bytes", "video/mp4")},
        )
        assert upload_resp.status_code == 200
        task_id = upload_resp.json()["task_id"]

        deadline = time.monotonic() + 5.0
        task_body = None
        while time.monotonic() < deadline:
            poll = client.get(f"/api/v1/tasks/{task_id}")
            assert poll.status_code == 200
            task_body = poll.json()
            if task_body["status"] in {"completed", "failed"}:
                break
            time.sleep(0.02)

        assert task_body is not None
        assert task_body["status"] == "completed"
        assert task_body["video_url"].startswith("/uploads/")
        assert len(task_body["result"]["events"]) >= 4
        assert any(e["type"] == "问题" for e in task_body["result"]["events"])

        # Sample loader works from configured SCORING_SAMPLE_DIR and blocks traversal
        sample_resp = client.post("/api/v1/load-sample", params={"sample_name": "demo.mp4"})
        assert sample_resp.status_code == 200
        assert sample_resp.json()["task_id"].startswith("smp_")

        missing_resp = client.post(
            "/api/v1/load-sample", params={"sample_name": "../outside.mp4"}
        )
        assert missing_resp.status_code == 404
