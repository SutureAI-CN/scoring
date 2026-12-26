"""Hardening regression tests for JobStore, media processing, and /v1/jobs boundaries."""

from __future__ import annotations

import io
import json
import math
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from suture_scoring.main import create_app
from suture_scoring.media import (
    MediaProcessingError,
    extract_frames,
    probe_video,
    sanitize_filename,
    save_uploaded_stream,
)
from suture_scoring.schemas import DimensionScore, ModelInfo, ScoringResultV1
from suture_scoring.store import JobStore
from tests.conftest import make_test_settings, mock_media_extraction


def test_job_store_guards_non_finite_progress_unknown_stage_and_expired_cleanup(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "jobs.db"
    v_active = tmp_path / "active.mp4"
    v_expired = tmp_path / "expired.mp4"
    v_active.write_bytes(b"active")
    v_expired.write_bytes(b"expired")

    store = JobStore(db_path)
    try:
        rec, created = store.create_or_get_job(
            job_id="job_guard_1",
            task_id="simple-suturing",
            video_path=v_active,
            client_duration_seconds=math.nan,
        )
        assert created is True
        assert rec.client_duration_seconds is None

        assert store.mark_running("job_guard_1", stage="verify", progress=0.25) is True

        # Non-finite / bool / invalid progress and unknown stage must never crash or corrupt DB
        for bad_prog in (math.nan, math.inf, -math.inf, True, False, None, "0.8"):
            assert store.update_progress(
                "job_guard_1",
                progress=bad_prog,  # type: ignore[arg-type]
                stage="nonexistent_stage",  # type: ignore[arg-type]
            ) is True

        snap = store.get_job("job_guard_1")
        assert snap is not None
        assert snap.progress == pytest.approx(0.25)
        assert snap.stage == "verify"
        assert snap.to_status_response().progress == pytest.approx(0.25)

        # Terminal job cancelled via DELETE detaches video without mutating 'succeeded' -> 'cancelled'
        store.create_or_get_job(
            job_id="job_done_1",
            task_id="simple-suturing",
            video_path=v_expired,
        )
        result = ScoringResultV1(
            schemaVersion=1,
            overallScore=80,
            confidence=0.8,
            completed=True,
            durationSeconds=10.0,
            dimensions=[DimensionScore(key="efficiency", score=80)],
            events=[],
            notes=[],
            model=ModelInfo(name="test", version="0.1.0"),
        )
        assert store.mark_succeeded("job_done_1", result) is True
        # Force old updated_at to verify cleanup_expired_videos only deletes expired terminal files
        store._conn.execute(
            "UPDATE jobs SET updated_at = '2020-01-01T00:00:00Z' WHERE job_id = 'job_done_1';"
        )
        store._conn.commit()

        removed = store.cleanup_expired_videos(retention_days=7)
        assert removed == 1
        assert not v_expired.exists()
        assert v_active.exists()
        done_after = store.get_job("job_done_1")
        assert done_after is not None
        assert done_after.status == "succeeded"
        assert done_after.video_path is None
    finally:
        store.close()


def test_media_probe_and_extract_frames_edge_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"mp4-placeholder")

    # Filename sanitization strips Windows/POSIX paths and control chars
    assert sanitize_filename(r"C:\Users\alice\clip.mp4") == "clip.mp4"
    assert sanitize_filename("../../bad/dir/run\r\n.mov") == "run.mov"
    assert sanitize_filename("../..") == ""

    # save_uploaded_stream rejects non-positive max_bytes
    for bad_max in (0, -10, True):
        with pytest.raises(ValueError, match="max_bytes"):
            save_uploaded_stream(
                io.BytesIO(b"abc"),
                tmp_path / "uploads",
                original_filename="ok.mp4",
                max_bytes=bad_max,  # type: ignore[arg-type]
            )

    # probe_video handles non-object JSON cleanly as MediaProcessingError
    monkeypatch.setattr(
        "suture_scoring.media.subprocess.run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout="[]", stderr=""),
    )
    with pytest.raises(MediaProcessingError) as exc_non_obj:
        probe_video(video, "ffprobe")
    assert exc_non_obj.value.code == "unsupported_format"

    # probe_video tolerates "N/A" width/height without crashing ValueError
    monkeypatch.setattr(
        "suture_scoring.media.subprocess.run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps(
                {
                    "format": {"duration": "15.2"},
                    "streams": [{"codec_type": "video", "width": "N/A", "height": 0}],
                }
            ),
            stderr="",
        ),
    )
    meta = probe_video(video, "ffprobe")
    assert meta.duration_seconds == 15.2
    assert meta.width is None
    assert meta.height is None

    # extract_frames rejects non-finite/non-positive fps and invalid scale_width
    for bad_fps in (0.0, -1.0, math.nan, math.inf, -math.inf, True):
        with pytest.raises(ValueError, match="fps"):
            extract_frames(video, tmp_path / "f", fps=bad_fps, ffmpeg_path="ffmpeg")  # type: ignore[arg-type]
    for bad_width in (0, -640, True):
        with pytest.raises(ValueError, match="scale_width"):
            extract_frames(
                video,
                tmp_path / "f",
                fps=1.0,
                ffmpeg_path="ffmpeg",
                scale_width=bad_width,  # type: ignore[arg-type]
            )


def test_post_jobs_rejects_invalid_duration_sanitizes_filename_and_cleans_up_on_store_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sample_vlm_engine,
) -> None:
    mock_media_extraction(monkeypatch, duration_seconds=10.0)
    settings = make_test_settings(tmp_path)
    app = create_app(settings=settings, engine=sample_vlm_engine)

    with TestClient(app) as client:
        for idx, bad_dur in enumerate(("nan", "inf", "-5.0")):
            resp = client.post(
                "/v1/jobs",
                data={
                    "jobId": f"dur_bad_{idx:02d}",
                    "taskId": "simple-suturing",
                    "durationSeconds": bad_dur,
                },
                files={"video": ("clip.mp4", b"fake-video", "video/mp4")},
            )
            assert resp.status_code == 400
            assert resp.json()["error"]["code"] == "bad_request"
        assert list(settings.uploads_dir.iterdir()) == []

        # Windows client filename is sanitized before persisting in store
        ok_resp = client.post(
            "/v1/jobs",
            data={"jobId": "win_name_01", "taskId": "simple-suturing"},
            files={"video": (r"C:\Users\student\attempt.mp4", b"fake-video", "video/mp4")},
        )
        assert ok_resp.status_code == 202
        rec = app.state.store.get_job("win_name_01")
        assert rec is not None
        assert rec.original_filename == "attempt.mp4"

        # If store.create_or_get_job fails unexpectedly, uploaded file must be cleaned up
        before_uploads = set(settings.uploads_dir.iterdir())

        def boom(*_args, **_kwargs):
            raise RuntimeError("sqlite busy")

        monkeypatch.setattr(app.state.store, "create_or_get_job", boom)
        with pytest.raises(RuntimeError, match="sqlite busy"):
            client.post(
                "/v1/jobs",
                data={"jobId": "store_boom_01", "taskId": "simple-suturing"},
                files={"video": ("orphan.mp4", b"orphan-video", "video/mp4")},
            )
        assert set(settings.uploads_dir.iterdir()) == before_uploads
