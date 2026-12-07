"""Unit tests for SQLite JobStore, EngineRegistry, and env Settings."""

from __future__ import annotations

from pathlib import Path

import pytest

from suture_scoring.config import Settings
from suture_scoring.engines.registry import EngineRegistry, build_default_registry
from suture_scoring.schemas import DimensionScore, ErrorBody, ModelInfo, ScoringResultV1
from suture_scoring.store import JobStore


def test_job_store_monotonic_progress_and_restart_recovery(tmp_path: Path) -> None:
    db_path = tmp_path / "jobs.db"
    video_ok = tmp_path / "ok.mp4"
    video_ok.write_bytes(b"video")

    store = JobStore(db_path)
    try:
        rec, created = store.create_or_get_job(
            job_id="job_recover_1",
            task_id="simple-suturing",
            video_path=video_ok,
        )
        assert created is True
        assert rec.status == "queued"

        # Idempotent create returns existing record
        rec2, created2 = store.create_or_get_job(
            job_id="job_recover_1",
            task_id="simple-suturing",
            video_path=tmp_path / "other.mp4",
        )
        assert created2 is False
        assert rec2.video_path == video_ok

        # Monotonic progress and stage enforcement
        assert store.mark_running("job_recover_1", stage="verify", progress=0.10) is True
        assert store.update_progress("job_recover_1", progress=0.50, stage="segment_steps") is True
        # Attempt to regress progress and stage
        assert store.update_progress("job_recover_1", progress=0.20, stage="verify") is True
        current = store.get_job("job_recover_1")
        assert current is not None
        assert current.progress == 0.50
        assert current.stage == "segment_steps"

        # Add second running job whose video was deleted before restart
        missing_video = tmp_path / "missing.mp4"
        store.create_or_get_job(
            job_id="job_missing_2",
            task_id="simple-suturing",
            video_path=missing_video,
        )
        store.mark_running("job_missing_2", stage="verify", progress=0.15)
    finally:
        store.close()

    # Re-open store simulating process restart
    reopened = JobStore(db_path)
    try:
        recoverable = reopened.recover_incomplete_jobs()
        assert [r.job_id for r in recoverable] == ["job_recover_1"]
        assert recoverable[0].status == "queued"
        assert recoverable[0].progress == 0.50  # monotonic progress preserved

        failed_rec = reopened.get_job("job_missing_2")
        assert failed_rec is not None
        assert failed_rec.status == "failed"
        assert failed_rec.error is not None
        assert failed_rec.error.retryable is True

        # Terminal jobs ignore subsequent progress/result updates
        result = ScoringResultV1(
            schemaVersion=1,
            overallScore=75,
            confidence=0.6,
            completed=True,
            durationSeconds=12.0,
            dimensions=[DimensionScore(key="efficiency", score=75)],
            events=[],
            notes=[],
            model=ModelInfo(name="test", version="0.1.0"),
        )
        assert reopened.mark_succeeded("job_missing_2", result) is False
        assert reopened.mark_failed("job_missing_2", ErrorBody(code="x", message="y")) is False
    finally:
        reopened.close()


def test_engine_registry_defaults_and_extensibility() -> None:
    registry = build_default_registry()
    assert "vlm_events" in registry.list_engines()
    engine = registry.get("vlm_events")
    assert engine.name == "vlm-events-scorer"

    with pytest.raises(KeyError):
        registry.get("nonexistent_engine")

    custom = EngineRegistry()
    custom.register("custom_phase", lambda: engine)
    assert custom.get("custom_phase") is engine


def test_settings_from_env_and_dotenv_precedence(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "SCORING_API_KEY=from-file",
                "SCORING_ENABLE_DEBUG_UI=true",
                "VLM_EXTRACTION_FPS=2.5",
                "VLM_API_BASE_URL=https://file.example/v1",
            ]
        ),
        encoding="utf-8",
    )

    # Explicit environment overrides .env file
    settings = Settings.from_env(
        environ={"SCORING_API_KEY": "from-env", "VLM_MODEL": "my-vlm"},
        env_file=env_file,
    )
    assert settings.api_key == "from-env"
    assert settings.enable_debug_ui is True
    assert settings.vlm_extraction_fps == 2.5
    assert settings.vlm_api_base_url == "https://file.example/v1"
    assert settings.vlm_model == "my-vlm"

    # Defaults contain no hardcoded personal paths, API keys, or upstream URLs
    clean_defaults = Settings.from_env(environ={}, env_file=None)
    assert clean_defaults.api_key is None
    assert clean_defaults.vlm_api_base_url == ""
    assert clean_defaults.vlm_api_key == ""
    assert clean_defaults.enable_debug_ui is False
    assert clean_defaults.vlm_extraction_fps == 1.0


def test_media_probe_and_extract_frames_uses_configured_fps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    import subprocess
    from suture_scoring.media import MediaProcessingError, extract_frames, probe_video

    video_path = tmp_path / "sample.mp4"
    video_path.write_bytes(b"mp4-placeholder")

    recorded_cmds: list[list[str]] = []

    def fake_run(cmd, capture_output=True, text=True, check=False, timeout=None):
        recorded_cmds.append(list(cmd))
        if cmd[0] == "ffprobe":
            stdout = json.dumps(
                {
                    "format": {"duration": "12.5"},
                    "streams": [{"codec_type": "video", "width": 1920, "height": 1080}],
                }
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")
        # ffmpeg: write 13 fake frames matching pattern directory
        out_dir = Path(cmd[-1]).parent
        for i in range(1, 14):
            (out_dir / f"frame_{i:06d}.jpg").write_bytes(b"\xff\xd8\xff\xd9")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("suture_scoring.media.subprocess.run", fake_run)

    meta = probe_video(video_path, "ffprobe")
    assert meta.duration_seconds == 12.5
    assert meta.width == 1920
    assert meta.height == 1080

    frames = extract_frames(
        video_path,
        tmp_path / "frames",
        fps=1.0,
        ffmpeg_path="ffmpeg",
        duration_seconds=meta.duration_seconds,
    )
    assert len(frames) == 13
    assert frames[0].timestamp_sec == 0.0
    assert frames[-1].timestamp_sec == 12.0

    ffmpeg_cmd = recorded_cmds[1]
    vf_idx = ffmpeg_cmd.index("-vf") + 1
    assert ffmpeg_cmd[vf_idx].startswith("fps=1,")

    # Missing binary raises structured MediaProcessingError
    with pytest.raises(MediaProcessingError) as exc_info:
        probe_video(video_path, None)
    assert exc_info.value.code == "internal_error"
    assert exc_info.value.retryable is False

