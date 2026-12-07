"""Shared pytest fixtures for offline, deterministic API and engine tests."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import pytest
from fastapi.testclient import TestClient

from suture_scoring.config import Settings
from suture_scoring.engines.vlm_events import VlmEventsEngine
from suture_scoring.main import create_app
from suture_scoring.media import ExtractedFrame, VideoMetadata


class FakeHttpResponse:
    def __init__(self, status_code: int, payload: dict[str, Any] | None = None) -> None:
        self.status_code = status_code
        self._payload = payload or {}

    def json(self) -> dict[str, Any]:
        return self._payload


class FakeHttpClient:
    """Context-manager stub replacing `httpx.Client` for VLM calls."""

    def __init__(
        self,
        handler: Callable[[str, dict[str, str], dict[str, Any]], FakeHttpResponse],
    ) -> None:
        self._handler = handler

    def __enter__(self) -> "FakeHttpClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def post(
        self,
        url: str,
        *,
        headers: dict[str, str],
        json: dict[str, Any],
    ) -> FakeHttpResponse:
        return self._handler(url, headers, json)


def make_vlm_chat_response(items: list[dict[str, Any]]) -> FakeHttpResponse:
    return FakeHttpResponse(
        200,
        {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(items, ensure_ascii=False),
                    }
                }
            ]
        },
    )


def make_test_settings(tmp_path: Path, **overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "data_dir": tmp_path / "data",
        "ffmpeg_path": "fake-ffmpeg",
        "ffprobe_path": "fake-ffprobe",
        "max_video_bytes": 10 * 1024 * 1024,
        "max_duration_seconds": 600,
        "engine": "vlm_events",
        "enable_debug_ui": False,
        "vlm_api_base_url": "https://vlm.test/v1",
        "vlm_api_key": "test-vlm-key",
        "vlm_model": "test-vlm-model",
        "vlm_timeout_seconds": 5.0,
        "vlm_max_retries": 1,
        "vlm_extraction_fps": 1.0,
        "vlm_window_seconds": 10.0,
        "vlm_frames_per_window": 10,
        "vlm_retry_backoff_seconds": 0.0,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def mock_media_extraction(
    monkeypatch: pytest.MonkeyPatch,
    *,
    duration_seconds: float = 20.0,
) -> list[dict[str, Any]]:
    """Patch `probe_video` and `extract_frames` in `vlm_events` and record extraction calls."""
    calls: list[dict[str, Any]] = []

    def fake_probe(video_path: Path, ffprobe_path: str | None) -> VideoMetadata:
        return VideoMetadata(duration_seconds=duration_seconds, width=1920, height=1080)

    def fake_extract(
        video_path: Path,
        frames_dir: Path,
        *,
        fps: float,
        ffmpeg_path: str | None,
        duration_seconds: float | None = None,
        scale_width: int = 640,
    ) -> list[ExtractedFrame]:
        calls.append({"fps": fps, "scale_width": scale_width, "ffmpeg_path": ffmpeg_path})
        frames_dir.mkdir(parents=True, exist_ok=True)
        total = max(1, int((duration_seconds or 10.0) * fps))
        extracted: list[ExtractedFrame] = []
        for idx in range(total):
            frame_path = frames_dir / f"frame_{idx + 1:06d}.jpg"
            frame_path.write_bytes(b"\xff\xd8\xff\xd9")
            ts = min(idx / fps, duration_seconds or (idx / fps))
            extracted.append(ExtractedFrame(path=frame_path, timestamp_sec=round(ts, 3)))
        return extracted

    monkeypatch.setattr("suture_scoring.engines.vlm_events.probe_video", fake_probe)
    monkeypatch.setattr("suture_scoring.engines.vlm_events.extract_frames", fake_extract)
    return calls


def poll_until_terminal(
    client: TestClient,
    job_id: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 5.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/v1/jobs/{job_id}", headers=headers or {})
        assert resp.status_code == 200
        body = resp.json()
        if body["status"] in {"succeeded", "failed", "cancelled"}:
            return body
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not reach a terminal state within {timeout}s")


@pytest.fixture
def sample_vlm_engine() -> VlmEventsEngine:
    def handler(_url: str, _headers: dict[str, str], payload: dict[str, Any]) -> FakeHttpResponse:
        prompt_text = payload["messages"][0]["content"][0]["text"]
        if "[0.0 s - 10.0 s]" in prompt_text:
            return make_vlm_chat_response(
                [
                    {
                        "time": "00:02",
                        "time_sec": 2.0,
                        "event": "第一轮开始",
                        "type": "正常",
                        "description": "操作者持针开始第一轮缝合。",
                        "is_key": False,
                    },
                    {
                        "time": "00:03",
                        "time_sec": 3.0,
                        "event": "左手拿错器械",
                        "type": "问题",
                        "description": "左手拿起剪刀，当前步骤要求使用镊子。",
                        "is_key": True,
                    },
                    {
                        "time": "00:05",
                        "time_sec": 5.0,
                        "event": "更换器械",
                        "type": "正常",
                        "description": "左手放下剪刀换成镊子。",
                        "is_key": False,
                    },
                ]
            )
        return make_vlm_chat_response(
            [
                {
                    "time": "00:12",
                    "time_sec": 12.0,
                    "event": "第 1 次穿针未成功",
                    "type": "警告",
                    "description": "线未穿过，操作者退回。",
                    "is_key": True,
                },
                {
                    "time": "00:15",
                    "time_sec": 15.0,
                    "event": "穿针成功",
                    "type": "正常",
                    "description": "第 2 次尝试穿针成功。",
                    "is_key": True,
                },
                {
                    "time": "00:18",
                    "time_sec": 18.0,
                    "event": "使用剪刀剪线",
                    "type": "正常",
                    "description": "剪断多余缝线，完成本轮操作。",
                    "is_key": True,
                },
            ]
        )

    return VlmEventsEngine(http_client_factory=lambda timeout: FakeHttpClient(handler))
