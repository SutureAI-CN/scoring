"""Unit & integration tests for VlmEventsEngine (prompting, mapping, honest failure semantics)."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from suture_scoring.engines.base import AnalysisContext, ScoringError
from suture_scoring.engines.vlm_events import (
    VlmEventsEngine,
    load_prompt_template,
    map_raw_event_to_v1,
    parse_vlm_json_array,
    resolve_chat_completions_url,
)
from suture_scoring.main import create_app
from tests.conftest import (
    FakeHttpClient,
    FakeHttpResponse,
    make_test_settings,
    make_vlm_chat_response,
    mock_media_extraction,
    poll_until_terminal,
)


def test_prompt_template_loads_and_substitutes(tmp_path: Path) -> None:
    settings = make_test_settings(tmp_path)
    tmpl = load_prompt_template(settings.prompt_path)
    rendered = tmpl.safe_substitute(
        task_id="simple-suturing",
        start_sec="10.0",
        end_sec="20.0",
        extraction_fps="1",
        stitch_round="2",
        attempt_counts="1",
    )
    assert "simple-suturing" in rendered
    assert "10.0 s - 20.0 s" in rendered
    assert "第 2 轮缝合" in rendered
    assert "严禁编造" in rendered


def test_resolve_chat_completions_url() -> None:
    assert resolve_chat_completions_url("https://api.example.com/v1") == (
        "https://api.example.com/v1/chat/completions"
    )
    assert resolve_chat_completions_url("https://api.example.com/v1/chat/completions") == (
        "https://api.example.com/v1/chat/completions"
    )


def test_parse_vlm_json_array_handles_fences_and_empty() -> None:
    assert parse_vlm_json_array("[]") == []
    fenced = '```json\n[{"time_sec": 3.0, "event": "左手拿错器械", "type": "问题"}]\n```'
    parsed = parse_vlm_json_array(fenced)
    assert len(parsed) == 1
    assert parsed[0]["event"] == "左手拿错器械"

    with pytest.raises(ValueError):
        parse_vlm_json_array("not valid json at all")


@pytest.mark.parametrize(
    ("raw_event", "raw_type", "expected_code", "expected_severity"),
    [
        ("左手拿错器械", "问题", "wrong_tool", "error"),
        ("更换器械", "正常", "tool_corrected", "normal"),
        ("缝合针掉落", "问题", "needle_drop", "error"),
        ("第 1 次穿针未成功", "警告", "threading_failed", "warning"),
        ("穿针成功", "正常", "threading_success", "normal"),
        ("重复进针", "警告", "insertion_retry", "warning"),
        ("开始打结", "正常", "knot_start", "normal"),
        ("第 1 个结完成", "正常", "knot_throw_1", "normal"),
        ("结不够紧", "警告", "knot_loose", "warning"),
        ("使用剪刀剪线", "正常", "segment_complete", "normal"),
        ("录像中断", "问题", "recording_interrupted", "error"),
        ("停顿过长", "警告", "long_pause", "warning"),
    ],
)
def test_event_mapping_to_v1_codes(
    raw_event: str,
    raw_type: str,
    expected_code: str,
    expected_severity: str,
) -> None:
    ev, _ = map_raw_event_to_v1(
        {
            "time_sec": 5.5,
            "event": raw_event,
            "type": raw_type,
            "description": f"描述: {raw_event}",
            "is_key": True,
        },
        start_sec=0.0,
        end_sec=10.0,
        knot_throw_counter=0,
        base_confidence=0.65,
    )
    assert ev.code == expected_code
    assert ev.severity == expected_severity
    assert len(ev.label) <= 60
    assert ev.labelZh == raw_event
    assert ev.detailZh == f"描述: {raw_event}"
    if expected_severity in {"warning", "error"}:
        assert ev.impact is not None and ev.impact > 0
        assert ev.clip is True


def test_vlm_total_failure_never_fabricates_fake_events(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_media_extraction(monkeypatch, duration_seconds=20.0)
    settings = make_test_settings(tmp_path)

    def failing_handler(_url, _headers, _payload):
        return FakeHttpResponse(503, {"error": "upstream overloaded"})

    engine = VlmEventsEngine(http_client_factory=lambda timeout: FakeHttpClient(failing_handler))
    app = create_app(settings=settings, engine=engine)

    with TestClient(app) as client:
        r = client.post(
            "/v1/jobs",
            data={"jobId": "fail_vlm_503", "taskId": "simple-suturing"},
            files={"video": ("clip.mp4", b"video-bytes", "video/mp4")},
        )
        assert r.status_code == 202
        final = poll_until_terminal(client, "fail_vlm_503")
        assert final["status"] == "failed"
        assert final["result"] is None
        assert final["error"]["code"] == "internal_error"
        assert final["error"]["retryable"] is True
        assert final["error"]["userMessage"]


def test_vlm_missing_api_key_fails_non_retryable(tmp_path: Path) -> None:
    settings = make_test_settings(tmp_path, vlm_api_key="")
    engine = VlmEventsEngine()
    video_path = tmp_path / "dummy.mp4"
    video_path.write_bytes(b"video")

    ctx = AnalysisContext(
        job_id="missing_key_job",
        task_id="simple-suturing",
        video_path=video_path,
        temp_dir=tmp_path / "tmp",
        settings=settings,
    )
    with pytest.raises(ScoringError) as exc_info:
        engine.analyze(ctx)
    assert exc_info.value.retryable is False
    assert "VLM_API_KEY" in exc_info.value.message


def test_vlm_empty_response_produces_zero_events_not_fake_events(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_media_extraction(monkeypatch, duration_seconds=10.0)
    settings = make_test_settings(tmp_path)

    engine = VlmEventsEngine(
        http_client_factory=lambda timeout: FakeHttpClient(
            lambda _u, _h, _p: make_vlm_chat_response([])
        )
    )
    video_path = tmp_path / "quiet.mp4"
    video_path.write_bytes(b"video")

    result = engine.analyze(
        AnalysisContext(
            job_id="empty_events_job",
            task_id="simple-suturing",
            video_path=video_path,
            temp_dir=tmp_path / "tmp",
            settings=settings,
        )
    )
    assert result.events == []
    assert result.completed is False
    assert result.confidence < 0.6


def test_vlm_partial_window_failure_is_disclosed_and_lowers_confidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_media_extraction(monkeypatch, duration_seconds=20.0)
    settings = make_test_settings(tmp_path, vlm_max_retries=0)
    call_count = 0

    def partial_handler(_url, _headers, _payload):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return make_vlm_chat_response(
                [
                    {
                        "time_sec": 4.0,
                        "event": "穿针成功",
                        "type": "正常",
                        "description": "顺利完成穿针。",
                        "is_key": True,
                    }
                ]
            )
        raise httpx.ReadTimeout("simulated timeout")

    engine = VlmEventsEngine(http_client_factory=lambda timeout: FakeHttpClient(partial_handler))
    video_path = tmp_path / "partial.mp4"
    video_path.write_bytes(b"video")

    progress_history: list[tuple[float, str]] = []
    result = engine.analyze(
        AnalysisContext(
            job_id="partial_job",
            task_id="simple-suturing",
            video_path=video_path,
            temp_dir=tmp_path / "tmp",
            settings=settings,
            report_progress=lambda p, s, _m: progress_history.append((p, s)),
        )
    )

    # No fabricated event in window 2; only the genuine event from window 1 exists
    assert len(result.events) == 1
    assert result.events[0].code == "threading_success"
    assert all("操作推进" not in (e.labelZh or "") for e in result.events)
    assert any("1 of 2 video segments failed VLM analysis" in note for note in result.notes)
    # Confidence scaled down by 50% coverage (0.62 * 0.5 = 0.31)
    assert result.confidence <= 0.35

    # Verify progress is monotonic and stages follow valid order
    progresses = [p for p, _ in progress_history]
    assert progresses == sorted(progresses)
    stages = [s for _, s in progress_history]
    assert stages[0] == "verify"
    assert "segment_steps" in stages
    assert stages[-1] == "score_dimensions"
