"""Windowed VLM event extraction engine with honest failure handling and v1 contract mapping."""

from __future__ import annotations

import base64
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import Any

import httpx

from suture_scoring.config import Settings
from suture_scoring.engines.base import (
    TASK_DIMENSIONS,
    AnalysisContext,
    JobCancelledError,
    ScoringEngine,
    ScoringError,
)
from suture_scoring.media import (
    ExtractedFrame,
    MediaProcessingError,
    extract_frames,
    probe_video,
)
from suture_scoring.schemas import (
    DimensionKey,
    DimensionScore,
    ModelInfo,
    ScoringEvent,
    ScoringResultV1,
    Severity,
)

# Documented dimension weights for overallScore (normalized across applicable dimensions per task).
DIMENSION_WEIGHTS: dict[DimensionKey, float] = {
    "efficiency": 0.15,
    "accuracy": 0.25,
    "procedural_flow": 0.25,
    "safety": 0.20,
    "product_quality": 0.15,
}

HEURISTIC_DISCLOSURE_NOTE = (
    "Dimension and overall scores are preliminary v0 event-derived heuristics; "
    "calibrated model-based scoring will replace them once the trained scorer is integrated."
)

_SEVERITY_MAP: dict[str, Severity] = {
    "正常": "normal",
    "normal": "normal",
    "警告": "warning",
    "warning": "warning",
    "问题": "error",
    "错误": "error",
    "error": "error",
}

_IMPACT_BY_CODE: dict[str, float] = {
    "wrong_tool": 6.0,
    "needle_drop": 8.0,
    "recording_interrupted": 10.0,
    "threading_failed": 4.0,
    "insertion_retry": 3.5,
    "long_pause": 2.5,
    "knot_loose": 4.5,
    "technique_warning": 3.0,
    "technique_error": 6.0,
}

_KNOT_THROW_NUM_RE = re.compile(r"第\s*(\d+)\s*(?:个|次)?\s*(?:结|绕线|打结)")


@dataclass(slots=True)
class _WindowCallFailure:
    window_index: int
    start_sec: float
    end_sec: float
    reason: str
    retryable: bool


def format_mm_ss(sec: float) -> str:
    clamped = max(0.0, sec)
    minutes = int(clamped // 60)
    seconds = int(clamped % 60)
    return f"{minutes:02d}:{seconds:02d}"


def resolve_chat_completions_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    return f"{cleaned}/chat/completions"


def load_prompt_template(prompt_path: Path) -> Template:
    if not prompt_path.is_file():
        raise ScoringError(
            code="internal_error",
            message=f"Prompt template file not found: {prompt_path}",
            user_message="Scoring service prompt configuration is missing. Please contact an administrator.",
            retryable=False,
        )
    return Template(prompt_path.read_text(encoding="utf-8"))


def parse_vlm_json_array(raw_text: str) -> list[dict[str, Any]]:
    """Extract and validate a JSON array of event dicts from a VLM response string."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty response content from VLM.")

    # Strip optional markdown code fences.
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            text = "\n".join(lines[1:-1]).strip()

    start_idx = text.find("[")
    end_idx = text.rfind("]")
    if start_idx == -1 or end_idx == -1 or end_idx < start_idx:
        raise ValueError("No JSON array found in VLM response.")

    parsed = json.loads(text[start_idx : end_idx + 1])
    if not isinstance(parsed, list):
        raise ValueError("Parsed VLM payload is not a JSON list.")

    items: list[dict[str, Any]] = []
    for item in parsed:
        if isinstance(item, dict):
            items.append(item)
    return items


def map_raw_event_to_v1(
    raw: dict[str, Any],
    *,
    start_sec: float,
    end_sec: float,
    knot_throw_counter: int,
    base_confidence: float,
) -> tuple[ScoringEvent, int]:
    """Normalize a single VLM raw event dict into a contract-compliant `ScoringEvent`."""
    raw_title = str(raw.get("event") or "").strip()
    raw_desc = str(raw.get("description") or "").strip()
    raw_type = str(raw.get("type") or "正常").strip().lower()
    severity: Severity = _SEVERITY_MAP.get(raw_type, "normal")

    try:
        ev_sec = float(raw.get("time_sec", start_sec))
        if not math.isfinite(ev_sec):
            ev_sec = start_sec
    except (TypeError, ValueError):
        ev_sec = start_sec
    ev_sec = round(max(start_sec, min(end_sec, ev_sec)), 2)

    combined = f"{raw_title} {raw_desc}"
    code, en_label, en_detail, next_knot_throw, inferred_severity = _classify_event(
        raw_title=raw_title,
        raw_desc=raw_desc,
        combined=combined,
        severity=severity,
        knot_throw_counter=knot_throw_counter,
    )

    # Respect model severity unless a hard-coded error/warning pattern requires consistency.
    final_severity = inferred_severity or severity

    raw_is_key = bool(raw.get("is_key", False))
    clip = raw_is_key or final_severity in {"warning", "error"} or code in {
        "threading_success",
        "knot_start",
        "segment_complete",
        "task_complete",
    }

    impact: float | None = None
    if final_severity in {"warning", "error"}:
        impact = _IMPACT_BY_CODE.get(code, 3.0 if final_severity == "warning" else 6.0)

    ev_conf = base_confidence
    if raw.get("confidence") is not None:
        try:
            parsed_conf = float(raw["confidence"])
            if 0.0 <= parsed_conf <= 1.0:
                ev_conf = round(parsed_conf, 2)
        except (TypeError, ValueError):
            pass

    event = ScoringEvent(
        t=ev_sec,
        severity=final_severity,
        code=code,
        label=en_label[:60],
        detail=en_detail,
        clip=clip,
        confidence=ev_conf,
        impact=impact,
        labelZh=raw_title or None,
        detailZh=raw_desc or None,
    )
    return event, next_knot_throw


def _classify_event(
    *,
    raw_title: str,
    raw_desc: str,
    combined: str,
    severity: Severity,
    knot_throw_counter: int,
) -> tuple[str, str, str, int, Severity | None]:
    """Map Chinese/English action text into canonical v1 event codes and English copy."""
    lower = combined.lower()

    if any(k in combined for k in ("中断", "截断", "未完成结束")) or "interrupted" in lower:
        return (
            "recording_interrupted",
            "Recording interrupted",
            "Recording ended before the procedure step was completed.",
            knot_throw_counter,
            "error",
        )

    if any(k in combined for k in ("拿错", "错拿", "错误器械")) or "wrong tool" in lower:
        return (
            "wrong_tool",
            "Wrong instrument selected",
            "Operator selected an unexpected instrument for the current step.",
            knot_throw_counter,
            "error",
        )

    if any(k in combined for k in ("更换器械", "换回", "换成镊子", "换为正确")) or "tool corrected" in lower:
        return (
            "tool_corrected",
            "Instrument corrected",
            "Operator switched to the appropriate instrument.",
            knot_throw_counter,
            "normal",
        )

    if any(k in combined for k in ("掉针", "针掉落", "缝合针掉落")) or "needle drop" in lower:
        return (
            "needle_drop",
            "Needle dropped",
            "Suture needle was dropped during manipulation.",
            knot_throw_counter,
            "error",
        )

    if any(k in combined for k in ("穿针未成功", "穿针失败", "未穿过", "未能穿过")) or "threading failed" in lower:
        return (
            "threading_failed",
            "Threading failed",
            "Suture thread did not pass through on this attempt.",
            knot_throw_counter,
            "warning",
        )

    if any(k in combined for k in ("穿针成功", "穿过针眼", "顺利通过")) or "threading success" in lower:
        return (
            "threading_success",
            "Threading succeeded",
            "Needle and suture passed cleanly through the target.",
            knot_throw_counter,
            "normal",
        )

    if any(k in combined for k in ("重复进针", "重新进针", "进针失败", "再次尝试", "退回重")) or "insertion retry" in lower:
        return (
            "insertion_retry",
            "Needle insertion retried",
            "Operator withdrew and retried needle insertion.",
            knot_throw_counter,
            "warning",
        )

    if any(k in combined for k in ("进针成功", "穿针入径", "顺利出针")) or "insertion success" in lower:
        return (
            "insertion_success",
            "Needle insertion succeeded",
            "Needle entered and exited the tissue pad smoothly.",
            knot_throw_counter,
            "normal",
        )

    if any(k in combined for k in ("穿针尝试", "准备穿针", "准备进针", "穿针")) or "threading" in lower:
        return (
            "threading_attempt",
            "Threading attempt",
            "Operator aligned the needle tip and initiated a pass.",
            knot_throw_counter,
            None,
        )

    if any(k in combined for k in ("结不够紧", "松结", "滑结", "非方结", "打结失败")) or "loose knot" in lower:
        return (
            "knot_loose",
            "Loose or unstable knot",
            "Observed knot throw lacked sufficient tension or square-knot form.",
            knot_throw_counter,
            "warning",
        )

    if any(k in combined for k in ("开始打结", "准备打结")) or "knot start" in lower:
        return (
            "knot_start",
            "Knot tying started",
            "Operator began wrapping suture for knot tying.",
            knot_throw_counter,
            "normal",
        )

    if any(k in combined for k in ("打结", "绕线", "成结", "结圈", "个结")) or "knot throw" in lower:
        match = _KNOT_THROW_NUM_RE.search(combined)
        throw_num = int(match.group(1)) if match else knot_throw_counter + 1
        throw_num = max(1, throw_num)
        return (
            f"knot_throw_{throw_num}",
            f"Knot throw {throw_num}",
            f"Completed knot throw #{throw_num}.",
            throw_num,
            None,
        )

    if any(k in combined for k in ("全部完成", "任务完成", "缝合完成")) or "task complete" in lower:
        return (
            "task_complete",
            "Task completed",
            "All observed suturing steps were completed.",
            knot_throw_counter,
            "normal",
        )

    if any(k in combined for k in ("剪线", "剪断", "本轮完成", "一轮完成")) or "segment complete" in lower:
        return (
            "segment_complete",
            "Segment completed",
            "Operator cut the suture and finished the current stitch cycle.",
            0,
            "normal",
        )

    if any(k in combined for k in ("停顿", "犹豫", "长时间静止")) or "long pause" in lower:
        return (
            "long_pause",
            "Extended pause",
            "Operator paused movement longer than expected between steps.",
            knot_throw_counter,
            "warning",
        )

    if any(k in combined for k in ("夹针", "持针")) or "needle pickup" in lower:
        return (
            "needle_pickup",
            "Needle pickup",
            "Operator grasped the suture needle with the needle driver.",
            knot_throw_counter,
            None,
        )

    if any(k in combined for k in ("调整", "对准", "姿态", "引线", "拉线")) or "position" in lower:
        return (
            "needle_positioning",
            "Needle and suture positioning",
            "Operator adjusted needle angle or suture tension.",
            knot_throw_counter,
            None,
        )

    if any(k in combined for k in ("开始", "启动")) or "task start" in lower:
        return (
            "task_start",
            "Task started",
            "Operator began the suturing round.",
            knot_throw_counter,
            "normal",
        )

    if severity == "error":
        return (
            "technique_error",
            "Technique issue detected",
            raw_desc or raw_title or "An instrument or technique error was detected.",
            knot_throw_counter,
            "error",
        )
    if severity == "warning":
        return (
            "technique_warning",
            "Technique warning detected",
            raw_desc or raw_title or "A minor technique hesitation or setback was detected.",
            knot_throw_counter,
            "warning",
        )
    return (
        "procedure_step",
        "Procedure step observed",
        "Operator performed an intermediate surgical manipulation step.",
        knot_throw_counter,
        "normal",
    )


def compute_heuristic_scores(
    *,
    task_id: str,
    applicable_dimensions: list[DimensionKey],
    events: list[ScoringEvent],
    duration_seconds: float,
    succeeded_windows: int,
    total_windows: int,
) -> tuple[list[DimensionScore], int, float, bool, list[str]]:
    """Compute transparent preliminary v0 dimension scores from detected events."""
    codes = [ev.code for ev in events]
    wrong_tools = sum(1 for c in codes if c == "wrong_tool")
    needle_drops = sum(1 for c in codes if c == "needle_drop")
    threading_attempts = sum(
        1 for c in codes if c in {"threading_attempt", "threading_failed", "threading_success"}
    )
    threading_failures = sum(1 for c in codes if c == "threading_failed")
    insertion_retries = sum(1 for c in codes if c == "insertion_retry")
    insertion_successes = sum(1 for c in codes if c == "insertion_success")
    long_pauses = sum(1 for c in codes if c == "long_pause")
    knot_throws = sum(1 for c in codes if c.startswith("knot_throw_"))
    knot_loose = sum(1 for c in codes if c == "knot_loose")
    interrupted = any(c == "recording_interrupted" for c in codes)
    segment_completes = sum(1 for c in codes if c in {"segment_complete", "task_complete"})
    other_warnings = sum(
        1 for ev in events if ev.severity == "warning" and ev.code not in {"threading_failed", "insertion_retry", "long_pause", "knot_loose"}
    )
    other_errors = sum(
        1 for ev in events if ev.severity == "error" and ev.code not in {"wrong_tool", "needle_drop", "recording_interrupted"}
    )

    completed = (segment_completes > 0 or (task_id == "knot-tying" and knot_throws >= 2)) and not interrupted

    # Milestone checklist for procedural flow.
    has_start = any(c in {"task_start", "needle_pickup", "needle_positioning"} for c in codes)
    has_threading = any(c in {"threading_attempt", "threading_success", "insertion_success"} for c in codes)
    has_knot = any(c == "knot_start" or c.startswith("knot_throw_") for c in codes)
    has_finish = segment_completes > 0
    if task_id == "knot-tying":
        milestones = [has_start, has_knot, knot_throws >= 2, has_finish]
    elif task_id == "needle-handling":
        milestones = [has_start, has_threading, any(c in {"threading_success", "insertion_success"} for c in codes)]
    else:
        milestones = [has_start, has_threading, has_knot, has_finish]
    steps_total = len(milestones)
    steps_completed = sum(1 for flag in milestones if flag)
    rework_count = threading_failures + insertion_retries

    def clamp_score(value: float) -> int:
        return int(max(0, min(100, round(value))))

    dim_scores: list[DimensionScore] = []
    for dim in applicable_dimensions:
        if dim == "efficiency":
            score = clamp_score(85 - long_pauses * 10 - rework_count * 4 - (10 if not completed else 0))
            metrics: dict[str, int | float] = {
                "durationSeconds": round(duration_seconds, 1),
                "longPauseEvents": long_pauses,
            }
        elif dim == "accuracy":
            score = clamp_score(
                88
                - threading_failures * 10
                - insertion_retries * 8
                - other_warnings * 4
                - other_errors * 8
            )
            metrics = {
                "threadingAttempts": max(threading_attempts, threading_failures),
                "insertionAttempts": insertion_successes + insertion_retries,
                "reworkCount": rework_count,
            }
        elif dim == "procedural_flow":
            completion_ratio = steps_completed / max(1, steps_total)
            base = 45 + 45 * completion_ratio
            score = clamp_score(base - rework_count * 5 - (15 if interrupted else 0))
            metrics = {
                "stepsCompleted": steps_completed,
                "stepsTotal": steps_total,
                "reworkCount": rework_count,
            }
        elif dim == "safety":
            score = clamp_score(
                95
                - wrong_tools * 15
                - needle_drops * 20
                - other_errors * 10
                - other_warnings * 3
            )
            metrics = {
                "wrongToolEvents": wrong_tools,
                "needleDrops": needle_drops,
            }
        else:  # product_quality
            base = 82 if (knot_throws > 0 or completed) else 65
            score = clamp_score(base - knot_loose * 12 - (12 if interrupted else 0))
            metrics = {
                "knotThrows": knot_throws,
                "looseKnotEvents": knot_loose,
            }
        dim_scores.append(DimensionScore(key=dim, score=score, metrics=metrics))

    weight_sum = sum(DIMENSION_WEIGHTS[d.key] for d in dim_scores)
    overall = clamp_score(
        sum(d.score * DIMENSION_WEIGHTS[d.key] for d in dim_scores) / max(1e-9, weight_sum)
    )

    # Calibrated conservative confidence for v0 event-derived heuristics.
    coverage_ratio = succeeded_windows / max(1, total_windows)
    base_confidence = 0.62 if events else 0.45
    confidence = round(max(0.1, min(0.75, base_confidence * coverage_ratio)), 2)

    notes: list[str] = [HEURISTIC_DISCLOSURE_NOTE]
    if interrupted:
        notes.append(
            "The recording appears to have ended before the task was completed; later steps could not be scored."
        )
    elif not completed:
        notes.append(
            "No definitive task-completion step was observed in the video; completion status is marked incomplete."
        )
    if not events:
        notes.append(
            "No distinct surgical events were detected across analyzed segments; scores carry low confidence."
        )

    return dim_scores, overall, confidence, completed, notes


class VlmEventsEngine(ScoringEngine):
    """Windowed VLM event extractor aligned with `video-scoring-api.md` v1."""

    name = "vlm-events-scorer"
    version = "0.2.0"
    supported_tasks = TASK_DIMENSIONS

    def __init__(self, http_client_factory=None) -> None:
        self._http_client_factory = http_client_factory

    def is_ready(self, settings: Settings) -> bool:
        return bool(
            settings.vlm_api_base_url
            and settings.vlm_api_key
            and settings.vlm_model
            and settings.prompt_path.is_file()
        )

    def _validate_vlm_config(self, settings: Settings) -> None:
        missing = []
        if not settings.vlm_api_base_url:
            missing.append("VLM_API_BASE_URL")
        if not settings.vlm_api_key:
            missing.append("VLM_API_KEY")
        if not settings.vlm_model:
            missing.append("VLM_MODEL")
        if missing:
            raise ScoringError(
                code="internal_error",
                message=f"Incomplete VLM configuration; missing: {', '.join(missing)}.",
                user_message="Scoring model backend is not configured on the server. Please contact an administrator.",
                retryable=False,
            )

    def _encode_image(self, image_path: Path) -> str:
        return base64.b64encode(image_path.read_bytes()).decode("ascii")

    def _call_window_vlm(
        self,
        *,
        settings: Settings,
        prompt: str,
        frames: list[ExtractedFrame],
    ) -> list[dict[str, Any]]:
        url = resolve_chat_completions_url(settings.vlm_api_base_url)
        headers = {
            "Authorization": f"Bearer {settings.vlm_api_key}",
            "Content-Type": "application/json",
        }
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for frame in frames:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{self._encode_image(frame.path)}"
                    },
                }
            )

        payload = {
            "model": settings.vlm_model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 3000,
            "temperature": 0.0,
        }

        last_error_reason = "Unknown VLM failure"
        last_retryable = True
        max_attempts = settings.vlm_max_retries + 1

        for attempt in range(max_attempts):
            try:
                client_cm = (
                    self._http_client_factory(timeout=settings.vlm_timeout_seconds)
                    if self._http_client_factory is not None
                    else httpx.Client(timeout=settings.vlm_timeout_seconds)
                )
                with client_cm as client:
                    response = client.post(url, headers=headers, json=payload)

                if response.status_code == 200:
                    body = response.json()
                    raw_text = body["choices"][0]["message"].get("content", "")
                    return parse_vlm_json_array(raw_text)

                if response.status_code in {401, 403}:
                    raise _VlmCallError(
                        f"Upstream VLM authentication failed (HTTP {response.status_code}).",
                        retryable=False,
                    )
                if 400 <= response.status_code < 500 and response.status_code != 429:
                    raise _VlmCallError(
                        f"Upstream VLM rejected request (HTTP {response.status_code}).",
                        retryable=False,
                    )

                last_error_reason = f"Upstream VLM HTTP {response.status_code}"
                last_retryable = True
            except _VlmCallError:
                raise
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error_reason = f"Upstream VLM network/timeout error: {exc}"
                last_retryable = True
            except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
                last_error_reason = f"Malformed VLM response payload: {exc}"
                last_retryable = True

            if attempt + 1 < max_attempts and settings.vlm_retry_backoff_seconds > 0:
                time.sleep(settings.vlm_retry_backoff_seconds * (attempt + 1))

        raise _VlmCallError(last_error_reason, retryable=last_retryable)

    def analyze(self, ctx: AnalysisContext) -> ScoringResultV1:
        started_monotonic = time.monotonic()
        settings = ctx.settings

        if not self.supports_task(ctx.task_id):
            raise ScoringError(
                code="unsupported_task",
                message=f"Task '{ctx.task_id}' is not supported by engine '{self.name}'.",
                user_message=f"Task '{ctx.task_id}' is not supported by this scoring service.",
                retryable=False,
            )

        self._validate_vlm_config(settings)
        prompt_template = load_prompt_template(settings.prompt_path)

        if ctx.is_cancelled():
            raise JobCancelledError()

        ctx.report_progress(0.05, "verify", "Verifying video stream and duration")
        try:
            meta = probe_video(ctx.video_path, settings.resolve_ffprobe())
        except MediaProcessingError as exc:
            raise ScoringError(
                code=exc.code,
                message=exc.message,
                user_message=exc.user_message,
                retryable=exc.retryable,
            ) from exc

        if meta.duration_seconds > settings.max_duration_seconds:
            raise ScoringError(
                code="video_too_long",
                message=(
                    f"Video duration {meta.duration_seconds:.1f}s exceeds limit "
                    f"{settings.max_duration_seconds}s."
                ),
                user_message=(
                    f"Video is too long ({meta.duration_seconds:.0f}s). "
                    f"Maximum allowed duration is {settings.max_duration_seconds}s."
                ),
                retryable=False,
            )

        extraction_fps = settings.vlm_extraction_fps
        if "fps" in ctx.options:
            try:
                requested_fps = float(ctx.options["fps"])
                if 0.1 <= requested_fps <= 15.0:
                    extraction_fps = requested_fps
            except (TypeError, ValueError):
                pass

        if ctx.is_cancelled():
            raise JobCancelledError()

        ctx.report_progress(
            0.12,
            "verify",
            f"Extracting frames at {extraction_fps:g} FPS ({meta.duration_seconds:.1f}s)",
        )
        frames_dir = ctx.temp_dir / "frames"
        try:
            frames = extract_frames(
                ctx.video_path,
                frames_dir,
                fps=extraction_fps,
                ffmpeg_path=settings.resolve_ffmpeg(),
                duration_seconds=meta.duration_seconds,
            )
        except MediaProcessingError as exc:
            raise ScoringError(
                code=exc.code,
                message=exc.message,
                user_message=exc.user_message,
                retryable=exc.retryable,
            ) from exc

        window_sec = settings.vlm_window_seconds
        total_windows = max(1, math.ceil(meta.duration_seconds / window_sec))
        all_events: list[ScoringEvent] = []
        failures: list[_WindowCallFailure] = []
        stitch_round = 1
        attempt_counts = 0
        knot_throw_counter = 0
        analyzed_windows = 0

        for w_idx in range(total_windows):
            if ctx.is_cancelled():
                raise JobCancelledError()

            start_sec = round(w_idx * window_sec, 3)
            end_sec = round(min(meta.duration_seconds, (w_idx + 1) * window_sec), 3)
            is_last = w_idx == total_windows - 1
            window_frames = [
                frame
                for frame in frames
                if (
                    start_sec <= frame.timestamp_sec <= end_sec
                    if is_last
                    else start_sec <= frame.timestamp_sec < end_sec
                )
            ]
            if not window_frames:
                continue
            analyzed_windows += 1

            max_frames = settings.vlm_frames_per_window
            if len(window_frames) > max_frames:
                step = max(1, len(window_frames) // max_frames)
                sample_frames = window_frames[::step][:max_frames]
            else:
                sample_frames = window_frames

            progress = 0.18 + (w_idx / max(1, total_windows)) * 0.67
            ctx.report_progress(
                progress,
                "segment_steps",
                f"Analyzing segment {format_mm_ss(start_sec)}-{format_mm_ss(end_sec)} "
                f"(window {w_idx + 1}/{total_windows})",
            )

            prompt = prompt_template.safe_substitute(
                task_id=ctx.task_id,
                start_sec=f"{start_sec:.1f}",
                end_sec=f"{end_sec:.1f}",
                extraction_fps=f"{extraction_fps:g}",
                stitch_round=str(stitch_round),
                attempt_counts=str(attempt_counts),
            )

            try:
                raw_items = self._call_window_vlm(
                    settings=settings,
                    prompt=prompt,
                    frames=sample_frames,
                )
            except _VlmCallError as exc:
                failures.append(
                    _WindowCallFailure(
                        window_index=w_idx,
                        start_sec=start_sec,
                        end_sec=end_sec,
                        reason=exc.reason,
                        retryable=exc.retryable,
                    )
                )
                continue

            for raw_item in raw_items:
                mapped, knot_throw_counter = map_raw_event_to_v1(
                    raw_item,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    knot_throw_counter=knot_throw_counter,
                    base_confidence=0.65,
                )
                if mapped.code in {"segment_complete", "task_complete"}:
                    stitch_round += 1
                    attempt_counts = 0
                elif mapped.code in {
                    "threading_attempt",
                    "threading_failed",
                    "insertion_retry",
                }:
                    attempt_counts += 1
                all_events.append(mapped)

        if ctx.is_cancelled():
            raise JobCancelledError()

        succeeded_windows = max(0, analyzed_windows - len(failures))

        if analyzed_windows > 0 and succeeded_windows == 0:
            any_retryable = any(f.retryable for f in failures)
            first_reason = failures[0].reason
            raise ScoringError(
                code="internal_error",
                message=f"All {analyzed_windows} VLM window calls failed. First error: {first_reason}",
                user_message=(
                    "We could not analyze this video due to an upstream model error. Please retry shortly."
                    if any_retryable
                    else "Video analysis failed due to a model configuration error. Please contact an administrator."
                ),
                retryable=any_retryable,
            )

        deduped_events = _deduplicate_events(all_events)

        ctx.report_progress(
            0.90,
            "score_dimensions",
            "Computing preliminary dimension scores from detected events",
        )

        applicable_dims = self.supported_tasks[ctx.task_id]
        dimensions, overall_score, confidence, completed, notes = compute_heuristic_scores(
            task_id=ctx.task_id,
            applicable_dimensions=applicable_dims,
            events=deduped_events,
            duration_seconds=meta.duration_seconds,
            succeeded_windows=succeeded_windows,
            total_windows=max(1, analyzed_windows),
        )

        if failures:
            failed_ranges = ", ".join(
                f"{format_mm_ss(f.start_sec)}-{format_mm_ss(f.end_sec)}" for f in failures[:5]
            )
            notes.append(
                f"{len(failures)} of {analyzed_windows} video segments failed VLM analysis "
                f"({failed_ranges}); events in those intervals may be missing and confidence was lowered."
            )

        elapsed_ms = int((time.monotonic() - started_monotonic) * 1000)
        return ScoringResultV1(
            schemaVersion=1,
            overallScore=overall_score,
            confidence=confidence,
            completed=completed,
            durationSeconds=round(meta.duration_seconds, 2),
            dimensions=dimensions,
            events=deduped_events,
            notes=notes,
            model=ModelInfo(name=self.name, version=self.version),
            processingMs=max(0, elapsed_ms),
        )


def _deduplicate_events(events: list[ScoringEvent]) -> list[ScoringEvent]:
    sorted_events = sorted(events, key=lambda e: e.t)
    deduped: list[ScoringEvent] = []
    for ev in sorted_events:
        if deduped:
            prev = deduped[-1]
            same_second = int(prev.t) == int(ev.t)
            same_event = prev.code == ev.code and prev.labelZh == ev.labelZh
            if same_second and same_event:
                continue
        deduped.append(ev)
    return deduped


class _VlmCallError(Exception):
    def __init__(self, reason: str, *, retryable: bool) -> None:
        super().__init__(reason)
        self.reason = reason
        self.retryable = retryable
