"""Media handling utilities: safe upload storage, FFprobe inspection, and FFmpeg frame extraction."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

ALLOWED_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".webm", ".mov", ".mkv"})
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB


class MediaValidationError(Exception):
    """Raised when an uploaded media file fails request-time validation."""

    def __init__(self, status_code: int, code: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.retryable = retryable


class MediaProcessingError(Exception):
    """Raised when FFprobe/FFmpeg fails during background analysis."""

    def __init__(
        self,
        code: str,
        message: str,
        user_message: str,
        *,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.user_message = user_message
        self.retryable = retryable


@dataclass(frozen=True, slots=True)
class SavedVideo:
    path: Path
    size_bytes: int
    sha256: str
    extension: str


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    duration_seconds: float
    width: int | None = None
    height: int | None = None


@dataclass(frozen=True, slots=True)
class ExtractedFrame:
    path: Path
    timestamp_sec: float


def sanitize_filename(filename: str | None) -> str:
    """Return a clean basename stripped of POSIX/Windows path prefixes and control chars."""
    if not filename:
        return ""
    cleaned = filename.replace("\\", "/").rstrip("/")
    basename = cleaned.rsplit("/", 1)[-1]
    basename = "".join(ch for ch in basename if ord(ch) >= 32 and ord(ch) != 127).strip()
    if basename in {".", ".."}:
        return ""
    return basename


def validate_video_extension(filename: str | None) -> str:
    """Validate and return the normalized file extension without trusting client paths."""
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_VIDEO_EXTENSIONS))
        raise MediaValidationError(
            status_code=415,
            code="unsupported_format",
            message=f"Unsupported video format '{ext or '<none>'}'. Allowed extensions: {allowed}.",
        )
    return ext


def save_uploaded_stream(
    stream: BinaryIO,
    uploads_dir: Path,
    *,
    original_filename: str | None,
    max_bytes: int,
    expected_sha256: str | None = None,
) -> SavedVideo:
    """Save an uploaded video stream using a safe UUID filename and enforce size/hash limits."""
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError(f"max_bytes must be a positive integer, got {max_bytes!r}")
    ext = validate_video_extension(original_filename)
    uploads_dir.mkdir(parents=True, exist_ok=True)
    target = uploads_dir / f"{uuid.uuid4().hex}{ext}"

    hasher = hashlib.sha256()
    total_bytes = 0
    try:
        with target.open("wb") as handle:
            while True:
                chunk = stream.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise MediaValidationError(
                        status_code=413,
                        code="video_too_large",
                        message=f"Uploaded video exceeds maximum allowed size of {max_bytes} bytes.",
                    )
                hasher.update(chunk)
                handle.write(chunk)

        if total_bytes == 0:
            raise MediaValidationError(
                status_code=400,
                code="bad_request",
                message="Uploaded video file is empty.",
            )

        digest = hasher.hexdigest()
        if expected_sha256 is not None and expected_sha256.strip():
            if digest.lower() != expected_sha256.strip().lower():
                raise MediaValidationError(
                    status_code=400,
                    code="bad_request",
                    message="Uploaded video SHA-256 digest does not match provided sha256.",
                )

        return SavedVideo(path=target, size_bytes=total_bytes, sha256=digest, extension=ext)
    except Exception:
        safe_delete_file(target)
        raise


def probe_video(video_path: Path, ffprobe_path: str | None) -> VideoMetadata:
    """Inspect video container and return decoded duration and resolution via FFprobe."""
    if not ffprobe_path:
        raise MediaProcessingError(
            code="internal_error",
            message="ffprobe binary not found on PATH or SCORING_FFPROBE_PATH.",
            user_message="Scoring service media decoder is unavailable. Please contact an administrator.",
            retryable=False,
        )
    if not video_path.is_file():
        raise MediaProcessingError(
            code="internal_error",
            message=f"Video file not found on disk: {video_path}",
            user_message="Uploaded video file could not be found for processing. Please retry.",
            retryable=True,
        )

    cmd = [
        ffprobe_path,
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=codec_type,width,height",
        "-of",
        "json",
        str(video_path),
    ]
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except FileNotFoundError as exc:
        raise MediaProcessingError(
            code="internal_error",
            message=f"ffprobe executable could not be launched: {exc}",
            user_message="Scoring service media decoder is unavailable. Please contact an administrator.",
            retryable=False,
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaProcessingError(
            code="unsupported_format",
            message="ffprobe timed out while inspecting video container.",
            user_message="The video file could not be read in time. Please re-export as standard MP4 (H.264) and retry.",
            retryable=False,
        ) from exc

    if completed.returncode != 0:
        stderr = (completed.stderr or "").strip()
        raise MediaProcessingError(
            code="unsupported_format",
            message=f"ffprobe failed (exit {completed.returncode}): {stderr or 'unknown error'}",
            user_message="We could not decode this video file. Please upload a valid MP4, WebM, MOV, or MKV recording.",
            retryable=False,
        )

    try:
        payload = json.loads(completed.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise MediaProcessingError(
            code="unsupported_format",
            message=f"ffprobe returned invalid JSON: {exc}",
            user_message="We could not read metadata from this video file. Please re-export as MP4 and retry.",
            retryable=False,
        ) from exc

    if not isinstance(payload, dict):
        raise MediaProcessingError(
            code="unsupported_format",
            message=f"ffprobe returned non-object JSON payload: {type(payload).__name__}",
            user_message="We could not read metadata from this video file. Please re-export as MP4 and retry.",
            retryable=False,
        )

    raw_streams = payload.get("streams")
    streams = raw_streams if isinstance(raw_streams, list) else []
    video_stream = next(
        (s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"),
        None,
    )
    if streams and video_stream is None:
        raise MediaProcessingError(
            code="unsupported_format",
            message="Uploaded file contains no video stream.",
            user_message="The uploaded file has no video track. Please upload a valid video recording.",
            retryable=False,
        )

    fmt = payload.get("format")
    raw_duration = fmt.get("duration") if isinstance(fmt, dict) else None
    try:
        duration = float(raw_duration)
    except (TypeError, ValueError) as exc:
        raise MediaProcessingError(
            code="unsupported_format",
            message=f"ffprobe did not return a valid duration: {raw_duration!r}",
            user_message="We could not determine the duration of this video. Please re-export as MP4 and retry.",
            retryable=False,
        ) from exc

    if not math.isfinite(duration) or duration <= 0.0:
        raise MediaProcessingError(
            code="video_too_short",
            message=f"Decoded video duration is not positive: {duration}",
            user_message="The video appears to be empty or too short to score.",
            retryable=False,
        )

    def _parse_dim(val: object) -> int | None:
        if isinstance(val, bool) or val is None:
            return None
        try:
            parsed = int(val)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
        return parsed if parsed > 0 else None

    width = _parse_dim(video_stream.get("width")) if video_stream else None
    height = _parse_dim(video_stream.get("height")) if video_stream else None
    return VideoMetadata(duration_seconds=round(duration, 3), width=width, height=height)


def extract_frames(
    video_path: Path,
    frames_dir: Path,
    *,
    fps: float,
    ffmpeg_path: str | None,
    duration_seconds: float | None = None,
    scale_width: int = 640,
) -> list[ExtractedFrame]:
    """Extract JPEG frames directly at the configured FPS (avoiding wasted oversampling)."""
    if not ffmpeg_path:
        raise MediaProcessingError(
            code="internal_error",
            message="ffmpeg binary not found on PATH or SCORING_FFMPEG_PATH.",
            user_message="Scoring service frame extractor is unavailable. Please contact an administrator.",
            retryable=False,
        )
    if (
        isinstance(fps, bool)
        or not isinstance(fps, (int, float))
        or not math.isfinite(fps)
        or fps <= 0
    ):
        raise ValueError(f"fps must be a finite positive number, got {fps!r}")
    if isinstance(scale_width, bool) or not isinstance(scale_width, int) or scale_width <= 0:
        raise ValueError(f"scale_width must be a positive integer, got {scale_width!r}")

    frames_dir.mkdir(parents=True, exist_ok=True)
    pattern = frames_dir / "frame_%06d.jpg"
    vf = f"fps={fps:g},scale={scale_width}:-1"
    cmd = [
        ffmpeg_path,
        "-y",
        "-i",
        str(video_path),
        "-vf",
        vf,
        "-q:v",
        "3",
        str(pattern),
    ]
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
    except FileNotFoundError as exc:
        raise MediaProcessingError(
            code="internal_error",
            message=f"ffmpeg executable could not be launched: {exc}",
            user_message="Scoring service frame extractor is unavailable. Please contact an administrator.",
            retryable=False,
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaProcessingError(
            code="internal_error",
            message="ffmpeg timed out during frame extraction.",
            user_message="Video decoding timed out. Please retry or upload a shorter clip.",
            retryable=True,
        ) from exc

    if completed.returncode != 0:
        stderr = (completed.stderr or "").strip()
        raise MediaProcessingError(
            code="unsupported_format",
            message=f"ffmpeg failed (exit {completed.returncode}): {stderr or 'unknown error'}",
            user_message="We could not extract frames from this video. Please re-export as MP4 (H.264) and retry.",
            retryable=False,
        )

    frame_paths = sorted(frames_dir.glob("frame_*.jpg"))
    if not frame_paths:
        raise MediaProcessingError(
            code="unsupported_format",
            message="ffmpeg produced 0 frames for the video.",
            user_message="No video frames could be decoded from this file.",
            retryable=False,
        )

    valid_duration = (
        float(duration_seconds)
        if (
            duration_seconds is not None
            and not isinstance(duration_seconds, bool)
            and isinstance(duration_seconds, (int, float))
            and math.isfinite(duration_seconds)
            and duration_seconds >= 0.0
        )
        else None
    )
    extracted: list[ExtractedFrame] = []
    for index, path in enumerate(frame_paths):
        ts = index / fps
        if valid_duration is not None:
            ts = min(ts, valid_duration)
        extracted.append(ExtractedFrame(path=path, timestamp_sec=round(ts, 3)))
    return extracted


def safe_delete_file(path: Path | str | None) -> bool:
    """Delete a file if it exists, suppressing FileNotFoundError."""
    if path is None:
        return False
    target = Path(path)
    try:
        if target.is_file():
            target.unlink()
            return True
    except OSError:
        return False
    return False


def safe_delete_dir(path: Path | str | None) -> bool:
    """Recursively delete a temporary directory if it exists."""
    if path is None:
        return False
    target = Path(path)
    if not target.exists():
        return False
    try:
        shutil.rmtree(target, ignore_errors=True)
        return True
    except OSError:
        return False
