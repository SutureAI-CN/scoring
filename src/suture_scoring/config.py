"""Environment-driven configuration for the SutureAI scoring service."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping


def _default_project_root() -> Path:
    """Resolve repository/package root without hardcoding machine paths."""
    return Path(__file__).resolve().parents[2]


def _load_dotenv_file(env_path: Path) -> dict[str, str]:
    """Parse a simple .env file using stdlib only (does not mutate os.environ)."""
    values: dict[str, str] = {}
    if not env_path.is_file():
        return values
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key:
            values[key] = value
    return values


def _parse_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(raw: str | None, default: int, *, minimum: int | None = None) -> int:
    if raw is None or raw.strip() == "":
        value = default
    else:
        value = int(raw.strip())
    if minimum is not None and value < minimum:
        raise ValueError(f"Expected integer >= {minimum}, got {value}")
    return value


def _parse_float(raw: str | None, default: float, *, minimum: float | None = None) -> float:
    if raw is None or raw.strip() == "":
        value = default
    else:
        value = float(raw.strip())
    if minimum is not None and value < minimum:
        raise ValueError(f"Expected float >= {minimum}, got {value}")
    return value


@dataclass(slots=True)
class Settings:
    """Runtime settings for the scoring service."""

    api_key: str | None = None
    data_dir: Path = field(default_factory=lambda: Path("data"))
    ffmpeg_path: str | None = None
    ffprobe_path: str | None = None
    max_video_bytes: int = 1_073_741_824  # 1 GiB
    max_duration_seconds: int = 1200  # 20 minutes
    engine: str = "vlm_events"
    enable_debug_ui: bool = False
    sample_dir: Path | None = None
    static_dir: Path = field(default_factory=lambda: _default_project_root() / "static")
    prompt_path: Path = field(
        default_factory=lambda: _default_project_root() / "prompts" / "vlm_events_zh.txt"
    )
    max_concurrent_jobs: int = 2
    max_queue_size: int = 32
    retention_days: int = 7
    cors_origins: tuple[str, ...] = ("*",)

    # VLM backend settings (OpenAI-compatible multimodal chat completions API)
    vlm_api_base_url: str = ""
    vlm_api_key: str = ""
    vlm_model: str = ""
    vlm_timeout_seconds: float = 45.0
    vlm_max_retries: int = 2
    vlm_extraction_fps: float = 1.0
    vlm_window_seconds: float = 10.0
    vlm_frames_per_window: int = 10
    vlm_retry_backoff_seconds: float = 1.0

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        self.static_dir = Path(self.static_dir)
        self.prompt_path = Path(self.prompt_path)
        if self.sample_dir is not None:
            self.sample_dir = Path(self.sample_dir)
        if self.api_key is not None and self.api_key.strip() == "":
            self.api_key = None
        if self.ffmpeg_path is not None and self.ffmpeg_path.strip() == "":
            self.ffmpeg_path = None
        if self.ffprobe_path is not None and self.ffprobe_path.strip() == "":
            self.ffprobe_path = None

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def temp_dir(self) -> Path:
        return self.data_dir / "temp_frames"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "jobs.db"

    def resolve_ffmpeg(self) -> str | None:
        return self.ffmpeg_path or shutil.which("ffmpeg")

    def resolve_ffprobe(self) -> str | None:
        return self.ffprobe_path or shutil.which("ffprobe")

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        env_file: Path | str | None = ".env",
    ) -> "Settings":
        """Load settings from environment variables with optional .env fallback."""
        file_values: dict[str, str] = {}
        if env_file is not None:
            file_values = _load_dotenv_file(Path(env_file))

        source = os.environ if environ is None else environ

        def get(key: str, default: str | None = None) -> str | None:
            if key in source:
                return source[key]
            return file_values.get(key, default)

        project_root = _default_project_root()

        raw_cors = get("SCORING_CORS_ORIGINS", "*") or ""
        cors_origins = tuple(item.strip() for item in raw_cors.split(",") if item.strip())

        raw_sample_dir = get("SCORING_SAMPLE_DIR")
        sample_dir = Path(raw_sample_dir) if raw_sample_dir and raw_sample_dir.strip() else None

        raw_prompt_path = get("SCORING_PROMPT_PATH")
        prompt_path = (
            Path(raw_prompt_path)
            if raw_prompt_path and raw_prompt_path.strip()
            else project_root / "prompts" / "vlm_events_zh.txt"
        )

        raw_static_dir = get("SCORING_STATIC_DIR")
        static_dir = (
            Path(raw_static_dir)
            if raw_static_dir and raw_static_dir.strip()
            else project_root / "static"
        )

        return cls(
            api_key=get("SCORING_API_KEY"),
            data_dir=Path(get("SCORING_DATA_DIR") or "data"),
            ffmpeg_path=get("SCORING_FFMPEG_PATH"),
            ffprobe_path=get("SCORING_FFPROBE_PATH"),
            max_video_bytes=_parse_int(get("SCORING_MAX_VIDEO_BYTES"), 1_073_741_824, minimum=1),
            max_duration_seconds=_parse_int(
                get("SCORING_MAX_DURATION_SECONDS"), 1200, minimum=1
            ),
            engine=(get("SCORING_ENGINE") or "vlm_events").strip(),
            enable_debug_ui=_parse_bool(get("SCORING_ENABLE_DEBUG_UI"), default=False),
            sample_dir=sample_dir,
            static_dir=static_dir,
            prompt_path=prompt_path,
            max_concurrent_jobs=_parse_int(get("SCORING_MAX_CONCURRENT_JOBS"), 2, minimum=1),
            max_queue_size=_parse_int(get("SCORING_MAX_QUEUE_SIZE"), 32, minimum=1),
            retention_days=_parse_int(get("SCORING_RETENTION_DAYS"), 7, minimum=0),
            cors_origins=cors_origins,
            vlm_api_base_url=(get("VLM_API_BASE_URL") or "").strip(),
            vlm_api_key=(get("VLM_API_KEY") or "").strip(),
            vlm_model=(get("VLM_MODEL") or "").strip(),
            vlm_timeout_seconds=_parse_float(get("VLM_TIMEOUT_SECONDS"), 45.0, minimum=1.0),
            vlm_max_retries=_parse_int(get("VLM_MAX_RETRIES"), 2, minimum=0),
            vlm_extraction_fps=_parse_float(get("VLM_EXTRACTION_FPS"), 1.0, minimum=0.1),
            vlm_window_seconds=_parse_float(get("VLM_WINDOW_SECONDS"), 10.0, minimum=1.0),
            vlm_frames_per_window=_parse_int(get("VLM_FRAMES_PER_WINDOW"), 10, minimum=1),
            vlm_retry_backoff_seconds=_parse_float(
                get("VLM_RETRY_BACKOFF_SECONDS"), 1.0, minimum=0.0
            ),
        )
