"""Abstract base contract and shared domain types for scoring engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from suture_scoring.config import Settings
from suture_scoring.schemas import (
    DimensionKey,
    ErrorBody,
    ModelInfo,
    ScoringResultV1,
    StageName,
    TaskCapability,
)

TASK_DIMENSIONS: dict[str, list[DimensionKey]] = {
    "simple-suturing": [
        "efficiency",
        "accuracy",
        "procedural_flow",
        "safety",
        "product_quality",
    ],
    "knot-tying": [
        "accuracy",
        "procedural_flow",
        "safety",
        "product_quality",
    ],
    "needle-handling": [
        "efficiency",
        "accuracy",
        "safety",
    ],
}

PhaseLabel = Literal[
    "prep_instruments",
    "threading",
    "knot_tying",
    "idle",
    "uncertain",
]
RoundOutcome = Literal["completed", "interrupted", "unknown"]


class ScoringError(Exception):
    """Structured domain error translated directly into a failed job's ErrorBody."""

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

    def to_error_body(self) -> ErrorBody:
        return ErrorBody(
            code=self.code,
            message=self.message,
            userMessage=self.user_message,
            retryable=self.retryable,
        )


class JobCancelledError(Exception):
    """Internal control-flow signal raised when a running job is cancelled."""


@dataclass(frozen=True, slots=True)
class PhaseSegment:
    """Contiguous surgical phase interval ready for future VLM phase-montage engines.

    Aligns with `vlm-phase-acceptance.md` (5 phase classes, original video seconds,
    round index, and round outcome).
    """

    phase: PhaseLabel
    start_sec: float
    end_sec: float
    round_index: int | None = None
    outcome: RoundOutcome | None = None


@dataclass(slots=True)
class AnalysisContext:
    """Per-job execution context passed to `ScoringEngine.analyze`."""

    job_id: str
    task_id: str
    video_path: Path
    temp_dir: Path
    settings: Settings
    options: dict[str, Any] = field(default_factory=dict)
    report_progress: Callable[[float, StageName, str | None], None] = field(
        default=lambda _progress, _stage, _msg: None
    )
    is_cancelled: Callable[[], bool] = field(default=lambda: False)


class ScoringEngine(ABC):
    """Pluggable scoring backend interface."""

    name: str
    version: str
    supported_tasks: dict[str, list[DimensionKey]]

    def model_info(self) -> ModelInfo:
        return ModelInfo(name=self.name, version=self.version)

    def task_capabilities(self) -> list[TaskCapability]:
        return [
            TaskCapability(taskId=task_id, dimensions=list(dims))
            for task_id, dims in self.supported_tasks.items()
        ]

    def supports_task(self, task_id: str) -> bool:
        return task_id in self.supported_tasks

    def is_ready(self, settings: Settings) -> bool:
        """Return whether the engine has its required runtime prerequisites configured."""
        return True

    @abstractmethod
    def analyze(self, ctx: AnalysisContext) -> ScoringResultV1:
        """Analyze a video and produce a contract-compliant `ScoringResultV1` payload."""
