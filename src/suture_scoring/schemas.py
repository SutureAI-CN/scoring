"""Pydantic v2 schemas matching the SutureAI video-scoring API v1 contract."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

JobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]
StageName = Literal[
    "verify",
    "detect_instruments",
    "track_hands",
    "segment_steps",
    "score_dimensions",
]
Severity = Literal["normal", "warning", "error"]
DimensionKey = Literal[
    "efficiency",
    "accuracy",
    "procedural_flow",
    "safety",
    "product_quality",
]

STAGE_ORDER: dict[StageName, int] = {
    "verify": 0,
    "detect_instruments": 1,
    "track_hands": 2,
    "segment_steps": 3,
    "score_dimensions": 4,
}


class ModelInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    version: str


class DimensionScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: DimensionKey
    score: int = Field(..., ge=0, le=100)
    metrics: dict[str, int | float] = Field(default_factory=dict)


class ScoringEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    t: float = Field(..., ge=0.0)
    endT: float | None = Field(default=None, ge=0.0)
    severity: Severity
    code: str = Field(..., min_length=1)
    label: str = Field(..., min_length=1, max_length=60)
    detail: str = ""
    clip: bool = False
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    impact: float | None = Field(default=None, ge=0.0)
    labelZh: str | None = None
    detailZh: str | None = None

    @model_validator(mode="after")
    def _validate_interval(self) -> "ScoringEvent":
        if self.endT is not None and self.endT < self.t:
            raise ValueError("endT must be greater than or equal to t")
        return self


class ScoringResultV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schemaVersion: Literal[1] = 1
    overallScore: int = Field(..., ge=0, le=100)
    confidence: float = Field(..., ge=0.0, le=1.0)
    completed: bool
    durationSeconds: float = Field(..., ge=0.0)
    dimensions: list[DimensionScore]
    events: list[ScoringEvent]
    notes: list[str] = Field(default_factory=list)
    notesZh: list[str] | None = None
    model: ModelInfo
    processingMs: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _validate_events_sorted(self) -> "ScoringResultV1":
        for prev, curr in zip(self.events, self.events[1:]):
            if curr.t < prev.t:
                raise ValueError("events must be sorted in ascending order of t")
        return self


class ErrorBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    message: str
    retryable: bool = False
    userMessage: str | None = None


class ErrorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    error: ErrorBody


class JobCreateResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    jobId: str
    status: JobStatus
    createdAt: str


class JobStatusResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    jobId: str
    status: JobStatus
    progress: float = Field(..., ge=0.0, le=1.0)
    stage: StageName | None = None
    stageMessage: str | None = None
    createdAt: str
    updatedAt: str
    result: ScoringResultV1 | None = None
    error: ErrorBody | None = None


class TaskCapability(BaseModel):
    model_config = ConfigDict(extra="forbid")

    taskId: str
    dimensions: list[DimensionKey]


class CapabilitiesResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schemaVersions: list[int]
    model: ModelInfo
    tasks: list[TaskCapability]
    maxVideoBytes: int
    maxDurationSeconds: int


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    engine: str
    model: ModelInfo
    modelLoaded: bool
    queueLength: int
    runningJobs: int
    ffmpegAvailable: bool
    ffprobeAvailable: bool
