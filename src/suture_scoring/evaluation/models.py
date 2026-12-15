"""Strict Pydantic v2 domain models for offline phase-segmentation evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from suture_scoring.engines.base import PhaseLabel, PhaseSegment, RoundOutcome

ALL_PHASES: tuple[PhaseLabel, ...] = (
    "prep_instruments",
    "threading",
    "knot_tying",
    "idle",
    "uncertain",
)
CORE_PHASES: tuple[PhaseLabel, ...] = (
    "prep_instruments",
    "threading",
    "knot_tying",
)
BOUNDARY_PHASES: tuple[PhaseLabel, ...] = (
    "threading",
    "knot_tying",
)
AUXILIARY_PHASES: tuple[PhaseLabel, ...] = (
    "uncertain",
    "idle",
)


class TimelineInterval(BaseModel):
    """Single phase interval expressed in original video seconds."""

    model_config = ConfigDict(extra="forbid")

    phase: PhaseLabel
    startSec: float
    endSec: float
    roundIndex: int | None = Field(default=None, ge=1)
    trueStartUnknown: bool = False

    @classmethod
    def from_phase_segment(
        cls,
        segment: PhaseSegment,
        *,
        true_start_unknown: bool = False,
    ) -> "TimelineInterval":
        """Convert an engine `PhaseSegment` dataclass into a `TimelineInterval`."""
        return cls(
            phase=segment.phase,
            startSec=segment.start_sec,
            endSec=segment.end_sec,
            roundIndex=segment.round_index,
            trueStartUnknown=true_start_unknown,
        )

    def to_phase_segment(self, *, outcome: RoundOutcome | None = None) -> PhaseSegment:
        """Convert this `TimelineInterval` back into an engine `PhaseSegment`."""
        return PhaseSegment(
            phase=self.phase,
            start_sec=self.startSec,
            end_sec=self.endSec,
            round_index=self.roundIndex,
            outcome=outcome,
        )

    @classmethod
    def from_phase_segments(
        cls,
        segments: Sequence[PhaseSegment],
        *,
        true_start_unknown_first: bool = False,
    ) -> list["TimelineInterval"]:
        """Convert a sequence of `PhaseSegment` dataclasses into `TimelineInterval` models."""
        return from_phase_segments(
            segments,
            true_start_unknown_first=true_start_unknown_first,
        )

    @staticmethod
    def to_phase_segments(
        intervals: Sequence["TimelineInterval"],
        *,
        rounds: Sequence["RoundRecord"] | None = None,
    ) -> list[PhaseSegment]:
        """Convert a sequence of `TimelineInterval` models into `PhaseSegment` dataclasses."""
        return to_phase_segments(intervals, rounds=rounds)


class RoundRecord(BaseModel):
    """Practice round span and outcome metadata."""

    model_config = ConfigDict(extra="forbid")

    roundIndex: int = Field(..., ge=1)
    startSec: float
    endSec: float
    outcome: RoundOutcome
    interruptedAtSec: float | None = Field(default=None, ge=0.0)


class VideoTimeline(BaseModel):
    """Complete phase timeline and round metadata for a single video."""

    model_config = ConfigDict(extra="forbid")

    videoId: str = Field(..., min_length=1)
    durationSeconds: float = Field(..., gt=0.0)
    intervals: list[TimelineInterval]
    rounds: list[RoundRecord] = Field(default_factory=list)

    @classmethod
    def from_phase_segments(
        cls,
        video_id: str,
        duration_seconds: float,
        segments: Sequence[PhaseSegment],
        *,
        rounds: Sequence[RoundRecord] | None = None,
        true_start_unknown_first: bool = False,
    ) -> "VideoTimeline":
        """Build a `VideoTimeline` from engine `PhaseSegment` dataclasses."""
        return cls(
            videoId=video_id,
            durationSeconds=duration_seconds,
            intervals=from_phase_segments(
                segments,
                true_start_unknown_first=true_start_unknown_first,
            ),
            rounds=list(rounds) if rounds is not None else [],
        )

    def to_phase_segments(self) -> list[PhaseSegment]:
        """Export intervals as `PhaseSegment` dataclasses annotated with round outcomes."""
        return to_phase_segments(self.intervals, rounds=self.rounds)


class RunMetadata(BaseModel):
    """Optional evaluation run metadata for comparing sampling/prompting setups."""

    model_config = ConfigDict(extra="forbid")

    modelVersion: str | None = None
    montageCount: int | None = Field(default=None, ge=0)
    apiCallCount: int | None = Field(default=None, ge=0)
    totalElapsedSeconds: float | None = Field(default=None, ge=0.0)
    estimatedCostUsd: float | None = Field(default=None, ge=0.0)


class StructureCheckResult(BaseModel):
    """Result of the output-structure & contiguous-coverage gate."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    errors: list[str] = Field(default_factory=list)
    hasAdjacentDuplicatePhases: bool = False


class ClassPerSecondMetric(BaseModel):
    """Per-second classification metrics for a single phase class."""

    model_config = ConfigDict(extra="forbid")

    phase: PhaseLabel
    tp: int = Field(..., ge=0)
    fp: int = Field(..., ge=0)
    fn: int = Field(..., ge=0)
    supportSeconds: int = Field(..., ge=0)
    precision: float = Field(..., ge=0.0, le=1.0)
    recall: float = Field(..., ge=0.0, le=1.0)
    f1: float = Field(..., ge=0.0, le=1.0)


class PerSecondEvaluation(BaseModel):
    """Aggregated per-second phase content evaluation across core and auxiliary classes."""

    model_config = ConfigDict(extra="forbid")

    totalSeconds: int = Field(..., ge=0)
    perClass: dict[PhaseLabel, ClassPerSecondMetric]
    coreMacroF1: float = Field(..., ge=0.0, le=1.0)
    insufficientSupport: bool = False
    missingCoreClasses: list[PhaseLabel] = Field(default_factory=list)
    passed: bool
    uncertainRecall: float | None = Field(default=None, ge=0.0, le=1.0)
    uncertainSupportSeconds: int = Field(default=0, ge=0)
    idleRecall: float | None = Field(default=None, ge=0.0, le=1.0)
    idleSupportSeconds: int = Field(default=0, ge=0)
    missingClasses: list[PhaseLabel] = Field(default_factory=list)
    auxiliaryPassed: bool


class BoundaryPoint(BaseModel):
    """Single visible phase onset timestamp for unmatched GT or FP diagnostics."""

    model_config = ConfigDict(extra="forbid")

    videoId: str
    roundIndex: int | None = None
    phase: PhaseLabel
    sec: float


class BoundaryPair(BaseModel):
    """Matched ground-truth and predicted phase onset pair."""

    model_config = ConfigDict(extra="forbid")

    videoId: str
    roundIndex: int | None = None
    phase: PhaseLabel
    gtSec: float
    predSec: float
    absErrorSec: float = Field(..., ge=0.0)


class ClassBoundaryMetric(BaseModel):
    """Boundary localization metrics for a single target phase class."""

    model_config = ConfigDict(extra="forbid")

    phase: PhaseLabel
    gtCount: int = Field(..., ge=0)
    predCount: int = Field(..., ge=0)
    matchedCount: int = Field(..., ge=0)
    falsePositiveCount: int = Field(..., ge=0)
    falseNegativeCount: int = Field(..., ge=0)
    precision: float = Field(..., ge=0.0, le=1.0)
    recall: float = Field(..., ge=0.0, le=1.0)
    pairs: list[BoundaryPair] = Field(default_factory=list)
    unmatchedGt: list[BoundaryPoint] = Field(default_factory=list)
    unmatchedPred: list[BoundaryPoint] = Field(default_factory=list)


class BoundaryEvaluation(BaseModel):
    """Aggregated boundary localization evaluation across threading and knot_tying."""

    model_config = ConfigDict(extra="forbid")

    toleranceSec: float = Field(..., gt=0.0)
    perClass: dict[PhaseLabel, ClassBoundaryMetric]
    totalMatchedCount: int = Field(..., ge=0)
    p90AbsErrorSec: float | None = Field(default=None, ge=0.0)
    insufficientSupport: bool = False
    passed: bool


class MultiRoundEvaluation(BaseModel):
    """Multi-round structure and recording-interruption outcome evaluation."""

    model_config = ConfigDict(extra="forbid")

    multiRoundVideoCount: int = Field(..., ge=0)
    multiRoundPassedCount: int = Field(..., ge=0)
    interruptedRoundCount: int = Field(..., ge=0)
    interruptedRoundMatchedCount: int = Field(..., ge=0)
    falseCompletedCount: int = Field(..., ge=0)
    errors: list[str] = Field(default_factory=list)
    passed: bool


class ShiftInvarianceEvaluation(BaseModel):
    """Montage cut-point shift-invariance evaluation."""

    model_config = ConfigDict(extra="forbid")

    videoCount: int = Field(..., ge=0)
    addedStarts: int = Field(..., ge=0)
    lostStarts: int = Field(..., ge=0)
    maxOffsetSec: float = Field(..., ge=0.0)
    toleranceSec: float = Field(..., gt=0.0)
    errors: list[str] = Field(default_factory=list)
    passed: bool


class DemoAnchorCheck(BaseModel):
    """Single anchor assertion in the 116s demo regression check."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    expectedSec: float | None = None
    actualSec: float | None = None
    absErrorSec: float | None = Field(default=None, ge=0.0)
    toleranceSec: float | None = Field(default=None, ge=0.0)
    passed: bool
    detail: str = ""


class DemoRegressionResult(BaseModel):
    """Full regression result for the canonical 116s two-round demo recording."""

    model_config = ConfigDict(extra="forbid")

    sourceType: Literal["timeline", "events_v1"]
    toleranceSec: float = Field(..., gt=0.0)
    passed: bool
    checks: list[DemoAnchorCheck] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class VideoDiagnostic(BaseModel):
    """Per-video replayable error diagnostics and summary."""

    model_config = ConfigDict(extra="forbid")

    videoId: str
    durationSeconds: float
    predictionMissing: bool = False
    structure: StructureCheckResult
    gtRoundCount: int = Field(..., ge=0)
    predRoundCount: int = Field(..., ge=0)
    gtRoundOutcomes: list[RoundOutcome] = Field(default_factory=list)
    predRoundOutcomes: list[RoundOutcome] = Field(default_factory=list)
    matchedBoundaries: list[BoundaryPair] = Field(default_factory=list)
    missedBoundaries: list[BoundaryPoint] = Field(default_factory=list)
    falseAlarmBoundaries: list[BoundaryPoint] = Field(default_factory=list)
    replayErrorTimestampsSec: list[float] = Field(default_factory=list)
    misclassifiedSecondsCount: int = Field(default=0, ge=0)
    multiRoundErrors: list[str] = Field(default_factory=list)
    passed: bool


class DatasetAcceptanceReport(BaseModel):
    """Complete dataset-level acceptance report aggregating all gates."""

    model_config = ConfigDict(extra="forbid")

    videoCount: int = Field(..., ge=0)
    evaluatedVideoCount: int = Field(..., ge=0)
    missingPredictionVideoIds: list[str] = Field(default_factory=list)
    structurePassed: bool
    perSecond: PerSecondEvaluation
    boundary: BoundaryEvaluation
    multiRound: MultiRoundEvaluation
    shiftInvariance: ShiftInvarianceEvaluation | None = None
    videoDiagnostics: list[VideoDiagnostic] = Field(default_factory=list)
    metadata: RunMetadata | None = None
    overallPassed: bool


def from_phase_segments(
    segments: Sequence[PhaseSegment],
    *,
    true_start_unknown_first: bool = False,
) -> list[TimelineInterval]:
    """Convert engine `PhaseSegment` dataclasses to `TimelineInterval` models."""
    return [
        TimelineInterval.from_phase_segment(
            segment,
            true_start_unknown=(true_start_unknown_first and idx == 0),
        )
        for idx, segment in enumerate(segments)
    ]


def to_phase_segments(
    intervals: Sequence[TimelineInterval],
    *,
    rounds: Sequence[RoundRecord] | None = None,
) -> list[PhaseSegment]:
    """Convert `TimelineInterval` models to engine `PhaseSegment` dataclasses."""
    outcome_by_round: dict[int, RoundOutcome] = (
        {record.roundIndex: record.outcome for record in rounds} if rounds else {}
    )
    return [
        interval.to_phase_segment(
            outcome=(
                outcome_by_round.get(interval.roundIndex)
                if interval.roundIndex is not None
                else None
            )
        )
        for interval in intervals
    ]
