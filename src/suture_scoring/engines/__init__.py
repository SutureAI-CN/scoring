"""Pluggable scoring engines."""

from suture_scoring.engines.base import (
    TASK_DIMENSIONS,
    AnalysisContext,
    JobCancelledError,
    PhaseSegment,
    ScoringEngine,
    ScoringError,
)
from suture_scoring.engines.registry import EngineRegistry, default_registry
from suture_scoring.engines.vlm_events import VlmEventsEngine

__all__ = [
    "AnalysisContext",
    "EngineRegistry",
    "JobCancelledError",
    "PhaseSegment",
    "ScoringEngine",
    "ScoringError",
    "TASK_DIMENSIONS",
    "VlmEventsEngine",
    "default_registry",
]
