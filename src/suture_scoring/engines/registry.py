"""Engine registry for pluggable scoring implementations.

Future engines (for example, a 4x4 montage phase-segmentation engine following
`vlm-phase-acceptance.md` or a trained kinematic/OSATS scorer) can be registered
via `EngineRegistry.register(...)` and selected with `SCORING_ENGINE`.
"""

from __future__ import annotations

from collections.abc import Callable

from suture_scoring.engines.base import ScoringEngine
from suture_scoring.engines.vlm_events import VlmEventsEngine

EngineFactory = Callable[[], ScoringEngine]


class EngineRegistry:
    """Registry mapping engine names to factory callables."""

    def __init__(self) -> None:
        self._factories: dict[str, EngineFactory] = {}

    def register(self, key: str, factory: EngineFactory) -> None:
        normalized = key.strip()
        if not normalized:
            raise ValueError("Engine key must be non-empty.")
        self._factories[normalized] = factory

    def get(self, key: str) -> ScoringEngine:
        normalized = key.strip()
        if normalized not in self._factories:
            available = ", ".join(sorted(self._factories))
            raise KeyError(
                f"Unknown scoring engine '{normalized}'. Registered engines: {available or '<none>'}"
            )
        return self._factories[normalized]()

    def list_engines(self) -> list[str]:
        return sorted(self._factories)


def build_default_registry() -> EngineRegistry:
    registry = EngineRegistry()
    registry.register("vlm_events", VlmEventsEngine)
    return registry


default_registry = build_default_registry()
