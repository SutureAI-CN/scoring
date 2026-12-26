"""Engine registry for pluggable scoring implementations.

Future engines (for example, a 4x4 montage phase-segmentation engine following
`vlm-phase-acceptance.md` or a trained kinematic/OSATS scorer) can be registered
via `EngineRegistry.register(...)` and selected with `SCORING_ENGINE`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from suture_scoring.engines.base import ScoringEngine
from suture_scoring.engines.vlm_events import VlmEventsEngine
from suture_scoring.prompts import PromptRegistry, default_prompt_registry

EngineFactory = Callable[[], ScoringEngine]


@dataclass(frozen=True, slots=True)
class EngineSpec:
    """Declarative metadata describing a registered scoring engine."""

    key: str
    factory: EngineFactory
    description: str = ""
    prompt_keys: tuple[str, ...] = ()


class EngineRegistry:
    """Registry mapping engine names to factory callables and descriptor metadata."""

    def __init__(self) -> None:
        self._specs: dict[str, EngineSpec] = {}

    def register(
        self,
        key: str,
        factory: EngineFactory,
        *,
        description: str = "",
        prompt_keys: tuple[str, ...] = (),
    ) -> EngineSpec:
        normalized = key.strip()
        if not normalized:
            raise ValueError("Engine key must be non-empty.")
        spec = EngineSpec(
            key=normalized,
            factory=factory,
            description=description.strip(),
            prompt_keys=tuple(prompt_keys),
        )
        self._specs[normalized] = spec
        return spec

    def get_spec(self, key: str) -> EngineSpec:
        normalized = key.strip()
        spec = self._specs.get(normalized)
        if spec is None:
            available = ", ".join(self.list_engines())
            raise KeyError(
                f"Unknown scoring engine '{normalized}'. Registered engines: {available or '<none>'}"
            )
        return spec

    def get(self, key: str) -> ScoringEngine:
        return self.get_spec(key).factory()

    def list_engines(self) -> list[str]:
        return sorted(self._specs)

    def describe(self) -> list[EngineSpec]:
        return [self._specs[key] for key in self.list_engines()]

    def validate(
        self,
        prompts_dir: Path | None = None,
        prompt_registry: PromptRegistry | None = None,
    ) -> list[str]:
        """Verify registered engines can be instantiated and their declared prompts exist."""
        errors: list[str] = []
        p_reg = prompt_registry if prompt_registry is not None else default_prompt_registry
        for spec in self.describe():
            try:
                engine = spec.factory()
            except Exception as exc:  # pragma: no cover - defensive guard
                errors.append(f"Engine '{spec.key}' factory failed: {exc}")
                continue
            if not getattr(engine, "name", "").strip():
                errors.append(f"Engine '{spec.key}' returned empty name.")
            for p_key in spec.prompt_keys:
                try:
                    p_spec = p_reg.get_spec(p_key)
                except KeyError as exc:
                    errors.append(f"Engine '{spec.key}' references unregistered prompt: {exc}")
                    continue
                if prompts_dir is not None:
                    p_path = prompts_dir / p_spec.filename
                    if not p_path.is_file():
                        errors.append(
                            f"Engine '{spec.key}' prompt '{p_key}' missing file {p_spec.filename}"
                        )
        if prompts_dir is not None:
            errors.extend(p_reg.validate(prompts_dir))
        return errors


def build_default_registry() -> EngineRegistry:
    registry = EngineRegistry()
    registry.register(
        "vlm_events",
        VlmEventsEngine,
        description="Windowed multimodal VLM surgical action event extractor with v1 scoring contract.",
        prompt_keys=("vlm_events_zh",),
    )
    return registry


default_registry = build_default_registry()
