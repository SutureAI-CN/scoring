"""Decoupled prompt template registry and startup/doctor validator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class PromptSpec:
    """Declarative metadata for a decoupled prompt template stored under `prompts/`."""

    key: str
    filename: str
    required_placeholders: tuple[str, ...] = ()
    description: str = ""


class PromptRegistry:
    """Registry mapping normalized prompt keys to external template files."""

    def __init__(self) -> None:
        self._specs: dict[str, PromptSpec] = {}

    @staticmethod
    def _normalize(key: str) -> str:
        return key.strip()

    def register(
        self,
        key: str,
        filename: str,
        *,
        required_placeholders: tuple[str, ...] = (),
        description: str = "",
    ) -> PromptSpec:
        normalized = self._normalize(key)
        if not normalized:
            raise ValueError("Prompt key must be non-empty.")
        clean_filename = filename.strip()
        if not clean_filename or "/" in clean_filename or "\\" in clean_filename:
            raise ValueError(f"Prompt filename must be a single file name, got {filename!r}.")
        spec = PromptSpec(
            key=normalized,
            filename=clean_filename,
            required_placeholders=tuple(required_placeholders),
            description=description.strip(),
        )
        self._specs[normalized] = spec
        return spec

    def get_spec(self, key: str) -> PromptSpec:
        normalized = self._normalize(key)
        spec = self._specs.get(normalized)
        if spec is None:
            available = ", ".join(self.list_keys()) or "<none>"
            raise KeyError(
                f"Unknown prompt template '{normalized}'. Registered prompts: {available}"
            )
        return spec

    def list_keys(self) -> list[str]:
        return sorted(self._specs)

    def describe(self) -> list[PromptSpec]:
        return [self._specs[key] for key in self.list_keys()]

    def resolve_path(self, prompts_dir: Path, key: str) -> Path:
        spec = self.get_spec(key)
        return prompts_dir / spec.filename

    def load_text(self, prompts_dir: Path, key: str) -> str:
        path = self.resolve_path(prompts_dir, key)
        if not path.is_file():
            raise FileNotFoundError(f"Prompt template '{key}' not found at {path}")
        return path.read_text(encoding="utf-8")

    def validate(self, prompts_dir: Path) -> list[str]:
        """Validate all registered prompt files exist and contain required `$placeholders`."""
        errors: list[str] = []
        for spec in self.describe():
            path = prompts_dir / spec.filename
            if not path.is_file():
                errors.append(f"Prompt '{spec.key}' missing file: {spec.filename}")
                continue
            text = path.read_text(encoding="utf-8")
            if not text.strip():
                errors.append(f"Prompt '{spec.key}' file is empty: {spec.filename}")
                continue
            for placeholder in spec.required_placeholders:
                token = f"${placeholder}"
                braced = f"${{{placeholder}}}"
                if token not in text and braced not in text:
                    errors.append(
                        f"Prompt '{spec.key}' ({spec.filename}) missing placeholder '{token}'"
                    )
        return errors


def build_default_prompt_registry() -> PromptRegistry:
    registry = PromptRegistry()
    registry.register(
        "vlm_events_zh",
        "vlm_events_zh.txt",
        required_placeholders=(
            "task_id",
            "start_sec",
            "end_sec",
            "extraction_fps",
            "stitch_round",
            "attempt_counts",
        ),
        description="Windowed Chinese surgical action event extraction prompt for VlmEventsEngine.",
    )
    return registry


default_prompt_registry = build_default_prompt_registry()
