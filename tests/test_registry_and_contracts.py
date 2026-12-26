"""Unit tests for EngineRegistry, PromptRegistry, and ScoringResultV1 contract parity."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from suture_scoring.engines.registry import EngineRegistry, default_registry
from suture_scoring.prompts import PromptRegistry, default_prompt_registry
from suture_scoring.schemas import DimensionScore, ModelInfo, ScoringEvent, ScoringResultV1

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_default_engine_and_prompt_registries_validate_cleanly() -> None:
    specs = default_registry.describe()
    assert [s.key for s in specs] == ["vlm_events"]
    assert specs[0].prompt_keys == ("vlm_events_zh",)
    assert specs[0].description

    errors = default_registry.validate(prompts_dir=REPO_ROOT / "prompts")
    assert errors == []
    assert default_prompt_registry.list_keys() == ["vlm_events_zh"]


def test_prompt_registry_catches_missing_files_and_placeholders(tmp_path: Path) -> None:
    reg = PromptRegistry()
    reg.register(
        "custom_prompt",
        "custom.txt",
        required_placeholders=("task_id", "window_start"),
    )
    assert any("missing file" in e for e in reg.validate(tmp_path))

    (tmp_path / "custom.txt").write_text("Task: $task_id only\n", encoding="utf-8")
    errs = reg.validate(tmp_path)
    assert any("$window_start" in e for e in errs)

    (tmp_path / "custom.txt").write_text("Task: $task_id at $window_start\n", encoding="utf-8")
    assert reg.validate(tmp_path) == []

    with pytest.raises(ValueError, match="single file name"):
        reg.register("bad", "../escape.txt")


def test_engine_registry_detects_unregistered_prompt_key() -> None:
    reg = EngineRegistry()
    reg.register(
        "vlm_events",
        default_registry.get_spec("vlm_events").factory,
        prompt_keys=("missing_prompt_key",),
    )
    errs = reg.validate()
    assert any("unregistered prompt" in e for e in errs)


def test_scoring_result_v1_supports_notes_zh_and_forbids_unknown_fields() -> None:
    result = ScoringResultV1(
        schemaVersion=1,
        overallScore=74,
        confidence=0.81,
        completed=False,
        durationSeconds=118.2,
        dimensions=[DimensionScore(key="efficiency", score=74, metrics={"idleRatio": 0.14})],
        events=[
            ScoringEvent(
                t=12.0,
                endT=18.5,
                severity="warning",
                code="insertion_retry",
                label="Repeated needle insertion attempt",
                labelZh="重复进针尝试",
                detail="Second insertion attempt.",
                detailZh="二次进针。",
                clip=True,
                confidence=0.84,
                impact=3.5,
            )
        ],
        notes=["Recording ended before completion."],
        notesZh=["录像在完成前结束。"],
        model=ModelInfo(name="vlm_events", version="0.2.0"),
        processingMs=14820,
    )
    dumped = result.model_dump(exclude_none=True)
    assert dumped["notesZh"] == ["录像在完成前结束。"]
    assert dumped["processingMs"] == 14820

    with pytest.raises(ValidationError):
        ScoringResultV1.model_validate({**dumped, "narrative": {"summary": "forbidden"}})
