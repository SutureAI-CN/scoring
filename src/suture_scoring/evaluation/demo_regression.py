"""Canonical 116-second two-round demo video anchor regression checks (§4)."""

from __future__ import annotations

import math

from suture_scoring.evaluation.metrics import (
    DEFAULT_EPSILON,
    SEAM_EPSILON,
    validate_timeline_structure,
)
from suture_scoring.evaluation.models import (
    DemoAnchorCheck,
    DemoRegressionResult,
    RoundRecord,
    TimelineInterval,
    VideoTimeline,
)
from suture_scoring.schemas import ScoringEvent, ScoringResultV1

DEMO_DURATION_SEC = 116.0
DEMO_ROUND1_START_SEC = 2.0
DEMO_ROUND1_WRONG_TOOL_SEC = 3.0
DEMO_ROUND1_THREADING_START_SEC = 17.0
DEMO_ROUND1_THREADING_FAILED_SEC = 26.0
DEMO_ROUND1_THREADING_SUCCESS_SEC = 35.0
DEMO_ROUND1_KNOT_START_SEC = 45.0
DEMO_ROUND1_KNOT_LAST_THROW_SEC = 62.0
DEMO_ROUND1_COMPLETE_SEC = 73.0
DEMO_ROUND2_START_SEC = 83.0
DEMO_ROUND2_THREADING_START_SEC = 96.0
DEMO_ROUND2_INTERRUPTED_SEC = 114.0

DEFAULT_DEMO_TOLERANCE_SEC = 1.0

_INTERRUPTION_NOTE_KEYWORDS = ("interrupt", "中断", "截断", "no further footage")


def _require_positive_finite_tolerance(tolerance_sec: float) -> float:
    if (
        isinstance(tolerance_sec, bool)
        or not isinstance(tolerance_sec, (int, float))
        or not math.isfinite(tolerance_sec)
        or tolerance_sec <= 0.0
    ):
        raise ValueError(f"tolerance_sec must be finite and > 0, got {tolerance_sec!r}")
    return float(tolerance_sec)


def _finite_or_none(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return value


def _within_tolerance(
    actual: float,
    expected: float,
    tolerance_sec: float,
) -> tuple[bool, float | None]:
    if not (
        math.isfinite(actual)
        and math.isfinite(expected)
        and math.isfinite(tolerance_sec)
    ):
        return False, None
    abs_err = abs(actual - expected)
    return abs_err <= tolerance_sec + SEAM_EPSILON, abs_err


def _find_round(rounds: list[RoundRecord], round_index: int) -> RoundRecord | None:
    for rnd in rounds:
        if rnd.roundIndex == round_index:
            return rnd
    return None


def _round_phase_intervals(
    intervals: list[TimelineInterval],
    round_index: int,
    phase: str,
) -> list[TimelineInterval]:
    return [
        iv
        for iv in intervals
        if iv.roundIndex == round_index and iv.phase == phase
    ]


def evaluate_demo_timeline(
    timeline: VideoTimeline,
    *,
    tolerance_sec: float = DEFAULT_DEMO_TOLERANCE_SEC,
) -> DemoRegressionResult:
    """Validate the canonical 116s two-round demo recording anchors on a `VideoTimeline`."""
    tolerance_sec = _require_positive_finite_tolerance(tolerance_sec)
    checks: list[DemoAnchorCheck] = []
    errors: list[str] = []

    def record(check: DemoAnchorCheck) -> None:
        checks.append(check)
        if not check.passed:
            errors.append(f"{check.name}: {check.detail or check.description}")

    # 1. Structure & full 116s continuous coverage
    structure = validate_timeline_structure(timeline)
    dur_ok, dur_err = _within_tolerance(
        timeline.durationSeconds,
        DEMO_DURATION_SEC,
        tolerance_sec,
    )
    end_covers_duration = (
        bool(timeline.intervals)
        and math.isfinite(timeline.durationSeconds)
        and math.isfinite(timeline.intervals[-1].endSec)
        and abs(timeline.intervals[-1].endSec - timeline.durationSeconds) <= DEFAULT_EPSILON
    )
    struct_passed = structure.passed and dur_ok and end_covers_duration
    struct_detail_parts: list[str] = []
    if not structure.passed:
        struct_detail_parts.append("; ".join(structure.errors))
    if not dur_ok:
        if dur_err is None:
            struct_detail_parts.append(
                f"durationSeconds={timeline.durationSeconds} is non-finite"
            )
        else:
            struct_detail_parts.append(
                f"durationSeconds={timeline.durationSeconds} differs from {DEMO_DURATION_SEC}s by {dur_err:.2f}s"
            )
    if not end_covers_duration:
        struct_detail_parts.append("intervals do not cover continuously to durationSeconds")
    record(
        DemoAnchorCheck(
            name="timeline_structure",
            description="Timeline is contiguous from 0.0s to ~116.0s with no unmerged duplicate phases",
            expectedSec=DEMO_DURATION_SEC,
            actualSec=(
                _finite_or_none(timeline.intervals[-1].endSec)
                if timeline.intervals
                else None
            ),
            absErrorSec=dur_err if timeline.intervals else None,
            toleranceSec=tolerance_sec,
            passed=struct_passed,
            detail="; ".join(struct_detail_parts) or "contiguous coverage verified",
        )
    )

    # 2. Exact two rounds [1, 2]
    round_indices = [r.roundIndex for r in timeline.rounds]
    r1 = _find_round(timeline.rounds, 1)
    r2 = _find_round(timeline.rounds, 2)
    rounds_ok = round_indices == [1, 2] and r1 is not None and r2 is not None
    record(
        DemoAnchorCheck(
            name="two_rounds_present",
            description="Timeline contains exactly rounds [1, 2] in ascending order",
            passed=rounds_ok,
            detail=f"observed round indices: {round_indices}",
        )
    )

    # 3. Round 1 start at 2.0s (±tol)
    if r1 is None:
        record(
            DemoAnchorCheck(
                name="round_1_start",
                description="Round 1 starts at 2.0s",
                expectedSec=DEMO_ROUND1_START_SEC,
                toleranceSec=tolerance_sec,
                passed=False,
                detail="round 1 missing",
            )
        )
    else:
        ok, err = _within_tolerance(r1.startSec, DEMO_ROUND1_START_SEC, tolerance_sec)
        record(
            DemoAnchorCheck(
                name="round_1_start",
                description="Round 1 starts at 2.0s",
                expectedSec=DEMO_ROUND1_START_SEC,
                actualSec=_finite_or_none(r1.startSec),
                absErrorSec=err,
                toleranceSec=tolerance_sec,
                passed=ok,
                detail=f"round 1 startSec={r1.startSec:.2f}s",
            )
        )

    # 4. Round 1 single continuous threading phase starting at 17.0s and spanning past 26s->27s retry to >= 35s - tol
    r1_threading = _round_phase_intervals(timeline.intervals, 1, "threading")
    if not r1_threading:
        record(
            DemoAnchorCheck(
                name="round_1_threading_start",
                description="Round 1 threading starts at 17.0s",
                expectedSec=DEMO_ROUND1_THREADING_START_SEC,
                toleranceSec=tolerance_sec,
                passed=False,
                detail="no round 1 threading interval found",
            )
        )
        record(
            DemoAnchorCheck(
                name="round_1_threading_continuity",
                description="Round 1 threading is a single continuous interval spanning the 26s->27s retry (>= 34.0s)",
                expectedSec=DEMO_ROUND1_THREADING_SUCCESS_SEC,
                toleranceSec=tolerance_sec,
                passed=False,
                detail="no round 1 threading interval found",
            )
        )
    else:
        first_th = r1_threading[0]
        start_ok, start_err = _within_tolerance(
            first_th.startSec,
            DEMO_ROUND1_THREADING_START_SEC,
            tolerance_sec,
        )
        record(
            DemoAnchorCheck(
                name="round_1_threading_start",
                description="Round 1 threading starts at 17.0s",
                expectedSec=DEMO_ROUND1_THREADING_START_SEC,
                actualSec=_finite_or_none(first_th.startSec),
                absErrorSec=start_err,
                toleranceSec=tolerance_sec,
                passed=start_ok,
                detail=f"first round 1 threading startSec={first_th.startSec:.2f}s",
            )
        )

        min_end = DEMO_ROUND1_THREADING_SUCCESS_SEC - tolerance_sec
        single_ok = len(r1_threading) == 1
        end_finite = math.isfinite(first_th.endSec)
        span_ok = end_finite and first_th.endSec >= min_end - SEAM_EPSILON
        detail_parts = [f"count={len(r1_threading)}", f"endSec={first_th.endSec:.2f}s (min {min_end:.2f}s)"]
        if not single_ok:
            detail_parts.append("threading retry was split into multiple intervals")
        if not end_finite:
            detail_parts.append("endSec is non-finite")
        record(
            DemoAnchorCheck(
                name="round_1_threading_continuity",
                description="Round 1 threading is a single continuous interval spanning the 26s->27s retry",
                expectedSec=DEMO_ROUND1_THREADING_SUCCESS_SEC,
                actualSec=_finite_or_none(first_th.endSec),
                absErrorSec=(
                    max(0.0, DEMO_ROUND1_THREADING_SUCCESS_SEC - first_th.endSec)
                    if end_finite
                    else None
                ),
                toleranceSec=tolerance_sec,
                passed=single_ok and span_ok,
                detail=", ".join(detail_parts),
            )
        )

    # 5. Round 1 single continuous knot_tying phase starting at 45.0s and spanning throws at 53s, 58s, 62s (endSec >= 62.0)
    r1_knot = _round_phase_intervals(timeline.intervals, 1, "knot_tying")
    if not r1_knot:
        record(
            DemoAnchorCheck(
                name="round_1_knot_start",
                description="Round 1 knot_tying starts at 45.0s",
                expectedSec=DEMO_ROUND1_KNOT_START_SEC,
                toleranceSec=tolerance_sec,
                passed=False,
                detail="no round 1 knot_tying interval found",
            )
        )
        record(
            DemoAnchorCheck(
                name="round_1_knot_continuity",
                description="Round 1 knot_tying is a single continuous interval spanning throws through 62.0s",
                expectedSec=DEMO_ROUND1_KNOT_LAST_THROW_SEC,
                passed=False,
                detail="no round 1 knot_tying interval found",
            )
        )
    else:
        first_kn = r1_knot[0]
        start_ok, start_err = _within_tolerance(
            first_kn.startSec,
            DEMO_ROUND1_KNOT_START_SEC,
            tolerance_sec,
        )
        record(
            DemoAnchorCheck(
                name="round_1_knot_start",
                description="Round 1 knot_tying starts at 45.0s",
                expectedSec=DEMO_ROUND1_KNOT_START_SEC,
                actualSec=_finite_or_none(first_kn.startSec),
                absErrorSec=start_err,
                toleranceSec=tolerance_sec,
                passed=start_ok,
                detail=f"first round 1 knot_tying startSec={first_kn.startSec:.2f}s",
            )
        )

        single_ok = len(r1_knot) == 1
        end_finite = math.isfinite(first_kn.endSec)
        span_ok = end_finite and first_kn.endSec >= DEMO_ROUND1_KNOT_LAST_THROW_SEC - SEAM_EPSILON
        detail_parts = [
            f"count={len(r1_knot)}",
            f"endSec={first_kn.endSec:.2f}s (min {DEMO_ROUND1_KNOT_LAST_THROW_SEC:.2f}s)",
        ]
        if not single_ok:
            detail_parts.append("continuous knot throws were split into multiple intervals")
        if not end_finite:
            detail_parts.append("endSec is non-finite")
        record(
            DemoAnchorCheck(
                name="round_1_knot_continuity",
                description="Round 1 knot_tying is a single continuous interval spanning throws at 53s, 58s, 62s",
                expectedSec=DEMO_ROUND1_KNOT_LAST_THROW_SEC,
                actualSec=_finite_or_none(first_kn.endSec),
                absErrorSec=(
                    max(0.0, DEMO_ROUND1_KNOT_LAST_THROW_SEC - first_kn.endSec)
                    if end_finite
                    else None
                ),
                toleranceSec=0.0,
                passed=single_ok and span_ok,
                detail=", ".join(detail_parts),
            )
        )

    # 6. Round 1 completes at 73.0s (±tol) with outcome == "completed"
    if r1 is None:
        record(
            DemoAnchorCheck(
                name="round_1_complete",
                description="Round 1 completes at 73.0s with outcome='completed'",
                expectedSec=DEMO_ROUND1_COMPLETE_SEC,
                toleranceSec=tolerance_sec,
                passed=False,
                detail="round 1 missing",
            )
        )
    else:
        end_ok, end_err = _within_tolerance(r1.endSec, DEMO_ROUND1_COMPLETE_SEC, tolerance_sec)
        outcome_ok = r1.outcome == "completed"
        record(
            DemoAnchorCheck(
                name="round_1_complete",
                description="Round 1 completes at 73.0s with outcome='completed'",
                expectedSec=DEMO_ROUND1_COMPLETE_SEC,
                actualSec=_finite_or_none(r1.endSec),
                absErrorSec=end_err,
                toleranceSec=tolerance_sec,
                passed=end_ok and outcome_ok,
                detail=f"endSec={r1.endSec:.2f}s, outcome={r1.outcome!r}",
            )
        )

    # 7. Inter-round gap and Round 2 start at 83.0s (±tol)
    if r1 is None or r2 is None:
        record(
            DemoAnchorCheck(
                name="inter_round_gap",
                description="Inter-round gap preserved between Round 1 end and Round 2 start",
                passed=False,
                detail="cannot check inter-round gap because round 1 or round 2 is missing",
            )
        )
    else:
        bounds_finite = math.isfinite(r1.endSec) and math.isfinite(r2.startSec)
        gap_sec = (r2.startSec - r1.endSec) if bounds_finite else None
        gap_ok = gap_sec is not None and gap_sec > DEFAULT_EPSILON
        record(
            DemoAnchorCheck(
                name="inter_round_gap",
                description="Inter-round gap preserved between Round 1 end and Round 2 start",
                actualSec=max(0.0, gap_sec) if gap_sec is not None else None,
                passed=gap_ok,
                detail=(
                    f"r1.endSec={r1.endSec:.2f}s -> r2.startSec={r2.startSec:.2f}s "
                    f"(gap={gap_sec:.2f}s)"
                    if gap_sec is not None
                    else f"non-finite round boundary (r1.endSec={r1.endSec}, r2.startSec={r2.startSec})"
                ),
            )
        )

    if r2 is None:
        record(
            DemoAnchorCheck(
                name="round_2_start",
                description="Round 2 starts at 83.0s",
                expectedSec=DEMO_ROUND2_START_SEC,
                toleranceSec=tolerance_sec,
                passed=False,
                detail="round 2 missing",
            )
        )
    else:
        ok, err = _within_tolerance(r2.startSec, DEMO_ROUND2_START_SEC, tolerance_sec)
        record(
            DemoAnchorCheck(
                name="round_2_start",
                description="Round 2 starts at 83.0s",
                expectedSec=DEMO_ROUND2_START_SEC,
                actualSec=_finite_or_none(r2.startSec),
                absErrorSec=err,
                toleranceSec=tolerance_sec,
                passed=ok,
                detail=f"round 2 startSec={r2.startSec:.2f}s",
            )
        )

    # 8. Round 2 threading starts at 96.0s (±tol)
    r2_threading = _round_phase_intervals(timeline.intervals, 2, "threading")
    if not r2_threading:
        record(
            DemoAnchorCheck(
                name="round_2_threading_start",
                description="Round 2 threading starts at 96.0s",
                expectedSec=DEMO_ROUND2_THREADING_START_SEC,
                toleranceSec=tolerance_sec,
                passed=False,
                detail="no round 2 threading interval found",
            )
        )
    else:
        first_r2_th = r2_threading[0]
        ok, err = _within_tolerance(
            first_r2_th.startSec,
            DEMO_ROUND2_THREADING_START_SEC,
            tolerance_sec,
        )
        record(
            DemoAnchorCheck(
                name="round_2_threading_start",
                description="Round 2 threading starts at 96.0s",
                expectedSec=DEMO_ROUND2_THREADING_START_SEC,
                actualSec=_finite_or_none(first_r2_th.startSec),
                absErrorSec=err,
                toleranceSec=tolerance_sec,
                passed=ok,
                detail=f"round 2 threading startSec={first_r2_th.startSec:.2f}s",
            )
        )

    # 9. Round 2 outcome is "interrupted" with interruptedAtSec at 114.0s (±tol), covering continuously to 116.0s
    if r2 is None:
        record(
            DemoAnchorCheck(
                name="round_2_interrupted",
                description="Round 2 outcome='interrupted' with interruptedAtSec=114.0s and coverage to 116.0s",
                expectedSec=DEMO_ROUND2_INTERRUPTED_SEC,
                toleranceSec=tolerance_sec,
                passed=False,
                detail="round 2 missing",
            )
        )
    else:
        outcome_ok = r2.outcome == "interrupted"
        int_at = r2.interruptedAtSec
        if int_at is None:
            int_ok = False
            int_err = None
        else:
            int_ok, int_err = _within_tolerance(
                int_at,
                DEMO_ROUND2_INTERRUPTED_SEC,
                tolerance_sec,
            )
        covers_116 = (
            bool(timeline.intervals)
            and math.isfinite(timeline.intervals[-1].endSec)
            and abs(timeline.intervals[-1].endSec - DEMO_DURATION_SEC)
            <= tolerance_sec + SEAM_EPSILON
        )
        detail_parts = [
            f"outcome={r2.outcome!r}",
            f"interruptedAtSec={int_at}",
            f"timelineEnd={timeline.intervals[-1].endSec if timeline.intervals else None}",
        ]
        record(
            DemoAnchorCheck(
                name="round_2_interrupted",
                description="Round 2 outcome='interrupted' with interruptedAtSec=114.0s and coverage to 116.0s",
                expectedSec=DEMO_ROUND2_INTERRUPTED_SEC,
                actualSec=_finite_or_none(int_at),
                absErrorSec=int_err,
                toleranceSec=tolerance_sec,
                passed=outcome_ok and int_ok and covers_116,
                detail=", ".join(detail_parts),
            )
        )

    return DemoRegressionResult(
        sourceType="timeline",
        toleranceSec=tolerance_sec,
        passed=all(check.passed for check in checks),
        checks=checks,
        errors=errors,
    )


def _find_closest_event(
    events: list[ScoringEvent],
    code: str,
    expected_sec: float,
    *,
    excluded_indices: set[int] | None = None,
) -> tuple[int, ScoringEvent] | None:
    excluded = excluded_indices or set()
    matching = [
        (idx, ev)
        for idx, ev in enumerate(events)
        if idx not in excluded and ev.code == code and math.isfinite(ev.t)
    ]
    if not matching:
        return None
    return min(matching, key=lambda pair: abs(pair[1].t - expected_sec))


def evaluate_demo_events_v1(
    result: ScoringResultV1,
    *,
    tolerance_sec: float = DEFAULT_DEMO_TOLERANCE_SEC,
) -> DemoRegressionResult:
    """Validate canonical 116s demo event anchors on a `ScoringResultV1` payload."""
    tolerance_sec = _require_positive_finite_tolerance(tolerance_sec)
    checks: list[DemoAnchorCheck] = []
    errors: list[str] = []

    def record(check: DemoAnchorCheck) -> None:
        checks.append(check)
        if not check.passed:
            errors.append(f"{check.name}: {check.detail or check.description}")

    # Duration check (~116.0s)
    dur_ok, dur_err = _within_tolerance(
        result.durationSeconds,
        DEMO_DURATION_SEC,
        tolerance_sec,
    )
    record(
        DemoAnchorCheck(
            name="duration_seconds",
            description="Duration matches canonical 116.0s demo recording",
            expectedSec=DEMO_DURATION_SEC,
            actualSec=_finite_or_none(result.durationSeconds),
            absErrorSec=dur_err,
            toleranceSec=tolerance_sec,
            passed=dur_ok,
            detail=f"durationSeconds={result.durationSeconds:.2f}s",
        )
    )

    event_anchors: list[tuple[str, str, float, str]] = [
        ("round_1_task_start", "task_start", DEMO_ROUND1_START_SEC, "Round 1 task_start at ~2s"),
        ("round_1_wrong_tool", "wrong_tool", DEMO_ROUND1_WRONG_TOOL_SEC, "Round 1 wrong_tool at ~3s"),
        (
            "round_1_threading_attempt",
            "threading_attempt",
            DEMO_ROUND1_THREADING_START_SEC,
            "Round 1 threading_attempt at ~17s",
        ),
        (
            "round_1_threading_failed",
            "threading_failed",
            DEMO_ROUND1_THREADING_FAILED_SEC,
            "Round 1 threading_failed at ~26s",
        ),
        ("round_1_knot_start", "knot_start", DEMO_ROUND1_KNOT_START_SEC, "Round 1 knot_start at ~45s"),
        (
            "round_1_segment_complete",
            "segment_complete",
            DEMO_ROUND1_COMPLETE_SEC,
            "Round 1 segment_complete at ~73s",
        ),
        ("round_2_task_start", "task_start", DEMO_ROUND2_START_SEC, "Round 2 task_start at ~83s"),
        (
            "round_2_threading_attempt",
            "threading_attempt",
            DEMO_ROUND2_THREADING_START_SEC,
            "Round 2 threading_attempt at ~96s",
        ),
        (
            "round_2_recording_interrupted",
            "recording_interrupted",
            DEMO_ROUND2_INTERRUPTED_SEC,
            "Round 2 recording_interrupted at ~114s",
        ),
    ]

    used_event_indices: set[int] = set()
    for check_name, event_code, expected_sec, desc in event_anchors:
        match = _find_closest_event(
            result.events,
            event_code,
            expected_sec,
            excluded_indices=used_event_indices,
        )
        if match is None:
            record(
                DemoAnchorCheck(
                    name=check_name,
                    description=desc,
                    expectedSec=expected_sec,
                    toleranceSec=tolerance_sec,
                    passed=False,
                    detail=f"no available finite event with code={event_code!r} found",
                )
            )
            continue
        event_idx, closest = match
        ok, err = _within_tolerance(closest.t, expected_sec, tolerance_sec)
        if ok:
            used_event_indices.add(event_idx)
        record(
            DemoAnchorCheck(
                name=check_name,
                description=desc,
                expectedSec=expected_sec,
                actualSec=_finite_or_none(closest.t),
                absErrorSec=err,
                toleranceSec=tolerance_sec,
                passed=ok,
                detail=(
                    f"closest {event_code!r} event at t={closest.t:.2f}s (delta={err:.2f}s)"
                    if err is not None
                    else f"closest {event_code!r} event has non-finite timestamp t={closest.t}"
                ),
            )
        )

    # completed must be False
    record(
        DemoAnchorCheck(
            name="completed_is_false",
            description="Result marks completed=False because round 2 was interrupted",
            passed=result.completed is False,
            detail=f"completed={result.completed}",
        )
    )

    # Interruption note present
    has_interruption_note = any(
        any(keyword in note.lower() for keyword in _INTERRUPTION_NOTE_KEYWORDS)
        for note in result.notes
    )
    record(
        DemoAnchorCheck(
            name="interruption_note_present",
            description="Result notes disclose the round-2 recording interruption",
            passed=has_interruption_note,
            detail=(
                f"{len(result.notes)} note(s) checked; interruption disclosure "
                f"{'found' if has_interruption_note else 'missing'}"
            ),
        )
    )

    return DemoRegressionResult(
        sourceType="events_v1",
        toleranceSec=tolerance_sec,
        passed=all(check.passed for check in checks),
        checks=checks,
        errors=errors,
    )
