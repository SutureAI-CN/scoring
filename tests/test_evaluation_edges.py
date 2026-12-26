"""Edge-case unit tests for non-finite inputs and tolerance bounds in evaluation metrics."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import pytest

from suture_scoring.evaluation import (
    DemoAnchorCheck,
    DemoRegressionResult,
    RoundRecord,
    RunMetadata,
    TimelineInterval,
    VideoTimeline,
    evaluate_boundary_localization,
    evaluate_dataset,
    evaluate_demo_events_v1,
    evaluate_demo_timeline,
    evaluate_multi_round_and_interruptions,
    evaluate_per_second_content,
    evaluate_shift_invariance,
    evaluate_shift_invariance_dataset,
    format_acceptance_report_markdown,
    format_demo_regression_markdown,
    main,
    match_boundary_starts,
    validate_timeline_structure,
)
from suture_scoring.evaluation.metrics import extract_visible_starts
from suture_scoring.schemas import DimensionScore, ModelInfo, ScoringEvent, ScoringResultV1


def _make_timeline(video_id: str = "edge-v1") -> VideoTimeline:
    return VideoTimeline(
        videoId=video_id,
        durationSeconds=40.0,
        intervals=[
            TimelineInterval(phase="idle", startSec=0.0, endSec=2.0, roundIndex=None),
            TimelineInterval(phase="prep_instruments", startSec=2.0, endSec=10.0, roundIndex=1),
            TimelineInterval(phase="threading", startSec=10.0, endSec=18.0, roundIndex=1),
            TimelineInterval(phase="knot_tying", startSec=18.0, endSec=26.0, roundIndex=1),
            TimelineInterval(phase="prep_instruments", startSec=26.0, endSec=30.0, roundIndex=2),
            TimelineInterval(phase="threading", startSec=30.0, endSec=38.0, roundIndex=2),
            TimelineInterval(phase="uncertain", startSec=38.0, endSec=40.0, roundIndex=2),
        ],
        rounds=[
            RoundRecord(roundIndex=1, startSec=2.0, endSec=26.0, outcome="completed"),
            RoundRecord(
                roundIndex=2,
                startSec=26.0,
                endSec=40.0,
                outcome="interrupted",
                interruptedAtSec=38.0,
            ),
        ],
    )


@pytest.mark.parametrize("bad_tol", [-math.inf, -0.5, math.nan])
def test_match_boundary_starts_rejects_invalid_tolerance(bad_tol: float) -> None:
    with pytest.raises(ValueError, match="tolerance_sec"):
        match_boundary_starts([10.0], [10.0], tolerance_sec=bad_tol)


def test_match_boundary_starts_zero_tolerance_and_non_finite_timestamps() -> None:
    matched, u_gt, u_pred = match_boundary_starts([10.0], [10.0], tolerance_sec=0.0)
    assert matched == [(10.0, 10.0, 0.0)]
    assert u_gt == [] and u_pred == []

    matched2, u_gt2, u_pred2 = match_boundary_starts(
        [10.0, 20.0],
        [20.0, math.nan, 10.0],
        tolerance_sec=2.0,
    )
    assert [pair[:2] for pair in matched2] == [(10.0, 10.0), (20.0, 20.0)]
    assert u_gt2 == []
    assert len(u_pred2) == 1 and math.isnan(u_pred2[0])

    m_nan, g_nan, p_nan = match_boundary_starts([10.0], [math.nan], tolerance_sec=math.inf)
    assert m_nan == [] and g_nan == [10.0]
    assert len(p_nan) == 1 and math.isnan(p_nan[0])

    m_inf, g_inf, p_inf = match_boundary_starts([math.inf], [math.inf], tolerance_sec=math.inf)
    assert m_inf == [] and g_inf == [math.inf] and p_inf == [math.inf]


def test_shift_invariance_and_extract_starts_handle_non_finite_timestamps() -> None:
    baseline = _make_timeline()
    shifted_intervals = [
        iv.model_copy(update={"startSec": math.nan})
        if iv.phase == "threading" and iv.roundIndex == 1
        else iv
        for iv in baseline.intervals
    ]
    shifted = baseline.model_copy(update={"intervals": shifted_intervals})

    res = evaluate_shift_invariance(baseline, shifted, tolerance_sec=1.0)
    assert res.passed is False
    assert res.lostStarts == 1
    assert res.addedStarts == 1
    assert len(res.errors) >= 2

    mixed = VideoTimeline(
        videoId="mixed-nan",
        durationSeconds=40.0,
        intervals=[
            TimelineInterval(phase="threading", startSec=20.0, endSec=25.0, roundIndex=1),
            TimelineInterval(phase="threading", startSec=math.nan, endSec=30.0, roundIndex=1),
            TimelineInterval(phase="threading", startSec=10.0, endSec=15.0, roundIndex=1),
        ],
    )
    starts, _ = extract_visible_starts(mixed)
    r1_starts = starts[(1, "threading")]
    assert r1_starts[:2] == [10.0, 20.0]
    assert math.isnan(r1_starts[2])


def test_multi_round_and_dataset_reject_non_finite_round_fields() -> None:
    gt = _make_timeline()
    assert evaluate_dataset([gt], [gt]).overallPassed is True

    nan_round_pred = gt.model_copy(
        update={
            "rounds": [
                RoundRecord(roundIndex=1, startSec=math.nan, endSec=26.0, outcome="completed"),
                gt.rounds[1],
            ]
        }
    )
    mr = evaluate_multi_round_and_interruptions([(gt, nan_round_pred)])
    assert mr.passed is False
    assert mr.multiRoundPassedCount == 0
    assert any("non-finite timestamps" in err for err in mr.errors)

    report = evaluate_dataset([gt], [nan_round_pred])
    assert report.overallPassed is False
    assert report.videoDiagnostics[0].passed is False

    inf_interrupted_pred = gt.model_copy(
        update={
            "rounds": [
                gt.rounds[0],
                gt.rounds[1].model_copy(update={"interruptedAtSec": math.inf}),
            ]
        }
    )
    mr_inf = evaluate_multi_round_and_interruptions([(gt, inf_interrupted_pred)])
    assert mr_inf.passed is False
    assert any("interruptedAtSec" in err for err in mr_inf.errors)


def test_non_finite_duration_and_nan_interval_in_dataset() -> None:
    gt = _make_timeline()

    inf_pred = gt.model_copy(update={"durationSeconds": math.inf})
    struct_res = validate_timeline_structure(inf_pred)
    assert struct_res.passed is False
    assert any("durationSeconds" in err for err in struct_res.errors)
    assert evaluate_multi_round_and_interruptions([(gt, inf_pred)]).passed is False

    inf_gt = gt.model_copy(update={"durationSeconds": math.inf})
    with pytest.raises(ValueError, match="durationSeconds"):
        evaluate_per_second_content([(inf_gt, gt)])

    nan_iv_pred = gt.model_copy(
        update={
            "intervals": [
                iv.model_copy(update={"startSec": math.nan})
                if iv.phase == "threading" and iv.roundIndex == 1
                else iv
                for iv in gt.intervals
            ]
        }
    )
    report = evaluate_dataset([gt], [nan_iv_pred])
    assert report.overallPassed is False
    assert report.structurePassed is False
    assert report.boundary.passed is False
    assert report.videoDiagnostics[0].replayErrorTimestampsSec == [10.0]


def _make_demo_timeline() -> VideoTimeline:
    return VideoTimeline(
        videoId="demo-116s",
        durationSeconds=116.0,
        intervals=[
            TimelineInterval(phase="idle", startSec=0.0, endSec=2.0, roundIndex=None),
            TimelineInterval(phase="prep_instruments", startSec=2.0, endSec=17.0, roundIndex=1),
            TimelineInterval(phase="threading", startSec=17.0, endSec=35.0, roundIndex=1),
            TimelineInterval(phase="prep_instruments", startSec=35.0, endSec=45.0, roundIndex=1),
            TimelineInterval(phase="knot_tying", startSec=45.0, endSec=73.0, roundIndex=1),
            TimelineInterval(phase="idle", startSec=73.0, endSec=83.0, roundIndex=None),
            TimelineInterval(phase="prep_instruments", startSec=83.0, endSec=96.0, roundIndex=2),
            TimelineInterval(phase="threading", startSec=96.0, endSec=114.0, roundIndex=2),
            TimelineInterval(phase="uncertain", startSec=114.0, endSec=116.0, roundIndex=2),
        ],
        rounds=[
            RoundRecord(roundIndex=1, startSec=2.0, endSec=73.0, outcome="completed"),
            RoundRecord(
                roundIndex=2,
                startSec=83.0,
                endSec=116.0,
                outcome="interrupted",
                interruptedAtSec=114.0,
            ),
        ],
    )


def _make_demo_v1() -> ScoringResultV1:
    return ScoringResultV1(
        schemaVersion=1,
        overallScore=66,
        confidence=0.68,
        completed=False,
        durationSeconds=116.0,
        dimensions=[DimensionScore(key="efficiency", score=62)],
        events=[
            ScoringEvent(t=2.0, severity="normal", code="task_start", label="Round 1 start"),
            ScoringEvent(t=3.0, severity="error", code="wrong_tool", label="Wrong tool"),
            ScoringEvent(t=17.0, severity="normal", code="threading_attempt", label="R1 thread"),
            ScoringEvent(t=26.0, severity="warning", code="threading_failed", label="Thread fail"),
            ScoringEvent(t=45.0, severity="normal", code="knot_start", label="Knot start"),
            ScoringEvent(t=73.0, severity="normal", code="segment_complete", label="R1 done"),
            ScoringEvent(t=83.0, severity="normal", code="task_start", label="Round 2 start"),
            ScoringEvent(t=96.0, severity="normal", code="threading_attempt", label="R2 thread"),
            ScoringEvent(
                t=114.0,
                severity="error",
                code="recording_interrupted",
                label="Recording interrupted",
            ),
        ],
        notes=["Recording interrupted during round 2."],
        model=ModelInfo(name="vlm-phase-montage", version="0.1.0"),
    )


@pytest.mark.parametrize("bad_tol", [0.0, -1.0, math.nan, math.inf, -math.inf, True])
def test_evaluators_reject_non_positive_or_non_finite_tolerances(bad_tol: float) -> None:
    tl = _make_timeline()
    demo_tl = _make_demo_timeline()
    demo_v1 = _make_demo_v1()

    with pytest.raises(ValueError, match="tolerance_sec"):
        evaluate_boundary_localization([(tl, tl)], tolerance_sec=bad_tol)
    with pytest.raises(ValueError, match="tolerance_sec"):
        evaluate_shift_invariance_dataset([(tl, tl)], tolerance_sec=bad_tol)
    with pytest.raises(ValueError, match="boundary_tolerance_sec"):
        evaluate_dataset([tl], [tl], boundary_tolerance_sec=bad_tol)
    with pytest.raises(ValueError, match="shift_tolerance_sec"):
        evaluate_dataset([tl], [tl], shift_tolerance_sec=bad_tol)
    with pytest.raises(ValueError, match="tolerance_sec"):
        evaluate_demo_timeline(demo_tl, tolerance_sec=bad_tol)
    with pytest.raises(ValueError, match="tolerance_sec"):
        evaluate_demo_events_v1(demo_v1, tolerance_sec=bad_tol)


def test_demo_timeline_handles_non_finite_fields_without_crashing_or_false_pass() -> None:
    base = _make_demo_timeline()

    # Non-finite durationSeconds & threading/knot endSec = inf must NOT falsely pass continuity
    inf_tl = base.model_copy(
        update={
            "durationSeconds": math.inf,
            "intervals": [
                iv.model_copy(update={"endSec": math.inf})
                if iv.phase in {"threading", "knot_tying"} and iv.roundIndex == 1
                else iv
                for iv in base.intervals
            ],
            "rounds": [
                base.rounds[0].model_copy(update={"startSec": math.nan, "endSec": math.inf}),
                base.rounds[1].model_copy(update={"startSec": math.inf, "interruptedAtSec": math.inf}),
            ],
        }
    )
    res = evaluate_demo_timeline(inf_tl)
    assert res.passed is False
    by_name = {c.name: c for c in res.checks}
    assert by_name["timeline_structure"].passed is False
    assert by_name["round_1_start"].passed is False
    assert by_name["round_1_threading_continuity"].passed is False
    assert by_name["round_1_knot_continuity"].passed is False
    assert by_name["inter_round_gap"].passed is False
    assert by_name["round_2_interrupted"].passed is False

    # NaN threading endSec must NOT crash Pydantic ValidationError or report absErrorSec=0.0
    nan_th = base.model_copy(
        update={
            "intervals": [
                iv.model_copy(update={"startSec": math.nan, "endSec": math.nan})
                if iv.phase == "threading" and iv.roundIndex == 1
                else iv
                for iv in base.intervals
            ]
        }
    )
    res_nan = evaluate_demo_timeline(nan_th)
    assert res_nan.passed is False
    by_name_nan = {c.name: c for c in res_nan.checks}
    assert by_name_nan["round_1_threading_start"].passed is False
    assert by_name_nan["round_1_threading_start"].absErrorSec is None
    assert by_name_nan["round_1_threading_continuity"].passed is False
    assert by_name_nan["round_1_threading_continuity"].absErrorSec is None


def test_demo_events_v1_rejects_non_finite_and_single_event_double_match() -> None:
    golden = _make_demo_v1()

    # Non-finite durationSeconds and event timestamp must fail cleanly without crashing
    inf_v1 = golden.model_copy(
        update={
            "durationSeconds": math.inf,
            "events": [
                ev.model_copy(update={"t": math.inf}) if ev.code == "knot_start" else ev
                for ev in golden.events
            ],
        }
    )
    res_inf = evaluate_demo_events_v1(inf_v1)
    assert res_inf.passed is False
    by_name = {c.name: c for c in res_inf.checks}
    assert by_name["duration_seconds"].passed is False
    assert by_name["round_1_knot_start"].passed is False

    # Removing Round 2 task_start must NOT let Round 1 task_start satisfy both anchors even at wide tolerance
    one_start = golden.model_copy(
        update={"events": [ev for ev in golden.events if not (ev.code == "task_start" and ev.t == 83.0)]}
    )
    res_one = evaluate_demo_events_v1(one_start, tolerance_sec=100.0)
    assert res_one.passed is False
    by_name_one = {c.name: c for c in res_one.checks}
    assert by_name_one["round_1_task_start"].passed is True
    assert by_name_one["round_2_task_start"].passed is False


def test_evaluate_dataset_fails_when_shifted_predictions_omit_evaluated_video() -> None:
    v1 = _make_timeline("vid-1")
    v2 = _make_timeline("vid-2")

    # Both v1 and v2 are evaluated, but shifted_predictions omits v2 -> MUST fail shiftInvariance & overallPassed
    report = evaluate_dataset([v1, v2], [v1, v2], shifted_predictions=[v1])
    assert report.shiftInvariance is not None
    assert report.shiftInvariance.passed is False
    assert any("vid-2" in err for err in report.shiftInvariance.errors)
    assert report.overallPassed is False


@pytest.mark.parametrize(
    "flag",
    ["--boundary-tolerance", "--shift-tolerance", "--demo-tolerance"],
)
@pytest.mark.parametrize("raw_val", ["0", "-1.5", "nan", "inf", "-inf", "abc"])
def test_cli_rejects_invalid_tolerance_with_friendly_exit_code_2(
    flag: str,
    raw_val: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main([f"{flag}={raw_val}"])
    assert exc_info.value.code == 2
    stderr = capsys.readouterr().err
    assert flag in stderr
    assert "must be a finite number > 0" in stderr or "invalid float value" in stderr


def test_cli_subprocess_invalid_tolerance_exits_2_without_traceback() -> None:
    src_dir = Path(__file__).resolve().parents[1] / "src"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "suture_scoring.evaluation",
            "--demo-tolerance=-2",
        ],
        env={"PYTHONPATH": str(src_dir)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "Traceback" not in proc.stderr
    assert "--demo-tolerance" in proc.stderr


def test_markdown_reports_escape_pipes_newlines_and_backticks() -> None:
    special_id = "vid|A`1\nline2\r\nline3"
    missing_id = "miss|B\nnext"
    gt1 = _make_timeline(special_id)
    gt2 = _make_timeline(missing_id)
    meta = RunMetadata(modelVersion="gemini|2.5\npro-v1")

    report = evaluate_dataset([gt1, gt2], [gt1], metadata=meta)
    md = format_acceptance_report_markdown(report)

    # Missing predictions bullet remains single-line with escaped pipe
    assert r"- **Missing Predictions**: miss\|B next" in md

    # Per-video diagnostics table row remains single-line with escaped pipe and safe code fence
    diag_rows = [
        line
        for line in md.splitlines()
        if line.startswith("|") and "vid" in line and "line2" in line
    ]
    assert len(diag_rows) == 1
    assert r"``vid\|A`1 line2 line3``" in diag_rows[0]
    # Unescaped pipes must match the 10-column header (11 unescaped '|' chars)
    unescaped_pipes = diag_rows[0].replace(r"\|", "").count("|")
    assert unescaped_pipes == 11

    # Run metadata row remains single-line with escaped pipe
    assert r"| Model Version | gemini\|2.5 pro-v1 |" in md

    # Demo regression table escapes check name and detail safely
    demo_res = DemoRegressionResult(
        sourceType="timeline",
        toleranceSec=1.0,
        passed=False,
        checks=[
            DemoAnchorCheck(
                name="check|`1\nx",
                description="desc",
                passed=False,
                detail="err|pipe\nsecond\r\nthird",
            )
        ],
        errors=["failed"],
    )
    demo_md = format_demo_regression_markdown(demo_res)
    check_rows = [
        line for line in demo_md.splitlines() if line.startswith("|") and "err" in line
    ]
    assert len(check_rows) == 1
    assert r"``check\|`1 x``" in check_rows[0]
    assert r"err\|pipe second third" in check_rows[0]
    assert check_rows[0].replace(r"\|", "").count("|") == 7
