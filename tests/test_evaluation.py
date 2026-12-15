"""Unit tests for offline phase-segmentation evaluation & 116s demo regression."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from suture_scoring.engines.base import PhaseSegment
from suture_scoring.evaluation import (
    DatasetAcceptanceReport,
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
    from_phase_segments,
    main,
    match_boundary_starts,
    to_phase_segments,
    validate_timeline_structure,
)
from suture_scoring.schemas import DimensionScore, ModelInfo, ScoringEvent, ScoringResultV1


def _make_canonical_demo_timeline(video_id: str = "demo-116s") -> VideoTimeline:
    """Build a valid canonical 116.0s two-round demo timeline."""
    return VideoTimeline(
        videoId=video_id,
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


def _make_golden_demo_result_v1() -> ScoringResultV1:
    """Build a contract-compliant `ScoringResultV1` matching the 116s demo anchors."""
    return ScoringResultV1(
        schemaVersion=1,
        overallScore=66,
        confidence=0.68,
        completed=False,
        durationSeconds=116.0,
        dimensions=[
            DimensionScore(key="efficiency", score=62),
            DimensionScore(key="accuracy", score=64),
            DimensionScore(key="procedural_flow", score=68),
            DimensionScore(key="safety", score=72),
            DimensionScore(key="product_quality", score=64),
        ],
        events=[
            ScoringEvent(t=2.0, severity="normal", code="task_start", label="Round 1 start"),
            ScoringEvent(t=3.0, severity="error", code="wrong_tool", label="Wrong tool"),
            ScoringEvent(t=5.0, severity="normal", code="tool_corrected", label="Tool corrected"),
            ScoringEvent(t=17.0, severity="normal", code="threading_attempt", label="Threading 1"),
            ScoringEvent(t=26.0, severity="warning", code="threading_failed", label="Threading failed"),
            ScoringEvent(t=27.0, severity="normal", code="threading_attempt", label="Threading retry"),
            ScoringEvent(t=35.0, severity="normal", code="threading_success", label="Threading success"),
            ScoringEvent(t=45.0, severity="normal", code="knot_start", label="Knot start"),
            ScoringEvent(t=53.0, severity="normal", code="knot_throw_1", label="Throw 1"),
            ScoringEvent(t=58.0, severity="normal", code="knot_throw_2", label="Throw 2"),
            ScoringEvent(t=62.0, severity="normal", code="knot_throw_3", label="Throw 3"),
            ScoringEvent(t=73.0, severity="normal", code="segment_complete", label="Round 1 done"),
            ScoringEvent(t=83.0, severity="normal", code="task_start", label="Round 2 start"),
            ScoringEvent(t=96.0, severity="normal", code="threading_attempt", label="Round 2 thread"),
            ScoringEvent(
                t=114.0,
                severity="error",
                code="recording_interrupted",
                label="Recording interrupted",
            ),
        ],
        notes=[
            "After the segment-2 interruption there is no further footage; scoring relies mainly on segment 1."
        ],
        model=ModelInfo(name="vlm-phase-montage", version="0.1.0"),
        processingMs=1200,
    )


# ---------------------------------------------------------------------------
# 1. Domain Models & Structure Check Gate
# ---------------------------------------------------------------------------


def test_phase_segment_bridge_and_strict_models() -> None:
    segments = [
        PhaseSegment(phase="prep_instruments", start_sec=0.0, end_sec=10.0, round_index=1),
        PhaseSegment(
            phase="threading",
            start_sec=10.0,
            end_sec=25.0,
            round_index=1,
            outcome="completed",
        ),
    ]
    intervals = from_phase_segments(segments, true_start_unknown_first=True)
    assert len(intervals) == 2
    assert intervals[0].trueStartUnknown is True
    assert intervals[1].trueStartUnknown is False

    rounds = [RoundRecord(roundIndex=1, startSec=0.0, endSec=25.0, outcome="completed")]
    roundtrip = to_phase_segments(intervals, rounds=rounds)
    assert roundtrip == [
        PhaseSegment(
            phase="prep_instruments",
            start_sec=0.0,
            end_sec=10.0,
            round_index=1,
            outcome="completed",
        ),
        PhaseSegment(
            phase="threading",
            start_sec=10.0,
            end_sec=25.0,
            round_index=1,
            outcome="completed",
        ),
    ]

    with pytest.raises(ValidationError):
        TimelineInterval.model_validate(
            {
                "phase": "threading",
                "startSec": 0.0,
                "endSec": 5.0,
                "unexpectedField": 123,
            }
        )


def test_structure_check_contiguous_pass() -> None:
    tl = _make_canonical_demo_timeline()
    result = validate_timeline_structure(tl)
    assert result.passed is True
    assert result.errors == []
    assert result.hasAdjacentDuplicatePhases is False


def test_structure_check_gap_overlap_oob_and_duplicate_failures() -> None:
    # Gap
    gap_tl = VideoTimeline(
        videoId="gap",
        durationSeconds=20.0,
        intervals=[
            TimelineInterval(phase="prep_instruments", startSec=0.0, endSec=8.0, roundIndex=1),
            TimelineInterval(phase="threading", startSec=10.0, endSec=20.0, roundIndex=1),
        ],
    )
    res_gap = validate_timeline_structure(gap_tl)
    assert res_gap.passed is False
    assert any("gap" in err for err in res_gap.errors)

    # Overlap
    overlap_tl = VideoTimeline(
        videoId="overlap",
        durationSeconds=20.0,
        intervals=[
            TimelineInterval(phase="prep_instruments", startSec=0.0, endSec=12.0, roundIndex=1),
            TimelineInterval(phase="threading", startSec=10.0, endSec=20.0, roundIndex=1),
        ],
    )
    res_overlap = validate_timeline_structure(overlap_tl)
    assert res_overlap.passed is False
    assert any("overlaps" in err for err in res_overlap.errors)

    # Out-of-bounds (negative start, end > duration, does not start at 0)
    oob_tl = VideoTimeline(
        videoId="oob",
        durationSeconds=20.0,
        intervals=[
            TimelineInterval(phase="prep_instruments", startSec=-1.0, endSec=10.0, roundIndex=1),
            TimelineInterval(phase="threading", startSec=10.0, endSec=22.0, roundIndex=1),
        ],
    )
    res_oob = validate_timeline_structure(oob_tl)
    assert res_oob.passed is False
    assert any("startSec" in err for err in res_oob.errors)
    assert any("durationSeconds" in err for err in res_oob.errors)

    # Unmerged adjacent duplicate phase (violates cross-montage single-phase stitching rule)
    dup_tl = VideoTimeline(
        videoId="dup",
        durationSeconds=20.0,
        intervals=[
            TimelineInterval(phase="threading", startSec=0.0, endSec=10.0, roundIndex=1),
            TimelineInterval(phase="threading", startSec=10.0, endSec=20.0, roundIndex=1),
        ],
    )
    res_dup = validate_timeline_structure(dup_tl)
    assert res_dup.passed is False
    assert res_dup.hasAdjacentDuplicatePhases is True
    assert any("duplicate" in err for err in res_dup.errors)


# ---------------------------------------------------------------------------
# 2. Per-Second Phase Content Gate
# ---------------------------------------------------------------------------


def test_per_second_content_pass_and_seam_determinism() -> None:
    gt = _make_canonical_demo_timeline()
    # Slight float seam perturbation within 1e-9 should still match deterministically
    pred = gt.model_copy(
        update={
            "intervals": [
                iv.model_copy(
                    update={
                        "startSec": iv.startSec + (5e-10 if idx > 0 else 0.0),
                        "endSec": iv.endSec + (5e-10 if idx < len(gt.intervals) - 1 else 0.0),
                    }
                )
                for idx, iv in enumerate(gt.intervals)
            ]
        }
    )
    res = evaluate_per_second_content([(gt, pred)])
    assert res.passed is True
    assert res.coreMacroF1 == pytest.approx(1.0)
    assert res.uncertainSupportSeconds == 2
    assert res.uncertainRecall == pytest.approx(1.0)
    assert res.idleSupportSeconds == 12
    assert res.idleRecall == pytest.approx(1.0)
    assert res.missingClasses == []
    assert res.auxiliaryPassed is True


def test_per_second_uncertain_on_core_class_counts_as_fn() -> None:
    gt = VideoTimeline(
        videoId="v1",
        durationSeconds=30.0,
        intervals=[
            TimelineInterval(phase="prep_instruments", startSec=0.0, endSec=10.0, roundIndex=1),
            TimelineInterval(phase="threading", startSec=10.0, endSec=20.0, roundIndex=1),
            TimelineInterval(phase="knot_tying", startSec=20.0, endSec=30.0, roundIndex=1),
        ],
    )
    # Predict "uncertain" for half of the human-labeled threading interval (15..20)
    pred = VideoTimeline(
        videoId="v1",
        durationSeconds=30.0,
        intervals=[
            TimelineInterval(phase="prep_instruments", startSec=0.0, endSec=10.0, roundIndex=1),
            TimelineInterval(phase="threading", startSec=10.0, endSec=15.0, roundIndex=1),
            TimelineInterval(phase="uncertain", startSec=15.0, endSec=20.0, roundIndex=1),
            TimelineInterval(phase="knot_tying", startSec=20.0, endSec=30.0, roundIndex=1),
        ],
    )
    res = evaluate_per_second_content([(gt, pred)])
    th = res.perClass["threading"]
    assert th.tp == 5
    assert th.fn == 5
    assert th.fp == 0
    assert th.recall == pytest.approx(0.5)
    assert th.f1 == pytest.approx(2.0 / 3.0)
    assert res.perClass["uncertain"].fp == 5
    # Core macro F1 is (1 + 1 + 0.6667)/3 = 0.8889 >= 0.85, BUT threading F1 < 0.75 -> FAIL
    assert res.coreMacroF1 >= 0.85
    assert res.passed is False
    # Also surfaces missing auxiliary samples explicitly
    assert res.missingClasses == ["uncertain", "idle"]
    assert res.uncertainRecall is None
    assert res.idleRecall is None
    assert res.auxiliaryPassed is False


# ---------------------------------------------------------------------------
# 3. Boundary Localization Exact DP Gate
# ---------------------------------------------------------------------------


def test_boundary_dp_beats_greedy_and_minimizes_total_error() -> None:
    # Greedy closest-first pairs (11.8, 11.5) err=0.3 and strands 10.0 & 13.5 (only 1 match).
    # Optimal DP pairs (10.0, 11.5) err=1.5 + (11.8, 13.5) err=1.7 -> 2 matches!
    matched, u_gt, u_pred = match_boundary_starts([10.0, 11.8], [11.5, 13.5], tolerance_sec=2.0)
    assert len(matched) == 2
    assert matched[0][0] == 10.0 and matched[0][1] == 11.5
    assert matched[1][0] == 11.8 and matched[1][1] == 13.5
    assert u_gt == []
    assert u_pred == []

    # Second scenario from brief: GT [10.0, 11.8], Pred [10.2, 13.5] -> 2 matches
    matched2, u_gt2, u_pred2 = match_boundary_starts([10.0, 11.8], [10.2, 13.5], tolerance_sec=2.0)
    assert len(matched2) == 2
    assert matched2[0][:2] == (10.0, 10.2)
    assert matched2[1][:2] == (11.8, 13.5)
    assert u_gt2 == [] and u_pred2 == []

    # Minimum total error tie-breaking when count is equal:
    # GT [10.0, 12.0], Pred [10.1, 10.2] -> (10.0, 10.1) + (12.0, 10.2) = 1.9
    matched3, u_gt3, u_pred3 = match_boundary_starts([10.0, 12.0], [10.1, 10.2], tolerance_sec=2.0)
    assert len(matched3) == 2
    assert matched3[0][:2] == (10.0, 10.1)
    assert matched3[1][:2] == (12.0, 10.2)
    assert sum(err for _, _, err in matched3) == pytest.approx(1.9)
    assert u_gt3 == [] and u_pred3 == []


def test_boundary_true_start_unknown_and_cross_round_isolation() -> None:
    # Action already underway at t=0.0 (trueStartUnknown=True) excluded from boundary onset matching,
    # while visible threading at t=40.0 and knot_tying at t=20.0 & t=55.0 are evaluated.
    gt = VideoTimeline(
        videoId="midstart",
        durationSeconds=70.0,
        intervals=[
            TimelineInterval(
                phase="threading",
                startSec=0.0,
                endSec=20.0,
                roundIndex=1,
                trueStartUnknown=True,
            ),
            TimelineInterval(phase="knot_tying", startSec=20.0, endSec=35.0, roundIndex=1),
            TimelineInterval(phase="idle", startSec=35.0, endSec=40.0, roundIndex=None),
            TimelineInterval(phase="threading", startSec=40.0, endSec=55.0, roundIndex=2),
            TimelineInterval(phase="knot_tying", startSec=55.0, endSec=70.0, roundIndex=2),
        ],
    )
    pred = VideoTimeline(
        videoId="midstart",
        durationSeconds=70.0,
        intervals=[
            TimelineInterval(phase="threading", startSec=0.0, endSec=20.5, roundIndex=1),
            TimelineInterval(phase="knot_tying", startSec=20.5, endSec=35.0, roundIndex=1),
            TimelineInterval(phase="idle", startSec=35.0, endSec=40.5, roundIndex=None),
            TimelineInterval(phase="threading", startSec=40.5, endSec=55.5, roundIndex=2),
            TimelineInterval(phase="knot_tying", startSec=55.5, endSec=70.0, roundIndex=2),
        ],
    )
    res = evaluate_boundary_localization([(gt, pred)], tolerance_sec=2.0)
    # Round 1 t=0.0 threading excluded; only Round 2 threading (40.0) counted!
    assert res.perClass["threading"].gtCount == 1
    assert res.perClass["threading"].predCount == 1
    assert res.perClass["threading"].matchedCount == 1
    assert res.perClass["knot_tying"].gtCount == 2
    assert res.perClass["knot_tying"].matchedCount == 2
    assert res.p90AbsErrorSec == pytest.approx(0.5)
    assert res.passed is True

    # Cross-round non-matching: if Pred puts threading under roundIndex=1 instead of roundIndex=2
    wrong_round_pred = VideoTimeline(
        videoId="midstart",
        durationSeconds=70.0,
        intervals=[
            TimelineInterval(phase="threading", startSec=0.0, endSec=20.0, roundIndex=1),
            TimelineInterval(phase="knot_tying", startSec=20.0, endSec=35.0, roundIndex=1),
            TimelineInterval(phase="idle", startSec=35.0, endSec=40.0, roundIndex=None),
            TimelineInterval(phase="threading", startSec=40.0, endSec=55.0, roundIndex=1),
            TimelineInterval(phase="knot_tying", startSec=55.0, endSec=70.0, roundIndex=2),
        ],
    )
    res_cross = evaluate_boundary_localization([(gt, wrong_round_pred)], tolerance_sec=2.0)
    assert res_cross.perClass["threading"].matchedCount == 0
    assert res_cross.perClass["threading"].falseNegativeCount == 1
    assert res_cross.perClass["threading"].falsePositiveCount == 1
    assert res_cross.passed is False


def test_boundary_p90_threshold_pass_and_fail() -> None:
    gt = _make_canonical_demo_timeline()
    # Shift all 3 visible starts (17, 45, 96) by 0.8s -> P90 = 0.8s <= 1.0s -> PASS
    pred_ok = VideoTimeline(
        videoId=gt.videoId,
        durationSeconds=116.0,
        intervals=[
            TimelineInterval(phase="idle", startSec=0.0, endSec=2.0, roundIndex=None),
            TimelineInterval(phase="prep_instruments", startSec=2.0, endSec=17.8, roundIndex=1),
            TimelineInterval(phase="threading", startSec=17.8, endSec=35.0, roundIndex=1),
            TimelineInterval(phase="prep_instruments", startSec=35.0, endSec=45.8, roundIndex=1),
            TimelineInterval(phase="knot_tying", startSec=45.8, endSec=73.0, roundIndex=1),
            TimelineInterval(phase="idle", startSec=73.0, endSec=83.0, roundIndex=None),
            TimelineInterval(phase="prep_instruments", startSec=83.0, endSec=96.8, roundIndex=2),
            TimelineInterval(phase="threading", startSec=96.8, endSec=116.0, roundIndex=2),
        ],
    )
    ok_res = evaluate_boundary_localization([(gt, pred_ok)], tolerance_sec=2.0)
    assert ok_res.p90AbsErrorSec == pytest.approx(0.8)
    assert ok_res.passed is True

    # Shift all 3 visible starts by 1.4s -> within 2.0s matching tolerance (100% P/R),
    # BUT P90 = 1.4s > 1.0s -> FAIL!
    pred_drift = VideoTimeline(
        videoId=gt.videoId,
        durationSeconds=116.0,
        intervals=[
            TimelineInterval(phase="idle", startSec=0.0, endSec=2.0, roundIndex=None),
            TimelineInterval(phase="prep_instruments", startSec=2.0, endSec=18.4, roundIndex=1),
            TimelineInterval(phase="threading", startSec=18.4, endSec=35.0, roundIndex=1),
            TimelineInterval(phase="prep_instruments", startSec=35.0, endSec=46.4, roundIndex=1),
            TimelineInterval(phase="knot_tying", startSec=46.4, endSec=73.0, roundIndex=1),
            TimelineInterval(phase="idle", startSec=73.0, endSec=83.0, roundIndex=None),
            TimelineInterval(phase="prep_instruments", startSec=83.0, endSec=97.4, roundIndex=2),
            TimelineInterval(phase="threading", startSec=97.4, endSec=116.0, roundIndex=2),
        ],
    )
    drift_res = evaluate_boundary_localization([(gt, pred_drift)], tolerance_sec=2.0)
    assert drift_res.perClass["threading"].precision == pytest.approx(1.0)
    assert drift_res.perClass["knot_tying"].recall == pytest.approx(1.0)
    assert drift_res.p90AbsErrorSec == pytest.approx(1.4)
    assert drift_res.passed is False


# ---------------------------------------------------------------------------
# 4. Multi-Round & Interruption Gate
# ---------------------------------------------------------------------------


def test_multi_round_order_mismatch_and_false_completed_fail() -> None:
    gt = _make_canonical_demo_timeline()
    assert evaluate_multi_round_and_interruptions([(gt, gt)]).passed is True

    # Round order mismatch (missing round 2)
    missing_round_pred = gt.model_copy(update={"rounds": [gt.rounds[0]]})
    res_order = evaluate_multi_round_and_interruptions([(gt, missing_round_pred)])
    assert res_order.passed is False
    assert res_order.multiRoundPassedCount == 0
    assert res_order.interruptedRoundMatchedCount == 0

    # Interrupted round falsely marked completed -> falseCompletedCount == 1 -> FAIL
    false_completed_pred = gt.model_copy(
        update={
            "rounds": [
                gt.rounds[0],
                RoundRecord(roundIndex=2, startSec=83.0, endSec=116.0, outcome="completed"),
            ]
        }
    )
    res_fc = evaluate_multi_round_and_interruptions([(gt, false_completed_pred)])
    assert res_fc.passed is False
    assert res_fc.falseCompletedCount == 1
    assert res_fc.interruptedRoundMatchedCount == 0


# ---------------------------------------------------------------------------
# 5. Shift-Invariance Gate
# ---------------------------------------------------------------------------


def test_shift_invariance_pass_and_failures() -> None:
    baseline = _make_canonical_demo_timeline()

    # Drift within <= 1.0s -> PASS
    shifted_ok = VideoTimeline(
        videoId=baseline.videoId,
        durationSeconds=116.0,
        intervals=[
            TimelineInterval(phase="idle", startSec=0.0, endSec=2.0, roundIndex=None),
            TimelineInterval(phase="prep_instruments", startSec=2.0, endSec=17.7, roundIndex=1),
            TimelineInterval(phase="threading", startSec=17.7, endSec=35.0, roundIndex=1),
            TimelineInterval(phase="prep_instruments", startSec=35.0, endSec=44.3, roundIndex=1),
            TimelineInterval(phase="knot_tying", startSec=44.3, endSec=73.0, roundIndex=1),
            TimelineInterval(phase="idle", startSec=73.0, endSec=83.0, roundIndex=None),
            TimelineInterval(phase="prep_instruments", startSec=83.0, endSec=96.5, roundIndex=2),
            TimelineInterval(phase="threading", startSec=96.5, endSec=116.0, roundIndex=2),
        ],
    )
    ok = evaluate_shift_invariance(baseline, shifted_ok, tolerance_sec=1.0)
    assert ok.passed is True
    assert ok.addedStarts == 0
    assert ok.lostStarts == 0
    assert ok.maxOffsetSec == pytest.approx(0.7)

    # Drift > 1.0s -> FAIL
    shifted_drift = VideoTimeline(
        videoId=baseline.videoId,
        durationSeconds=116.0,
        intervals=[
            TimelineInterval(phase="idle", startSec=0.0, endSec=2.0, roundIndex=None),
            TimelineInterval(phase="prep_instruments", startSec=2.0, endSec=18.5, roundIndex=1),
            TimelineInterval(phase="threading", startSec=18.5, endSec=35.0, roundIndex=1),
            TimelineInterval(phase="prep_instruments", startSec=35.0, endSec=45.0, roundIndex=1),
            TimelineInterval(phase="knot_tying", startSec=45.0, endSec=73.0, roundIndex=1),
            TimelineInterval(phase="idle", startSec=73.0, endSec=83.0, roundIndex=None),
            TimelineInterval(phase="prep_instruments", startSec=83.0, endSec=96.0, roundIndex=2),
            TimelineInterval(phase="threading", startSec=96.0, endSec=116.0, roundIndex=2),
        ],
    )
    drift = evaluate_shift_invariance(baseline, shifted_drift, tolerance_sec=1.0)
    assert drift.passed is False
    assert drift.addedStarts == 0
    assert drift.lostStarts == 0
    assert drift.maxOffsetSec == pytest.approx(1.5)

    # Added start (split threading via brief idle) -> addedStarts == 1 -> FAIL
    shifted_added = VideoTimeline(
        videoId=baseline.videoId,
        durationSeconds=116.0,
        intervals=[
            TimelineInterval(phase="idle", startSec=0.0, endSec=2.0, roundIndex=None),
            TimelineInterval(phase="prep_instruments", startSec=2.0, endSec=17.0, roundIndex=1),
            TimelineInterval(phase="threading", startSec=17.0, endSec=26.0, roundIndex=1),
            TimelineInterval(phase="idle", startSec=26.0, endSec=27.0, roundIndex=1),
            TimelineInterval(phase="threading", startSec=27.0, endSec=35.0, roundIndex=1),
            TimelineInterval(phase="prep_instruments", startSec=35.0, endSec=45.0, roundIndex=1),
            TimelineInterval(phase="knot_tying", startSec=45.0, endSec=73.0, roundIndex=1),
            TimelineInterval(phase="idle", startSec=73.0, endSec=83.0, roundIndex=None),
            TimelineInterval(phase="prep_instruments", startSec=83.0, endSec=96.0, roundIndex=2),
            TimelineInterval(phase="threading", startSec=96.0, endSec=116.0, roundIndex=2),
        ],
    )
    added = evaluate_shift_invariance(baseline, shifted_added, tolerance_sec=1.0)
    assert added.passed is False
    assert added.addedStarts == 1
    assert added.lostStarts == 0

    # Lost start (round 2 threading disappears) -> lostStarts == 1 -> FAIL
    shifted_lost = VideoTimeline(
        videoId=baseline.videoId,
        durationSeconds=116.0,
        intervals=[
            TimelineInterval(phase="idle", startSec=0.0, endSec=2.0, roundIndex=None),
            TimelineInterval(phase="prep_instruments", startSec=2.0, endSec=17.0, roundIndex=1),
            TimelineInterval(phase="threading", startSec=17.0, endSec=35.0, roundIndex=1),
            TimelineInterval(phase="prep_instruments", startSec=35.0, endSec=45.0, roundIndex=1),
            TimelineInterval(phase="knot_tying", startSec=45.0, endSec=73.0, roundIndex=1),
            TimelineInterval(phase="idle", startSec=73.0, endSec=83.0, roundIndex=None),
            TimelineInterval(phase="prep_instruments", startSec=83.0, endSec=116.0, roundIndex=2),
        ],
    )
    lost = evaluate_shift_invariance(baseline, shifted_lost, tolerance_sec=1.0)
    assert lost.passed is False
    assert lost.lostStarts == 1


# ---------------------------------------------------------------------------
# 6. Demo Regression Checks (§4)
# ---------------------------------------------------------------------------


def test_demo_timeline_regression_pass_and_failure_modes() -> None:
    canonical = _make_canonical_demo_timeline()
    res = evaluate_demo_timeline(canonical)
    assert res.passed is True
    assert res.errors == []

    # Splitting Round 1 threading on the 26s->27s retry MUST fail
    split_retry = canonical.model_copy(
        update={
            "intervals": [
                TimelineInterval(phase="idle", startSec=0.0, endSec=2.0, roundIndex=None),
                TimelineInterval(phase="prep_instruments", startSec=2.0, endSec=17.0, roundIndex=1),
                TimelineInterval(phase="threading", startSec=17.0, endSec=26.0, roundIndex=1),
                TimelineInterval(phase="idle", startSec=26.0, endSec=27.0, roundIndex=1),
                TimelineInterval(phase="threading", startSec=27.0, endSec=35.0, roundIndex=1),
                TimelineInterval(phase="prep_instruments", startSec=35.0, endSec=45.0, roundIndex=1),
                TimelineInterval(phase="knot_tying", startSec=45.0, endSec=73.0, roundIndex=1),
                TimelineInterval(phase="idle", startSec=73.0, endSec=83.0, roundIndex=None),
                TimelineInterval(phase="prep_instruments", startSec=83.0, endSec=96.0, roundIndex=2),
                TimelineInterval(phase="threading", startSec=96.0, endSec=114.0, roundIndex=2),
                TimelineInterval(phase="uncertain", startSec=114.0, endSec=116.0, roundIndex=2),
            ]
        }
    )
    res_split = evaluate_demo_timeline(split_retry)
    assert res_split.passed is False
    assert any("round_1_threading_continuity" in err for err in res_split.errors)

    # Marking Round 2 as "completed" MUST fail
    bad_round2 = canonical.model_copy(
        update={
            "rounds": [
                canonical.rounds[0],
                RoundRecord(roundIndex=2, startSec=83.0, endSec=116.0, outcome="completed"),
            ]
        }
    )
    res_r2 = evaluate_demo_timeline(bad_round2)
    assert res_r2.passed is False
    assert any("round_2_interrupted" in err for err in res_r2.errors)


def test_demo_events_v1_regression_pass_and_failure_modes() -> None:
    golden = _make_golden_demo_result_v1()
    res = evaluate_demo_events_v1(golden)
    assert res.passed is True
    assert res.errors == []

    bad_completed = golden.model_copy(update={"completed": True, "notes": []})
    res_bad = evaluate_demo_events_v1(bad_completed)
    assert res_bad.passed is False
    assert any("completed_is_false" in err for err in res_bad.errors)
    assert any("interruption_note_present" in err for err in res_bad.errors)


# ---------------------------------------------------------------------------
# 7. Dataset Aggregator & Offline CLI Smoke Tests
# ---------------------------------------------------------------------------


def test_evaluate_dataset_with_missing_prediction_and_metadata() -> None:
    gt1 = _make_canonical_demo_timeline("vid-1")
    gt2 = _make_canonical_demo_timeline("vid-2")
    meta = RunMetadata(
        modelVersion="gemini-2.5-pro",
        montageCount=10,
        apiCallCount=12,
        totalElapsedSeconds=34.5,
        estimatedCostUsd=0.042,
    )
    report = evaluate_dataset([gt1, gt2], [gt1], metadata=meta)
    assert report.overallPassed is False
    assert report.missingPredictionVideoIds == ["vid-2"]
    assert report.structurePassed is False
    assert report.metadata == meta


def test_cli_markdown_and_json_outputs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gt = _make_canonical_demo_timeline("demo-116s")
    pred = _make_canonical_demo_timeline("demo-116s")
    shifted = _make_canonical_demo_timeline("demo-116s")
    golden_v1 = _make_golden_demo_result_v1()

    gt_path = tmp_path / "gt.json"
    pred_path = tmp_path / "pred.json"
    shifted_path = tmp_path / "shifted.json"
    demo_tl_path = tmp_path / "demo_tl.json"
    demo_v1_path = tmp_path / "demo_v1.json"
    md_out = tmp_path / "report.md"

    gt_path.write_text(json.dumps([gt.model_dump(mode="json")]), encoding="utf-8")
    pred_path.write_text(
        json.dumps(
            {
                "videos": [pred.model_dump(mode="json")],
                "metadata": {"modelVersion": "test-v1", "montageCount": 8, "apiCallCount": 9},
            }
        ),
        encoding="utf-8",
    )
    shifted_path.write_text(json.dumps([shifted.model_dump(mode="json")]), encoding="utf-8")
    demo_tl_path.write_text(json.dumps(pred.model_dump(mode="json")), encoding="utf-8")
    demo_v1_path.write_text(json.dumps(golden_v1.model_dump(mode="json")), encoding="utf-8")

    # 1. Markdown report written to file
    rc_md = main(
        [
            "--gt",
            str(gt_path),
            "--pred",
            str(pred_path),
            "--shifted-pred",
            str(shifted_path),
            "--demo-timeline",
            str(demo_tl_path),
            "--demo-result-v1",
            str(demo_v1_path),
            "--format",
            "markdown",
            "--output",
            str(md_out),
        ]
    )
    assert rc_md == 0
    md_text = md_out.read_text(encoding="utf-8")
    assert "# Phase-Segmentation Acceptance Report" in md_text
    assert "## Per-Video Diagnostics" in md_text
    assert "Montage Shift-Invariance" in md_text
    assert "# Demo Anchor Regression (timeline)" in md_text
    assert "# Demo Anchor Regression (events_v1)" in md_text
    assert "test-v1" in md_text

    # 2. JSON dataset report printed to stdout
    rc_json = main(["--gt", str(gt_path), "--pred", str(pred_path), "--format", "json"])
    assert rc_json == 0
    captured = capsys.readouterr()
    parsed = DatasetAcceptanceReport.model_validate_json(captured.out)
    assert parsed.overallPassed is True

    # 3. Single demo regression via JSON stdout
    rc_demo = main(["--demo-result-v1", str(demo_v1_path), "--format", "json"])
    assert rc_demo == 0
    captured_demo = capsys.readouterr()
    parsed_demo = DemoRegressionResult.model_validate_json(captured_demo.out)
    assert parsed_demo.passed is True

    # 4. Failing run returns exit code 1
    bad_v1 = golden_v1.model_copy(update={"completed": True})
    bad_v1_path = tmp_path / "bad_v1.json"
    bad_v1_path.write_text(json.dumps(bad_v1.model_dump(mode="json")), encoding="utf-8")
    rc_fail = main(["--demo-result-v1", str(bad_v1_path), "--format", "json"])
    assert rc_fail == 1
    capsys.readouterr()

    # 5. Subprocess smoke check for `python -m suture_scoring.evaluation`
    src_dir = Path(__file__).resolve().parents[1] / "src"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "suture_scoring.evaluation",
            "--demo-timeline",
            str(demo_tl_path),
            "--format",
            "json",
        ],
        env={"PYTHONPATH": str(src_dir)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert DemoRegressionResult.model_validate_json(proc.stdout).passed is True


# ---------------------------------------------------------------------------
# 8. Package Decoupling Verification
# ---------------------------------------------------------------------------


def test_evaluation_package_is_decoupled_from_runtime_io() -> None:
    eval_dir = Path(__file__).resolve().parents[1] / "src" / "suture_scoring" / "evaluation"
    forbidden_roots = {
        "fastapi",
        "starlette",
        "uvicorn",
        "httpx",
        "sqlite3",
        "suture_scoring.store",
        "suture_scoring.media",
        "suture_scoring.main",
        "suture_scoring.worker",
    }
    for py_file in eval_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_roots
                    assert alias.name not in forbidden_roots
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_roots
                assert node.module not in forbidden_roots
