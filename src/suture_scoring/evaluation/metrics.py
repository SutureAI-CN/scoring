"""Pure mathematical acceptance-gate evaluators for surgical phase segmentation."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

from suture_scoring.engines.base import PhaseLabel
from suture_scoring.evaluation.models import (
    ALL_PHASES,
    AUXILIARY_PHASES,
    BOUNDARY_PHASES,
    CORE_PHASES,
    BoundaryEvaluation,
    BoundaryPair,
    BoundaryPoint,
    ClassBoundaryMetric,
    ClassPerSecondMetric,
    DatasetAcceptanceReport,
    MultiRoundEvaluation,
    PerSecondEvaluation,
    RunMetadata,
    ShiftInvarianceEvaluation,
    StructureCheckResult,
    TimelineInterval,
    VideoDiagnostic,
    VideoTimeline,
)

DEFAULT_EPSILON = 1e-6
SEAM_EPSILON = 1e-9

CORE_MACRO_F1_THRESHOLD = 0.85
CORE_CLASS_F1_THRESHOLD = 0.75
AUXILIARY_RECALL_THRESHOLD = 0.80
BOUNDARY_PRECISION_THRESHOLD = 0.90
BOUNDARY_RECALL_THRESHOLD = 0.90
BOUNDARY_P90_THRESHOLD_SEC = 1.0
DEFAULT_BOUNDARY_TOLERANCE_SEC = 2.0
DEFAULT_SHIFT_TOLERANCE_SEC = 1.0


def validate_timeline_structure(
    timeline: VideoTimeline,
    *,
    epsilon: float = DEFAULT_EPSILON,
) -> StructureCheckResult:
    """Validate contiguous `[0, durationSeconds]` coverage and cross-montage merging."""
    errors: list[str] = []
    has_adjacent_duplicates = False
    intervals = timeline.intervals

    if not intervals:
        errors.append("intervals must be non-empty")
        return StructureCheckResult(
            passed=False,
            errors=errors,
            hasAdjacentDuplicatePhases=False,
        )

    duration = timeline.durationSeconds
    duration_finite = math.isfinite(duration)
    if not duration_finite:
        errors.append(f"durationSeconds must be finite, got {duration}")

    for idx, interval in enumerate(intervals):
        if not (math.isfinite(interval.startSec) and math.isfinite(interval.endSec)):
            errors.append(f"interval[{idx}] has non-finite timestamps")
            continue
        if interval.startSec < -epsilon:
            errors.append(f"interval[{idx}] startSec ({interval.startSec}) < 0")
        if interval.endSec <= interval.startSec + epsilon:
            errors.append(
                f"interval[{idx}] endSec ({interval.endSec}) <= startSec ({interval.startSec})"
            )
        if duration_finite and interval.endSec > duration + epsilon:
            errors.append(
                f"interval[{idx}] endSec ({interval.endSec}) > durationSeconds ({duration})"
            )

    if math.isfinite(intervals[0].startSec) and abs(intervals[0].startSec) > epsilon:
        errors.append(f"first interval must start at 0.0, got {intervals[0].startSec}")

    for idx in range(1, len(intervals)):
        prev = intervals[idx - 1]
        curr = intervals[idx]
        if math.isfinite(prev.endSec) and math.isfinite(curr.startSec):
            if curr.startSec < prev.endSec - epsilon:
                errors.append(
                    f"interval[{idx}] overlaps interval[{idx - 1}] "
                    f"({curr.startSec} < {prev.endSec})"
                )
            elif curr.startSec > prev.endSec + epsilon:
                errors.append(
                    f"gap between interval[{idx - 1}] endSec ({prev.endSec}) "
                    f"and interval[{idx}] startSec ({curr.startSec})"
                )

        if curr.phase == prev.phase and curr.roundIndex == prev.roundIndex:
            has_adjacent_duplicates = True
            errors.append(
                f"adjacent intervals [{idx - 1}] and [{idx}] duplicate "
                f"(phase={curr.phase!r}, roundIndex={curr.roundIndex!r}); "
                "cross-montage segments must be merged into one interval"
            )

    last_end = intervals[-1].endSec
    if duration_finite and math.isfinite(last_end) and abs(last_end - duration) > epsilon:
        errors.append(
            f"last interval must end at durationSeconds ({duration}), got {last_end}"
        )

    return StructureCheckResult(
        passed=len(errors) == 0,
        errors=errors,
        hasAdjacentDuplicatePhases=has_adjacent_duplicates,
    )


def _label_at_second(
    timeline: VideoTimeline,
    sec: int,
    *,
    seam_eps: float = SEAM_EPSILON,
) -> PhaseLabel | None:
    """Resolve the phase label at integer second `sec` using half-open `[start, end)`.

    If `sec` lands within `seam_eps` of an interval's `startSec`, deterministically
    assign it to the interval starting at `sec`.
    """
    for interval in timeline.intervals:
        if (
            abs(interval.startSec - sec) <= seam_eps
            and interval.endSec > interval.startSec + seam_eps
        ):
            return interval.phase

    for interval in timeline.intervals:
        if interval.startSec <= sec < interval.endSec:
            return interval.phase

    return None


def _sample_video_seconds(
    gt: VideoTimeline,
    pred: VideoTimeline,
) -> tuple[int, list[tuple[int, PhaseLabel, PhaseLabel | None]]]:
    """Sample `(second, gt_label, pred_label)` across `0 .. floor(gt.durationSeconds) - 1`."""
    if not math.isfinite(gt.durationSeconds):
        raise ValueError(f"gt.durationSeconds must be finite, got {gt.durationSeconds}")
    num_seconds = max(0, int(math.floor(gt.durationSeconds)))
    samples: list[tuple[int, PhaseLabel, PhaseLabel | None]] = []
    for sec in range(num_seconds):
        gt_label = _label_at_second(gt, sec)
        if gt_label is None:
            continue
        pred_label = _label_at_second(pred, sec)
        samples.append((sec, gt_label, pred_label))
    return num_seconds, samples


def evaluate_per_second_content(
    pairs: Sequence[tuple[VideoTimeline, VideoTimeline]],
) -> PerSecondEvaluation:
    """Evaluate 5-class per-second phase metrics, core macro-F1, and auxiliary recalls."""
    tp: dict[PhaseLabel, int] = {phase: 0 for phase in ALL_PHASES}
    fp: dict[PhaseLabel, int] = {phase: 0 for phase in ALL_PHASES}
    fn: dict[PhaseLabel, int] = {phase: 0 for phase in ALL_PHASES}
    support: dict[PhaseLabel, int] = {phase: 0 for phase in ALL_PHASES}
    total_seconds = 0

    for gt, pred in pairs:
        _, samples = _sample_video_seconds(gt, pred)
        for _sec, gt_label, pred_label in samples:
            total_seconds += 1
            support[gt_label] += 1
            if pred_label == gt_label:
                tp[gt_label] += 1
            else:
                fn[gt_label] += 1
                if pred_label is not None:
                    fp[pred_label] += 1

    per_class: dict[PhaseLabel, ClassPerSecondMetric] = {}
    for phase in ALL_PHASES:
        c_tp = tp[phase]
        c_fp = fp[phase]
        c_fn = fn[phase]
        precision = c_tp / (c_tp + c_fp) if (c_tp + c_fp) > 0 else 0.0
        recall = c_tp / (c_tp + c_fn) if (c_tp + c_fn) > 0 else 0.0
        f1 = (
            (2.0 * precision * recall) / (precision + recall)
            if (precision + recall) > 0.0
            else 0.0
        )
        per_class[phase] = ClassPerSecondMetric(
            phase=phase,
            tp=c_tp,
            fp=c_fp,
            fn=c_fn,
            supportSeconds=support[phase],
            precision=precision,
            recall=recall,
            f1=f1,
        )

    core_macro_f1 = sum(per_class[phase].f1 for phase in CORE_PHASES) / len(CORE_PHASES)
    missing_core_classes: list[PhaseLabel] = [
        phase for phase in CORE_PHASES if per_class[phase].supportSeconds == 0
    ]
    insufficient_support = len(missing_core_classes) > 0
    core_passed = (
        (not insufficient_support)
        and core_macro_f1 >= CORE_MACRO_F1_THRESHOLD - SEAM_EPSILON
        and all(
            per_class[phase].f1 >= CORE_CLASS_F1_THRESHOLD - SEAM_EPSILON
            for phase in CORE_PHASES
        )
    )

    uncertain_support = per_class["uncertain"].supportSeconds
    uncertain_recall = per_class["uncertain"].recall if uncertain_support > 0 else None
    idle_support = per_class["idle"].supportSeconds
    idle_recall = per_class["idle"].recall if idle_support > 0 else None

    missing_aux_classes: list[PhaseLabel] = [
        phase for phase in AUXILIARY_PHASES if per_class[phase].supportSeconds == 0
    ]
    auxiliary_passed = (
        len(missing_aux_classes) == 0
        and uncertain_recall is not None
        and uncertain_recall >= AUXILIARY_RECALL_THRESHOLD - SEAM_EPSILON
        and idle_recall is not None
        and idle_recall >= AUXILIARY_RECALL_THRESHOLD - SEAM_EPSILON
    )

    return PerSecondEvaluation(
        totalSeconds=total_seconds,
        perClass=per_class,
        coreMacroF1=core_macro_f1,
        insufficientSupport=insufficient_support,
        missingCoreClasses=missing_core_classes,
        passed=core_passed,
        uncertainRecall=uncertain_recall,
        uncertainSupportSeconds=uncertain_support,
        idleRecall=idle_recall,
        idleSupportSeconds=idle_support,
        missingClasses=missing_aux_classes,
        auxiliaryPassed=auxiliary_passed,
    )


def extract_visible_starts(
    timeline: VideoTimeline,
    *,
    phases: Sequence[PhaseLabel] = BOUNDARY_PHASES,
    is_ground_truth: bool = False,
    exclude_unknown_keys: set[tuple[int | None, PhaseLabel]] | None = None,
    epsilon: float = DEFAULT_EPSILON,
) -> tuple[dict[tuple[int | None, PhaseLabel], list[float]], set[tuple[int | None, PhaseLabel]]]:
    """Extract contiguous-run visible phase starts grouped by `(roundIndex, phase)`.

    Returns `(starts_by_key, unknown_t0_keys)`. When `is_ground_truth=True`, any run
    starting at `t = 0.0` with `trueStartUnknown=True` is excluded from starts and
    recorded in `unknown_t0_keys` so matching predicted `t = 0.0` starts can also be
    excluded from onset boundary evaluation.
    """
    target_phases = set(phases)
    starts: dict[tuple[int | None, PhaseLabel], list[float]] = defaultdict(list)
    unknown_t0_keys: set[tuple[int | None, PhaseLabel]] = set()

    prev: TimelineInterval | None = None
    for interval in timeline.intervals:
        is_continuation = (
            prev is not None
            and interval.phase == prev.phase
            and interval.roundIndex == prev.roundIndex
            and abs(interval.startSec - prev.endSec) <= epsilon
        )
        prev = interval

        if is_continuation or interval.phase not in target_phases:
            continue

        key = (interval.roundIndex, interval.phase)
        is_t0 = abs(interval.startSec) <= epsilon
        if is_ground_truth:
            if is_t0 and interval.trueStartUnknown:
                unknown_t0_keys.add(key)
                continue
        else:
            if is_t0 and exclude_unknown_keys is not None and key in exclude_unknown_keys:
                continue

        starts[key].append(interval.startSec)

    for key in starts:
        starts[key].sort(key=lambda sec: (0, sec) if math.isfinite(sec) else (1, 0.0))

    return dict(starts), unknown_t0_keys


def _is_better_dp_state(
    candidate: tuple[int, float],
    current: tuple[int, float],
    *,
    eps: float = 1e-12,
) -> bool:
    if candidate[0] != current[0]:
        return candidate[0] > current[0]
    return candidate[1] > current[1] + eps


def match_boundary_starts(
    gt_starts: Sequence[float],
    pred_starts: Sequence[float],
    *,
    tolerance_sec: float = DEFAULT_BOUNDARY_TOLERANCE_SEC,
) -> tuple[list[tuple[float, float, float]], list[float], list[float]]:
    """Exact 1-to-1 optimal matching maximizing matched count, then minimizing total error.

    Because order-preserving matching on 1D timestamps is globally optimal under L1 error
    and uniform tolerance, O(N * M) dynamic programming finds the exact optimum.
    """
    if math.isnan(tolerance_sec) or tolerance_sec < 0.0:
        raise ValueError(
            f"tolerance_sec must be non-negative and not NaN, got {tolerance_sec}"
        )

    gt = sorted(t for t in gt_starts if math.isfinite(t))
    pred = sorted(t for t in pred_starts if math.isfinite(t))
    invalid_gt = [t for t in gt_starts if not math.isfinite(t)]
    invalid_pred = [t for t in pred_starts if not math.isfinite(t)]
    n = len(gt)
    m = len(pred)

    # dp[i][j] = (matched_count, -total_abs_error) for prefixes gt[:i], pred[:j]
    dp: list[list[tuple[int, float]]] = [
        [(0, 0.0) for _ in range(m + 1)] for _ in range(n + 1)
    ]
    choice: list[list[int]] = [[0 for _ in range(m + 1)] for _ in range(n + 1)]
    # choice codes: 1 = skip_gt, 2 = skip_pred, 3 = match

    for i in range(1, n + 1):
        choice[i][0] = 1
    for j in range(1, m + 1):
        choice[0][j] = 2

    for i in range(1, n + 1):
        g_val = gt[i - 1]
        for j in range(1, m + 1):
            p_val = pred[j - 1]

            best_state = dp[i - 1][j]
            best_choice = 1

            skip_pred_state = dp[i][j - 1]
            if _is_better_dp_state(skip_pred_state, best_state):
                best_state = skip_pred_state
                best_choice = 2

            err = abs(p_val - g_val)
            if math.isfinite(err) and (
                tolerance_sec == math.inf or err <= tolerance_sec + SEAM_EPSILON
            ):
                prev_count, prev_neg_err = dp[i - 1][j - 1]
                match_state = (prev_count + 1, prev_neg_err - err)
                if _is_better_dp_state(match_state, best_state):
                    best_state = match_state
                    best_choice = 3

            dp[i][j] = best_state
            choice[i][j] = best_choice

    matched: list[tuple[float, float, float]] = []
    unmatched_gt: list[float] = []
    unmatched_pred: list[float] = []

    i, j = n, m
    while i > 0 or j > 0:
        move = choice[i][j]
        if move == 3:
            g_val = gt[i - 1]
            p_val = pred[j - 1]
            matched.append((g_val, p_val, abs(p_val - g_val)))
            i -= 1
            j -= 1
        elif move == 1:
            unmatched_gt.append(gt[i - 1])
            i -= 1
        else:
            unmatched_pred.append(pred[j - 1])
            j -= 1

    matched.reverse()
    unmatched_gt.reverse()
    unmatched_pred.reverse()
    unmatched_gt.extend(invalid_gt)
    unmatched_pred.extend(invalid_pred)
    return matched, unmatched_gt, unmatched_pred


def _match_video_boundaries(
    gt: VideoTimeline,
    pred: VideoTimeline,
    *,
    tolerance_sec: float = DEFAULT_BOUNDARY_TOLERANCE_SEC,
) -> tuple[list[BoundaryPair], list[BoundaryPoint], list[BoundaryPoint]]:
    """Match visible threading/knot_tying starts for a single `(gt, pred)` video pair."""
    gt_starts_map, unknown_t0_keys = extract_visible_starts(
        gt,
        phases=BOUNDARY_PHASES,
        is_ground_truth=True,
    )
    pred_starts_map, _ = extract_visible_starts(
        pred,
        phases=BOUNDARY_PHASES,
        is_ground_truth=False,
        exclude_unknown_keys=unknown_t0_keys,
    )

    all_keys = sorted(
        set(gt_starts_map.keys()) | set(pred_starts_map.keys()),
        key=lambda item: (-1 if item[0] is None else item[0], item[1]),
    )

    matched_pairs: list[BoundaryPair] = []
    missed_points: list[BoundaryPoint] = []
    false_alarm_points: list[BoundaryPoint] = []

    for round_idx, phase in all_keys:
        gt_list = gt_starts_map.get((round_idx, phase), [])
        pred_list = pred_starts_map.get((round_idx, phase), [])
        pairs, unmatched_gt, unmatched_pred = match_boundary_starts(
            gt_list,
            pred_list,
            tolerance_sec=tolerance_sec,
        )
        for gt_sec, pred_sec, abs_err in pairs:
            matched_pairs.append(
                BoundaryPair(
                    videoId=gt.videoId,
                    roundIndex=round_idx,
                    phase=phase,
                    gtSec=gt_sec,
                    predSec=pred_sec,
                    absErrorSec=abs_err,
                )
            )
        for gt_sec in unmatched_gt:
            missed_points.append(
                BoundaryPoint(
                    videoId=gt.videoId,
                    roundIndex=round_idx,
                    phase=phase,
                    sec=gt_sec,
                )
            )
        for pred_sec in unmatched_pred:
            false_alarm_points.append(
                BoundaryPoint(
                    videoId=gt.videoId,
                    roundIndex=round_idx,
                    phase=phase,
                    sec=pred_sec,
                )
            )

    return matched_pairs, missed_points, false_alarm_points


def _nearest_rank_p90(values: Sequence[float]) -> float | None:
    if not values:
        return None
    sorted_vals = sorted(values)
    idx = math.ceil(0.9 * len(sorted_vals)) - 1
    return sorted_vals[max(0, min(idx, len(sorted_vals) - 1))]


def _require_positive_finite_tolerance(
    tolerance_sec: float,
    *,
    name: str = "tolerance_sec",
) -> float:
    if (
        isinstance(tolerance_sec, bool)
        or not isinstance(tolerance_sec, (int, float))
        or not math.isfinite(tolerance_sec)
        or tolerance_sec <= 0.0
    ):
        raise ValueError(f"{name} must be finite and > 0, got {tolerance_sec!r}")
    return float(tolerance_sec)


def evaluate_boundary_localization(
    pairs: Sequence[tuple[VideoTimeline, VideoTimeline]],
    *,
    tolerance_sec: float = DEFAULT_BOUNDARY_TOLERANCE_SEC,
) -> BoundaryEvaluation:
    """Evaluate threading & knot_tying boundary precision, recall, and combined P90 error."""
    tolerance_sec = _require_positive_finite_tolerance(tolerance_sec)
    pairs_by_phase: dict[PhaseLabel, list[BoundaryPair]] = {
        phase: [] for phase in BOUNDARY_PHASES
    }
    fn_by_phase: dict[PhaseLabel, list[BoundaryPoint]] = {
        phase: [] for phase in BOUNDARY_PHASES
    }
    fp_by_phase: dict[PhaseLabel, list[BoundaryPoint]] = {
        phase: [] for phase in BOUNDARY_PHASES
    }

    for gt, pred in pairs:
        v_matched, v_missed, v_fp = _match_video_boundaries(
            gt,
            pred,
            tolerance_sec=tolerance_sec,
        )
        for pair in v_matched:
            pairs_by_phase[pair.phase].append(pair)
        for point in v_missed:
            fn_by_phase[point.phase].append(point)
        for point in v_fp:
            fp_by_phase[point.phase].append(point)

    per_class: dict[PhaseLabel, ClassBoundaryMetric] = {}
    all_errors: list[float] = []
    for phase in BOUNDARY_PHASES:
        matched_list = pairs_by_phase[phase]
        missed_list = fn_by_phase[phase]
        fp_list = fp_by_phase[phase]
        matched_count = len(matched_list)
        fn_count = len(missed_list)
        fp_count = len(fp_list)
        gt_count = matched_count + fn_count
        pred_count = matched_count + fp_count
        precision = matched_count / pred_count if pred_count > 0 else 0.0
        recall = matched_count / gt_count if gt_count > 0 else 0.0

        per_class[phase] = ClassBoundaryMetric(
            phase=phase,
            gtCount=gt_count,
            predCount=pred_count,
            matchedCount=matched_count,
            falsePositiveCount=fp_count,
            falseNegativeCount=fn_count,
            precision=precision,
            recall=recall,
            pairs=matched_list,
            unmatchedGt=missed_list,
            unmatchedPred=fp_list,
        )
        all_errors.extend(pair.absErrorSec for pair in matched_list)

    p90_abs_error = _nearest_rank_p90(all_errors)
    insufficient_support = any(per_class[phase].gtCount == 0 for phase in BOUNDARY_PHASES)
    passed = (
        (not insufficient_support)
        and all(
            per_class[phase].precision >= BOUNDARY_PRECISION_THRESHOLD - SEAM_EPSILON
            and per_class[phase].recall >= BOUNDARY_RECALL_THRESHOLD - SEAM_EPSILON
            for phase in BOUNDARY_PHASES
        )
        and p90_abs_error is not None
        and p90_abs_error <= BOUNDARY_P90_THRESHOLD_SEC + SEAM_EPSILON
    )

    return BoundaryEvaluation(
        toleranceSec=tolerance_sec,
        perClass=per_class,
        totalMatchedCount=len(all_errors),
        p90AbsErrorSec=p90_abs_error,
        insufficientSupport=insufficient_support,
        passed=passed,
    )


def _check_video_multi_round(
    gt: VideoTimeline,
    pred: VideoTimeline,
    *,
    epsilon: float = DEFAULT_EPSILON,
) -> tuple[bool, bool, int, int, int, list[str]]:
    """Evaluate multi-round ordering and interruption outcomes for a single video.

    Returns `(is_multi_round, multi_round_ok, interrupted_total, interrupted_matched,
    false_completed_count, errors)`.
    """
    errors: list[str] = []
    pred_chronology_ok = True
    seen_pred_indices: set[int] = set()
    duration_finite = math.isfinite(pred.durationSeconds)
    if not duration_finite:
        pred_chronology_ok = False
        errors.append(
            f"{gt.videoId}: predicted durationSeconds must be finite, "
            f"got {pred.durationSeconds}"
        )

    for idx, rnd in enumerate(pred.rounds):
        if rnd.roundIndex in seen_pred_indices:
            pred_chronology_ok = False
            errors.append(
                f"{gt.videoId}: duplicate predicted roundIndex {rnd.roundIndex}"
            )
        seen_pred_indices.add(rnd.roundIndex)

        if rnd.interruptedAtSec is not None and not math.isfinite(rnd.interruptedAtSec):
            pred_chronology_ok = False
            errors.append(
                f"{gt.videoId} round {rnd.roundIndex}: non-finite "
                f"interruptedAtSec ({rnd.interruptedAtSec})"
            )

        timestamps_finite = math.isfinite(rnd.startSec) and math.isfinite(rnd.endSec)
        if not timestamps_finite:
            pred_chronology_ok = False
            errors.append(
                f"{gt.videoId} round {rnd.roundIndex}: non-finite timestamps "
                f"[{rnd.startSec}, {rnd.endSec}]"
            )
        if timestamps_finite and (
            rnd.startSec < -epsilon
            or (duration_finite and rnd.endSec > pred.durationSeconds + epsilon)
        ):
            pred_chronology_ok = False
            errors.append(
                f"{gt.videoId} round {rnd.roundIndex}: bounds "
                f"[{rnd.startSec}, {rnd.endSec}] outside [0, {pred.durationSeconds}]"
            )
        if timestamps_finite and rnd.endSec <= rnd.startSec + epsilon:
            pred_chronology_ok = False
            errors.append(
                f"{gt.videoId} round {rnd.roundIndex}: endSec ({rnd.endSec}) "
                f"<= startSec ({rnd.startSec})"
            )
        if idx > 0:
            prev = pred.rounds[idx - 1]
            if (
                timestamps_finite
                and math.isfinite(prev.endSec)
                and rnd.startSec < prev.endSec - epsilon
            ):
                pred_chronology_ok = False
                errors.append(
                    f"{gt.videoId}: predicted round {rnd.roundIndex} starts at "
                    f"{rnd.startSec} before previous round {prev.roundIndex} ends at {prev.endSec}"
                )
            if rnd.roundIndex <= prev.roundIndex:
                pred_chronology_ok = False
                errors.append(
                    f"{gt.videoId}: predicted round indices not strictly ascending "
                    f"({prev.roundIndex} -> {rnd.roundIndex})"
                )

    is_multi_round = len(gt.rounds) >= 2
    multi_round_ok = True
    if is_multi_round:
        gt_order = [r.roundIndex for r in gt.rounds]
        pred_order = [r.roundIndex for r in pred.rounds]
        if pred_order != gt_order:
            multi_round_ok = False
            errors.append(
                f"{gt.videoId}: round order mismatch (expected {gt_order}, got {pred_order})"
            )
        if not pred_chronology_ok:
            multi_round_ok = False

    pred_by_index = {r.roundIndex: r for r in pred.rounds}
    interrupted_total = 0
    interrupted_matched = 0
    false_completed_count = 0

    for gt_round in gt.rounds:
        pred_round = pred_by_index.get(gt_round.roundIndex)
        if gt_round.outcome == "interrupted":
            interrupted_total += 1
            if pred_round is not None and pred_round.outcome == "interrupted":
                interrupted_matched += 1
            else:
                got_outcome = pred_round.outcome if pred_round is not None else "missing"
                errors.append(
                    f"{gt.videoId} round {gt_round.roundIndex}: expected outcome "
                    f"'interrupted', got {got_outcome!r}"
                )

        if gt_round.outcome in {"interrupted", "unknown"}:
            if pred_round is not None and pred_round.outcome == "completed":
                false_completed_count += 1
                errors.append(
                    f"{gt.videoId} round {gt_round.roundIndex}: GT outcome is "
                    f"{gt_round.outcome!r} but falsely predicted 'completed'"
                )

    return (
        is_multi_round,
        multi_round_ok,
        interrupted_total,
        interrupted_matched,
        false_completed_count,
        errors,
    )


def evaluate_multi_round_and_interruptions(
    pairs: Sequence[tuple[VideoTimeline, VideoTimeline]],
    *,
    epsilon: float = DEFAULT_EPSILON,
) -> MultiRoundEvaluation:
    """Evaluate multi-round count/order and interruption outcome fidelity."""
    multi_round_videos = 0
    multi_round_passed = 0
    interrupted_total = 0
    interrupted_matched = 0
    false_completed_count = 0
    errors: list[str] = []

    for gt, pred in pairs:
        (
            is_multi,
            multi_ok,
            v_int_total,
            v_int_matched,
            v_false_completed,
            v_errors,
        ) = _check_video_multi_round(gt, pred, epsilon=epsilon)

        if is_multi:
            multi_round_videos += 1
            if multi_ok:
                multi_round_passed += 1
        interrupted_total += v_int_total
        interrupted_matched += v_int_matched
        false_completed_count += v_false_completed
        errors.extend(v_errors)

    passed = (
        multi_round_passed == multi_round_videos
        and interrupted_matched == interrupted_total
        and false_completed_count == 0
        and len(errors) == 0
    )

    return MultiRoundEvaluation(
        multiRoundVideoCount=multi_round_videos,
        multiRoundPassedCount=multi_round_passed,
        interruptedRoundCount=interrupted_total,
        interruptedRoundMatchedCount=interrupted_matched,
        falseCompletedCount=false_completed_count,
        errors=errors,
        passed=passed,
    )


def evaluate_shift_invariance_dataset(
    pairs: Sequence[tuple[VideoTimeline, VideoTimeline]],
    *,
    tolerance_sec: float = DEFAULT_SHIFT_TOLERANCE_SEC,
) -> ShiftInvarianceEvaluation:
    """Evaluate montage cut-point shift invariance across one or more video pairs."""
    tolerance_sec = _require_positive_finite_tolerance(tolerance_sec)
    added_starts = 0
    lost_starts = 0
    max_offset_sec = 0.0
    errors: list[str] = []

    for baseline, shifted in pairs:
        if baseline.videoId != shifted.videoId:
            errors.append(
                f"videoId mismatch in shift-invariance pair: "
                f"{baseline.videoId!r} vs {shifted.videoId!r}"
            )
            continue

        base_starts, unknown_t0_keys = extract_visible_starts(
            baseline,
            phases=BOUNDARY_PHASES,
            is_ground_truth=True,
        )
        shift_starts, _ = extract_visible_starts(
            shifted,
            phases=BOUNDARY_PHASES,
            is_ground_truth=False,
            exclude_unknown_keys=unknown_t0_keys,
        )

        all_keys = sorted(
            set(base_starts.keys()) | set(shift_starts.keys()),
            key=lambda item: (-1 if item[0] is None else item[0], item[1]),
        )

        for round_idx, phase in all_keys:
            b_list = base_starts.get((round_idx, phase), [])
            s_list = shift_starts.get((round_idx, phase), [])
            # Optimal order-preserving min-cost alignment of size min(len(b), len(s))
            matched, unmatched_base, unmatched_shift = match_boundary_starts(
                b_list,
                s_list,
                tolerance_sec=math.inf,
            )
            lost_starts += len(unmatched_base)
            added_starts += len(unmatched_shift)

            for base_sec, shift_sec, abs_err in matched:
                if abs_err > max_offset_sec:
                    max_offset_sec = abs_err
                if abs_err > tolerance_sec + SEAM_EPSILON:
                    errors.append(
                        f"{baseline.videoId} round={round_idx} phase={phase}: "
                        f"start drifted {abs_err:.3f}s ({base_sec}s -> {shift_sec}s > {tolerance_sec}s)"
                    )
            for base_sec in unmatched_base:
                errors.append(
                    f"{baseline.videoId} round={round_idx} phase={phase}: "
                    f"lost start at {base_sec}s after montage shift"
                )
            for shift_sec in unmatched_shift:
                errors.append(
                    f"{baseline.videoId} round={round_idx} phase={phase}: "
                    f"added spurious start at {shift_sec}s after montage shift"
                )

    passed = (
        len(pairs) > 0
        and added_starts == 0
        and lost_starts == 0
        and max_offset_sec <= tolerance_sec + SEAM_EPSILON
        and len(errors) == 0
    )

    return ShiftInvarianceEvaluation(
        videoCount=len(pairs),
        addedStarts=added_starts,
        lostStarts=lost_starts,
        maxOffsetSec=max_offset_sec,
        toleranceSec=tolerance_sec,
        errors=errors,
        passed=passed,
    )


def evaluate_shift_invariance(
    baseline: VideoTimeline,
    shifted: VideoTimeline,
    *,
    tolerance_sec: float = DEFAULT_SHIFT_TOLERANCE_SEC,
) -> ShiftInvarianceEvaluation:
    """Evaluate montage cut-point shift invariance for a single video."""
    return evaluate_shift_invariance_dataset(
        [(baseline, shifted)],
        tolerance_sec=tolerance_sec,
    )


def _index_by_video_id(
    timelines: Sequence[VideoTimeline],
    *,
    role: str,
) -> dict[str, VideoTimeline]:
    indexed: dict[str, VideoTimeline] = {}
    for timeline in timelines:
        if timeline.videoId in indexed:
            raise ValueError(f"Duplicate {role} videoId: {timeline.videoId!r}")
        indexed[timeline.videoId] = timeline
    return indexed


def evaluate_dataset(
    ground_truths: Sequence[VideoTimeline],
    predictions: Sequence[VideoTimeline],
    *,
    shifted_predictions: Sequence[VideoTimeline] | None = None,
    boundary_tolerance_sec: float = DEFAULT_BOUNDARY_TOLERANCE_SEC,
    shift_tolerance_sec: float = DEFAULT_SHIFT_TOLERANCE_SEC,
    metadata: RunMetadata | None = None,
) -> DatasetAcceptanceReport:
    """Run all acceptance gates across a dataset and produce replayable diagnostics."""
    boundary_tolerance_sec = _require_positive_finite_tolerance(
        boundary_tolerance_sec, name="boundary_tolerance_sec"
    )
    shift_tolerance_sec = _require_positive_finite_tolerance(
        shift_tolerance_sec, name="shift_tolerance_sec"
    )
    _index_by_video_id(ground_truths, role="ground_truth")
    pred_by_id = _index_by_video_id(predictions, role="prediction")

    matched_pairs: list[tuple[VideoTimeline, VideoTimeline]] = []
    missing_ids: list[str] = []
    diagnostics: list[VideoDiagnostic] = []

    for gt in ground_truths:
        pred = pred_by_id.get(gt.videoId)
        if pred is None:
            missing_ids.append(gt.videoId)
            diagnostics.append(
                VideoDiagnostic(
                    videoId=gt.videoId,
                    durationSeconds=gt.durationSeconds,
                    predictionMissing=True,
                    structure=StructureCheckResult(
                        passed=False,
                        errors=[f"missing prediction for video {gt.videoId!r}"],
                    ),
                    gtRoundCount=len(gt.rounds),
                    predRoundCount=0,
                    gtRoundOutcomes=[r.outcome for r in gt.rounds],
                    predRoundOutcomes=[],
                    passed=False,
                )
            )
            continue

        matched_pairs.append((gt, pred))
        structure_res = validate_timeline_structure(pred)
        v_matched, v_missed, v_fp = _match_video_boundaries(
            gt,
            pred,
            tolerance_sec=boundary_tolerance_sec,
        )
        _, _, _, _, _, v_multi_errors = _check_video_multi_round(gt, pred)

        _, sec_samples = _sample_video_seconds(gt, pred)
        misclassified_secs = [
            sec for sec, gt_label, pred_label in sec_samples if pred_label != gt_label
        ]
        # Record onset of each contiguous misclassified run plus boundary FN/FP timestamps
        replay_timestamps: set[float] = set()
        for idx, sec in enumerate(misclassified_secs):
            if idx == 0 or sec != misclassified_secs[idx - 1] + 1:
                replay_timestamps.add(float(sec))
        for point in v_missed:
            if math.isfinite(point.sec):
                replay_timestamps.add(point.sec)
        for point in v_fp:
            if math.isfinite(point.sec):
                replay_timestamps.add(point.sec)

        video_passed = (
            structure_res.passed
            and len(v_multi_errors) == 0
            and len(v_missed) == 0
            and len(v_fp) == 0
        )

        diagnostics.append(
            VideoDiagnostic(
                videoId=gt.videoId,
                durationSeconds=gt.durationSeconds,
                predictionMissing=False,
                structure=structure_res,
                gtRoundCount=len(gt.rounds),
                predRoundCount=len(pred.rounds),
                gtRoundOutcomes=[r.outcome for r in gt.rounds],
                predRoundOutcomes=[r.outcome for r in pred.rounds],
                matchedBoundaries=v_matched,
                missedBoundaries=v_missed,
                falseAlarmBoundaries=v_fp,
                replayErrorTimestampsSec=sorted(replay_timestamps),
                misclassifiedSecondsCount=len(misclassified_secs),
                multiRoundErrors=v_multi_errors,
                passed=video_passed,
            )
        )

    per_second = evaluate_per_second_content(matched_pairs)
    boundary = evaluate_boundary_localization(
        matched_pairs,
        tolerance_sec=boundary_tolerance_sec,
    )
    multi_round = evaluate_multi_round_and_interruptions(matched_pairs)

    shift_eval: ShiftInvarianceEvaluation | None = None
    if shifted_predictions is not None:
        shifted_by_id = _index_by_video_id(shifted_predictions, role="shifted_prediction")
        shift_pairs: list[tuple[VideoTimeline, VideoTimeline]] = []
        missing_shift_errors: list[str] = []
        for gt, _pred in matched_pairs:
            if gt.videoId not in shifted_by_id:
                missing_shift_errors.append(
                    f"missing shifted prediction for evaluated video {gt.videoId!r}"
                )
        for video_id, shifted in shifted_by_id.items():
            baseline = pred_by_id.get(video_id)
            if baseline is None:
                missing_shift_errors.append(
                    f"shifted prediction {video_id!r} has no matching baseline prediction"
                )
            else:
                shift_pairs.append((baseline, shifted))
        shift_eval = evaluate_shift_invariance_dataset(
            shift_pairs,
            tolerance_sec=shift_tolerance_sec,
        )
        if missing_shift_errors:
            shift_eval = shift_eval.model_copy(
                update={
                    "errors": [*shift_eval.errors, *missing_shift_errors],
                    "passed": False,
                }
            )

    structure_passed = (
        len(ground_truths) > 0
        and len(missing_ids) == 0
        and all(diag.structure.passed for diag in diagnostics)
    )

    overall_passed = (
        len(ground_truths) > 0
        and len(missing_ids) == 0
        and structure_passed
        and per_second.passed
        and boundary.passed
        and multi_round.passed
        and (shift_eval is None or shift_eval.passed)
    )

    return DatasetAcceptanceReport(
        videoCount=len(ground_truths),
        evaluatedVideoCount=len(matched_pairs),
        missingPredictionVideoIds=missing_ids,
        structurePassed=structure_passed,
        perSecond=per_second,
        boundary=boundary,
        multiRound=multi_round,
        shiftInvariance=shift_eval,
        videoDiagnostics=diagnostics,
        metadata=metadata,
        overallPassed=overall_passed,
    )
