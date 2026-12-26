"""Offline CLI for running phase-segmentation acceptance & demo regression reports."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from suture_scoring.evaluation.demo_regression import (
    DEFAULT_DEMO_TOLERANCE_SEC,
    evaluate_demo_events_v1,
    evaluate_demo_timeline,
)
from suture_scoring.evaluation.metrics import (
    AUXILIARY_RECALL_THRESHOLD,
    BOUNDARY_P90_THRESHOLD_SEC,
    BOUNDARY_PRECISION_THRESHOLD,
    BOUNDARY_RECALL_THRESHOLD,
    CORE_CLASS_F1_THRESHOLD,
    CORE_MACRO_F1_THRESHOLD,
    DEFAULT_BOUNDARY_TOLERANCE_SEC,
    DEFAULT_SHIFT_TOLERANCE_SEC,
    evaluate_dataset,
)
from suture_scoring.evaluation.models import (
    ALL_PHASES,
    BOUNDARY_PHASES,
    DatasetAcceptanceReport,
    DemoRegressionResult,
    RunMetadata,
    VideoTimeline,
)
from suture_scoring.schemas import ScoringResultV1


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_timelines_json(path: Path) -> tuple[list[VideoTimeline], RunMetadata | None]:
    """Load one or more `VideoTimeline` records (and optional `RunMetadata`) from JSON."""
    raw = _load_json(path)
    metadata: RunMetadata | None = None

    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict) and "videos" in raw:
        items = raw["videos"]
        if not isinstance(items, list):
            raise ValueError(f"{path}: 'videos' must be a JSON array")
        if raw.get("metadata") is not None:
            metadata = RunMetadata.model_validate(raw["metadata"])
    elif isinstance(raw, dict):
        items = [raw]
    else:
        raise ValueError(f"{path}: expected a JSON object or array of VideoTimeline records")

    timelines = [VideoTimeline.model_validate(item) for item in items]
    return timelines, metadata


def load_single_timeline_json(path: Path) -> VideoTimeline:
    """Load a single `VideoTimeline` record from JSON."""
    raw = _load_json(path)
    if isinstance(raw, list):
        if len(raw) != 1:
            raise ValueError(f"{path}: expected exactly 1 VideoTimeline, got {len(raw)}")
        raw = raw[0]
    elif isinstance(raw, dict) and "videos" in raw:
        videos = raw["videos"]
        if not isinstance(videos, list) or len(videos) != 1:
            raise ValueError(f"{path}: expected exactly 1 video in 'videos'")
        raw = videos[0]
    return VideoTimeline.model_validate(raw)


def _fmt_pass(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


def _fmt_opt_float(value: float | None, *, digits: int = 3, suffix: str = "") -> str:
    if value is None:
        return "N/A"
    return f"{value:.{digits}f}{suffix}"


def _fmt_sec_list(timestamps: Sequence[float]) -> str:
    if not timestamps:
        return "-"
    return ", ".join(f"{t:.1f}s" for t in timestamps)


def _escape_md_cell(value: str) -> str:
    """Escape pipes and collapse line breaks so GFM table cells stay single-line."""
    collapsed = " ".join(value.replace("\r\n", "\n").replace("\r", "\n").splitlines())
    return collapsed.replace("|", r"\|")


def _escape_md_inline_code(value: str) -> str:
    """Wrap a cell value in GFM inline code without breaking tables or backticks."""
    escaped = _escape_md_cell(value)
    ticks = "`"
    while ticks in escaped:
        ticks += "`"
    pad = " " if escaped.startswith("`") or escaped.endswith("`") else ""
    return f"{ticks}{pad}{escaped}{pad}{ticks}"


def _positive_finite_float(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float value: {raw!r}") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise argparse.ArgumentTypeError(f"must be a finite number > 0, got {raw!r}")
    return value


def format_acceptance_report_markdown(report: DatasetAcceptanceReport) -> str:
    """Render a `DatasetAcceptanceReport` as clean GFM summary and per-video tables (§5)."""
    lines: list[str] = [
        "# Phase-Segmentation Acceptance Report",
        "",
        f"- **Overall Verdict**: **{_fmt_pass(report.overallPassed)}**",
        f"- **Videos Evaluated**: {report.evaluatedVideoCount} / {report.videoCount}",
    ]
    if report.missingPredictionVideoIds:
        escaped_missing = ", ".join(
            _escape_md_cell(vid) for vid in report.missingPredictionVideoIds
        )
        lines.append(f"- **Missing Predictions**: {escaped_missing}")

    ps = report.perSecond
    bd = report.boundary
    mr = report.multiRound
    sh = report.shiftInvariance

    lines.extend(
        [
            "",
            "## Gate Summary",
            "",
            "| Gate | Actual | Threshold | Sample Size | Status |",
            "|---|---|---|---|---|",
            (
                f"| Output Structure | {sum(1 for d in report.videoDiagnostics if d.structure.passed)}"
                f"/{report.videoCount} valid | 100% contiguous, no duplicates | "
                f"{report.videoCount} videos | {_fmt_pass(report.structurePassed)} |"
            ),
            (
                f"| Core Phase Per-Second F1 | macro={ps.coreMacroF1:.3f}, "
                f"min={min(ps.perClass[p].f1 for p in ('prep_instruments', 'threading', 'knot_tying')):.3f} | "
                f"macro >= {CORE_MACRO_F1_THRESHOLD:.2f}, each >= {CORE_CLASS_F1_THRESHOLD:.2f} | "
                f"{ps.totalSeconds}s | {_fmt_pass(ps.passed)} |"
            ),
            (
                f"| Occlusion & Idle Recall (Advisory) | "
                f"uncertain={_fmt_opt_float(ps.uncertainRecall)}, "
                f"idle={_fmt_opt_float(ps.idleRecall)} | "
                f"each >= {AUXILIARY_RECALL_THRESHOLD:.2f} | "
                f"uncertain={ps.uncertainSupportSeconds}s, idle={ps.idleSupportSeconds}s | "
                f"{_fmt_pass(ps.auxiliaryPassed)} |"
            ),
            (
                f"| Boundary Localization | "
                f"th P/R={bd.perClass['threading'].precision:.3f}/{bd.perClass['threading'].recall:.3f}, "
                f"kn P/R={bd.perClass['knot_tying'].precision:.3f}/{bd.perClass['knot_tying'].recall:.3f}, "
                f"P90={_fmt_opt_float(bd.p90AbsErrorSec, suffix='s')} | "
                f"P/R >= {BOUNDARY_PRECISION_THRESHOLD:.2f}/{BOUNDARY_RECALL_THRESHOLD:.2f}, "
                f"P90 <= {BOUNDARY_P90_THRESHOLD_SEC:.1f}s (tol ±{bd.toleranceSec:.1f}s) | "
                f"{bd.totalMatchedCount} matched | {_fmt_pass(bd.passed)} |"
            ),
            (
                f"| Multi-Round & Interruptions | "
                f"multi={mr.multiRoundPassedCount}/{mr.multiRoundVideoCount}, "
                f"int={mr.interruptedRoundMatchedCount}/{mr.interruptedRoundCount}, "
                f"falseCompleted={mr.falseCompletedCount} | "
                f"100% order & interruption, 0 falseCompleted | "
                f"{mr.multiRoundVideoCount} multi / {mr.interruptedRoundCount} int | "
                f"{_fmt_pass(mr.passed)} |"
            ),
        ]
    )

    if sh is not None:
        lines.append(
            f"| Montage Shift-Invariance | "
            f"added={sh.addedStarts}, lost={sh.lostStarts}, maxOffset={sh.maxOffsetSec:.3f}s | "
            f"added=0, lost=0, maxOffset <= {sh.toleranceSec:.1f}s | "
            f"{sh.videoCount} videos | {_fmt_pass(sh.passed)} |"
        )

    lines.extend(
        [
            "",
            "## Per-Second Phase Metrics",
            "",
            "| Phase | Support (s) | TP | FP | FN | Precision | Recall | F1 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for phase in ALL_PHASES:
        m = ps.perClass[phase]
        lines.append(
            f"| `{phase}` | {m.supportSeconds} | {m.tp} | {m.fp} | {m.fn} | "
            f"{m.precision:.3f} | {m.recall:.3f} | {m.f1:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Boundary Localization Metrics",
            "",
            "| Phase | GT | Pred | Matched | FP | FN | Precision | Recall |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for phase in BOUNDARY_PHASES:
        bm = bd.perClass[phase]
        lines.append(
            f"| `{phase}` | {bm.gtCount} | {bm.predCount} | {bm.matchedCount} | "
            f"{bm.falsePositiveCount} | {bm.falseNegativeCount} | "
            f"{bm.precision:.3f} | {bm.recall:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Per-Video Diagnostics",
            "",
            "| Video ID | Rounds (GT/Pred) | Outcomes (GT -> Pred) | Matched | Missed (FN) | False Alarm (FP) | Max Boundary Err | Misclassified (s) | Replay Error Timestamps | Status |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    for diag in report.videoDiagnostics:
        max_err = (
            max(p.absErrorSec for p in diag.matchedBoundaries)
            if diag.matchedBoundaries
            else None
        )
        gt_out = ",".join(diag.gtRoundOutcomes) or "-"
        pred_out = ",".join(diag.predRoundOutcomes) or ("MISSING" if diag.predictionMissing else "-")
        lines.append(
            f"| {_escape_md_inline_code(diag.videoId)} | {diag.gtRoundCount}/{diag.predRoundCount} | "
            f"{gt_out} -> {pred_out} | {len(diag.matchedBoundaries)} | "
            f"{len(diag.missedBoundaries)} | {len(diag.falseAlarmBoundaries)} | "
            f"{_fmt_opt_float(max_err, digits=2, suffix='s')} | "
            f"{diag.misclassifiedSecondsCount} | "
            f"{_fmt_sec_list(diag.replayErrorTimestampsSec)} | "
            f"{_fmt_pass(diag.passed)} |"
        )

    if report.metadata is not None:
        meta = report.metadata
        model_ver = _escape_md_cell(meta.modelVersion) if meta.modelVersion else "N/A"
        lines.extend(
            [
                "",
                "## Run Metadata",
                "",
                "| Field | Value |",
                "|---|---|",
                f"| Model Version | {model_ver} |",
                f"| Montage Count | {meta.montageCount if meta.montageCount is not None else 'N/A'} |",
                f"| API Call Count | {meta.apiCallCount if meta.apiCallCount is not None else 'N/A'} |",
                f"| Total Elapsed | {_fmt_opt_float(meta.totalElapsedSeconds, digits=2, suffix='s')} |",
                f"| Estimated Cost | {f'${meta.estimatedCostUsd:.4f}' if meta.estimatedCostUsd is not None else 'N/A'} |",
            ]
        )

    return "\n".join(lines) + "\n"


def format_demo_regression_markdown(result: DemoRegressionResult) -> str:
    """Render a `DemoRegressionResult` as a clean GFM anchor table."""
    lines: list[str] = [
        f"# Demo Anchor Regression ({result.sourceType})",
        "",
        f"- **Verdict**: **{_fmt_pass(result.passed)}**",
        f"- **Tolerance**: ±{result.toleranceSec:.2f}s",
        "",
        "| Check | Expected | Actual | Abs Error | Status | Detail |",
        "|---|---:|---:|---:|---|---|",
    ]
    for check in result.checks:
        lines.append(
            f"| {_escape_md_inline_code(check.name)} | "
            f"{_fmt_opt_float(check.expectedSec, digits=2, suffix='s')} | "
            f"{_fmt_opt_float(check.actualSec, digits=2, suffix='s')} | "
            f"{_fmt_opt_float(check.absErrorSec, digits=2, suffix='s')} | "
            f"{_fmt_pass(check.passed)} | {_escape_md_cell(check.detail)} |"
        )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m suture_scoring.evaluation",
        description="Offline phase-segmentation acceptance & 116s demo regression evaluator.",
    )
    parser.add_argument(
        "--gt",
        type=Path,
        help="Path to ground-truth VideoTimeline JSON file (single object, array, or {'videos': [...]})",
    )
    parser.add_argument(
        "--pred",
        type=Path,
        help="Path to predicted VideoTimeline JSON file",
    )
    parser.add_argument(
        "--shifted-pred",
        type=Path,
        help="Optional path to montage-shifted predicted VideoTimeline JSON file",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        help="Optional path to RunMetadata JSON file",
    )
    parser.add_argument(
        "--demo-timeline",
        type=Path,
        help="Optional path to canonical 116s demo VideoTimeline JSON file for anchor regression",
    )
    parser.add_argument(
        "--demo-result-v1",
        type=Path,
        help="Optional path to canonical 116s demo ScoringResultV1 JSON file for event regression",
    )
    parser.add_argument(
        "--format",
        choices=("json", "markdown"),
        default="markdown",
        help="Output report format (default: markdown)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional output file path (writes to stdout if omitted)",
    )
    parser.add_argument(
        "--boundary-tolerance",
        type=_positive_finite_float,
        default=DEFAULT_BOUNDARY_TOLERANCE_SEC,
        help=f"Boundary matching tolerance in seconds (default: {DEFAULT_BOUNDARY_TOLERANCE_SEC})",
    )
    parser.add_argument(
        "--shift-tolerance",
        type=_positive_finite_float,
        default=DEFAULT_SHIFT_TOLERANCE_SEC,
        help=f"Montage shift-invariance max drift in seconds (default: {DEFAULT_SHIFT_TOLERANCE_SEC})",
    )
    parser.add_argument(
        "--demo-tolerance",
        type=_positive_finite_float,
        default=DEFAULT_DEMO_TOLERANCE_SEC,
        help=f"Demo anchor tolerance in seconds (default: {DEFAULT_DEMO_TOLERANCE_SEC})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning 0 on pass and 1 on acceptance failure."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    has_dataset = args.gt is not None or args.pred is not None
    if args.gt is not None and args.pred is None:
        parser.error("--pred is required when --gt is provided")
    if args.pred is not None and args.gt is None:
        parser.error("--gt is required when --pred is provided")
    if args.shifted_pred is not None and not has_dataset:
        parser.error("--shifted-pred requires both --gt and --pred")
    if not has_dataset and args.demo_timeline is None and args.demo_result_v1 is None:
        parser.error(
            "Provide at least one evaluation target: --gt/--pred, --demo-timeline, or --demo-result-v1"
        )

    dataset_report: DatasetAcceptanceReport | None = None
    demo_timeline_result: DemoRegressionResult | None = None
    demo_events_result: DemoRegressionResult | None = None

    if has_dataset:
        gt_timelines, _ = load_timelines_json(args.gt)
        pred_timelines, pred_meta = load_timelines_json(args.pred)
        shifted_timelines: list[VideoTimeline] | None = None
        if args.shifted_pred is not None:
            shifted_timelines, _ = load_timelines_json(args.shifted_pred)
        metadata = pred_meta
        if args.metadata is not None:
            metadata = RunMetadata.model_validate(_load_json(args.metadata))

        dataset_report = evaluate_dataset(
            gt_timelines,
            pred_timelines,
            shifted_predictions=shifted_timelines,
            boundary_tolerance_sec=args.boundary_tolerance,
            shift_tolerance_sec=args.shift_tolerance,
            metadata=metadata,
        )

    if args.demo_timeline is not None:
        demo_tl = load_single_timeline_json(args.demo_timeline)
        demo_timeline_result = evaluate_demo_timeline(
            demo_tl,
            tolerance_sec=args.demo_tolerance,
        )

    if args.demo_result_v1 is not None:
        demo_v1 = ScoringResultV1.model_validate(_load_json(args.demo_result_v1))
        demo_events_result = evaluate_demo_events_v1(
            demo_v1,
            tolerance_sec=args.demo_tolerance,
        )

    active_results: list[tuple[str, bool, Any]] = []
    if dataset_report is not None:
        active_results.append(("dataset", dataset_report.overallPassed, dataset_report))
    if demo_timeline_result is not None:
        active_results.append(
            ("demoTimeline", demo_timeline_result.passed, demo_timeline_result)
        )
    if demo_events_result is not None:
        active_results.append(
            ("demoEventsV1", demo_events_result.passed, demo_events_result)
        )

    overall_passed = all(passed for _, passed, _ in active_results)

    if args.format == "json":
        if len(active_results) == 1:
            payload = active_results[0][2].model_dump(mode="json")
        else:
            payload = {
                "overallPassed": overall_passed,
                **{key: model.model_dump(mode="json") for key, _, model in active_results},
            }
        rendered = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    else:
        sections: list[str] = []
        if dataset_report is not None:
            sections.append(format_acceptance_report_markdown(dataset_report).rstrip())
        if demo_timeline_result is not None:
            sections.append(format_demo_regression_markdown(demo_timeline_result).rstrip())
        if demo_events_result is not None:
            sections.append(format_demo_regression_markdown(demo_events_result).rstrip())
        rendered = "\n\n".join(sections) + "\n"

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)

    return 0 if overall_passed else 1
