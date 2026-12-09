"""The drift report: per-column findings, severity, top columns and a recommendation (G2-MON-03).

:func:`detect_drift` compares current rows with a reference (rows, or a
fitted/saved model's input profile) and may fold in a
:class:`~aidatasetkit.monitoring.PredictionDrift` and a
:class:`~aidatasetkit.monitoring.PerformanceCheck` the caller already ran.

Severity and recommendation are stated rules over the findings (see
:func:`severity_of` and :func:`recommend`):

* ``high`` -- performance degraded, or a column at level ``major``;
* ``medium`` -- a column at level ``moderate``, prediction drift, or a column
  the model needs missing from the current rows;
* ``low`` -- only ``minor`` or ``unknown`` findings;
* ``none`` -- nothing found.

The recommendation is one of ``"none"``, ``"investigate"``, ``"collect
labels"`` and ``"consider retraining"``. It is advice: **no code path in this
package fits, refits or replaces a model**, and a test instruments the
training entry points to prove it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import pandas as pd

from aidatasetkit.core.exceptions import MonitoringError
from aidatasetkit.evidence.guidance import build_guidance
from aidatasetkit.monitoring.drift import (
    DEFAULT_MAX_CATEGORIES,
    compare_columns,
    compare_with_profile,
    reference_profile,
)
from aidatasetkit.monitoring.measures import DEFAULT_BINS, THRESHOLDS
from aidatasetkit.monitoring.types import (
    LEVELS,
    DriftReport,
    DriftThreshold,
    FeatureDrift,
    PerformanceCheck,
    PredictionDrift,
)

__all__ = ["detect_drift", "recommend", "severity_of"]


def detect_drift(
    reference: Any,
    current: pd.DataFrame,
    *,
    columns: Iterable[Any] | None = None,
    exclude: Iterable[Any] = (),
    bins: int = DEFAULT_BINS,
    max_categories: int = DEFAULT_MAX_CATEGORIES,
    thresholds: Mapping[str, float] | None = None,
    prediction: PredictionDrift | None = None,
    performance: PerformanceCheck | None = None,
    top_n: int = 5,
) -> DriftReport:
    """Compare current rows with a reference and recommend what to do; never retrains.

    Args:
        reference: The reference rows (a DataFrame, typically training or
            validation rows), or, when only the model is available, a fitted
            ``TrainingResult``/``CalibratedModel``, a ``LoadedModel`` or a
            ``ModelSignature`` (profile checks only; see the module docs of
            :mod:`aidatasetkit.monitoring.drift`).
        current: Recent rows. Read, never modified.
        columns: Columns to compare (frame reference only). Defaults to every
            column the two frames share, minus ``exclude``.
        exclude: Columns never compared (target, identifiers, timestamps).
        bins: Reference-quantile bins for a numeric column's PSI.
        max_categories: Categorical reference columns with more distinct
            values are skipped (identifier-like).
        thresholds: Overrides of :data:`~aidatasetkit.monitoring.THRESHOLDS` by name.
        prediction: A :func:`prediction_drift` result to fold into the report.
        performance: A :func:`check_performance` result to fold into the report.
        top_n: How many columns ``top_features`` lists at most.

    Returns:
        A :class:`~aidatasetkit.monitoring.DriftReport`.

    Raises:
        MonitoringError: For an empty current frame, no shared column, an
            unknown threshold name or a reference the engine cannot read.
    """
    overrides = _overrides(thresholds)
    if not isinstance(current, pd.DataFrame) or not len(current):
        raise MonitoringError("The current frame has no rows to compare.")
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 2:
        raise MonitoringError(f"bins={bins!r}: need a whole number >= 2.")
    skip = {str(c) for c in exclude}
    ref_rows: int | None
    if isinstance(reference, pd.DataFrame):
        source, ref_rows = "frame", int(len(reference))
        features, missing, extra = _frame_findings(
            reference, current, columns, skip, bins, max_categories, overrides
        )
    else:
        source, ref_rows, profile = reference_profile(reference)
        profile = tuple(p for p in profile if p.name not in skip)
        features, missing = compare_with_profile(profile, current, thresholds=overrides)
        known = {p.name for p in profile} | skip
        extra = tuple(str(c) for c in current.columns if str(c) not in known)
    severity = severity_of(features, missing, prediction, performance)
    top = _top(features, top_n)
    action, detail = recommend(severity, top, missing, prediction, performance)
    return DriftReport(
        reference_source=source, reference_rows=ref_rows, current_rows=int(len(current)),
        features=features, missing_columns=missing, extra_columns=extra,
        correction="benjamini-hochberg (scipy.stats.false_discovery_control)",
        thresholds=_used(overrides), severity=severity, top_features=top,
        recommendation=action, recommendation_detail=detail,
        prediction=prediction, performance=performance,
        guidance=_guidance(source, features, missing, severity, top, detail, prediction,
                           performance),
    )


def _overrides(thresholds: Mapping[str, float] | None) -> dict[str, float]:
    known = {t.name for t in THRESHOLDS}
    overrides = dict(thresholds or {})
    unknown = sorted(set(overrides) - known)
    if unknown:
        raise MonitoringError(f"Unknown threshold(s) {unknown}; known: {sorted(known)}.")
    return {k: float(v) for k, v in overrides.items()}


def _used(overrides: dict[str, float]) -> tuple[DriftThreshold, ...]:
    return tuple(
        DriftThreshold(t.name, overrides[t.name], t.kind, "caller override; default "
                       f"{t.value:g}: {t.source}") if t.name in overrides else t
        for t in THRESHOLDS
    )


def _frame_findings(
    reference: pd.DataFrame, current: pd.DataFrame, columns: Iterable[Any] | None,
    skip: set[str], bins: int, max_categories: int, overrides: dict[str, float],
) -> tuple[tuple[FeatureDrift, ...], tuple[str, ...], tuple[str, ...]]:
    if not len(reference):
        raise MonitoringError("The reference frame has no rows to compare with.")
    cur_names = {str(c) for c in current.columns}
    if columns is None:
        wanted = [c for c in reference.columns if str(c) not in skip]
    else:
        wanted = list(columns)
        unknown = [c for c in wanted if c not in reference.columns]
        if unknown:
            raise MonitoringError(f"columns {unknown} are not columns of the reference frame.")
    shared = [c for c in wanted if str(c) in cur_names]
    missing = tuple(str(c) for c in wanted if str(c) not in cur_names)
    ref_names = {str(c) for c in reference.columns}
    extra = tuple(str(c) for c in current.columns if str(c) not in ref_names | skip)
    if not shared:
        raise MonitoringError("The reference and current frames share no column to compare.")
    by_text = {str(c): c for c in current.columns}
    aligned = current[[by_text[str(c)] for c in shared]].set_axis(shared, axis=1)
    features = compare_columns(reference, aligned, shared, bins=bins,
                               max_categories=max_categories, thresholds=overrides)
    return features, missing, extra


def severity_of(
    features: tuple[FeatureDrift, ...],
    missing: tuple[str, ...],
    prediction: PredictionDrift | None,
    performance: PerformanceCheck | None,
) -> str:
    """The report severity from the findings, by the rules in the module docs."""
    levels = {f.level for f in features}
    if (performance is not None and performance.degraded) or "major" in levels:
        return "high"
    if "moderate" in levels or missing or (prediction is not None and prediction.drifted):
        return "medium"
    if levels & {"minor", "unknown"}:
        return "low"
    return "none"


def _top(features: tuple[FeatureDrift, ...], top_n: int) -> tuple[str, ...]:
    ranked = sorted(
        (f for f in features if f.level not in ("none", "unknown")),
        key=lambda f: (LEVELS.index(f.level), f.psi or 0.0,
                       max(f.out_of_range_share or 0.0, f.new_category_share or 0.0)),
        reverse=True,
    )
    return tuple(f.name for f in ranked[:max(top_n, 0)])


def recommend(
    severity: str,
    top: tuple[str, ...],
    missing: tuple[str, ...],
    prediction: PredictionDrift | None,
    performance: PerformanceCheck | None,
) -> tuple[str, str]:
    """``(recommendation, sentence)``; advice only, never an action taken."""
    focus = f" (start with {list(top)})" if top else ""
    if performance is not None and performance.degraded:
        return "consider retraining", (
            f"Consider retraining with recently labelled rows{focus}: {performance.metric} "
            "is worse than its baseline beyond the bootstrap interval. Validate the new "
            "model with cross_validate and compare it with the current one before "
            "replacing it; the library does not retrain on its own."
        )
    if missing:
        return "investigate", (
            f"Investigate the data pipeline: column(s) {list(missing)} are missing from the "
            "current rows."
        )
    if severity in ("high", "medium") and performance is None:
        return "collect labels", (
            f"Inputs or outputs moved{focus}. Collect labels for a sample of current rows "
            "and run check_performance: drift alone does not show the model got worse."
        )
    if severity != "none":
        holds = " while performance holds" if performance is not None else ""
        return "investigate", (
            f"Investigate the shift{focus}{holds}: check whether it is a real change in the "
            "population or a data problem (units, encoding, a new source)."
        )
    if prediction is not None or performance is not None:
        return "none", "No action needed now; keep monitoring each new batch."
    return "none", "No material drift found; keep monitoring each new batch."


def _guidance(
    source: str,
    features: tuple[FeatureDrift, ...],
    missing: tuple[str, ...],
    severity: str,
    top: tuple[str, ...],
    detail: str,
    prediction: PredictionDrift | None,
    performance: PerformanceCheck | None,
) -> Any:
    tested = sum(f.status in ("tested", "profile_only") for f in features)
    drifted = [f.name for f in features if f.drifted]
    summary = (
        f"Severity {severity}: {len(drifted)} of {tested} compared column(s) drifted "
        f"(moderate or major){f', strongest {list(top)}' if top else ''}. {detail}"
    )
    insufficient = [f.name for f in features if f.status == "insufficient"]
    skipped = [f"{f.name} ({f.reason})" for f in features if f.status == "skipped"]
    low_expected = [f.name for f in features if f.low_expected_counts]
    return build_guidance(summary, [
        "Profile-only reference: ranges, listed categories and missing values were "
        "checked; distribution shifts inside the training range cannot be seen without "
        "reference rows." if source != "frame" else None,
        "p-values are adjusted for the number of columns tested (Benjamini-Hochberg); "
        "with many rows even a tiny shift is significant, so a level also needs a PSI of "
        "at least the stated rule of thumb." if source == "frame" else None,
        "PSI levels (0.10 / 0.25) are a credit-scoring rule of thumb, not a statistical "
        "test." if source == "frame" else None,
        f"Too few rows to judge {insufficient}." if insufficient else None,
        f"Not compared: {skipped[:5]}." if skipped else None,
        (f"Chi-square p-values are approximate for {low_expected} (expected counts under 5)."
         if low_expected else None),
        f"Columns missing from the current rows: {list(missing)}." if missing else None,
        "Drift is measured, not explained: a shift can be a real change or a data error.",
    ], [
        detail,
        None if prediction is not None else "Run prediction_drift to see whether the model's "
        "outputs moved too.",
        None if performance is not None else "When labels arrive, run check_performance.",
    ])
