"""The drift report: per-column findings, severity, top columns and a recommendation (G2-MON-03).

:func:`detect_drift` compares current rows with a reference (rows, or a
fitted/saved model's input profile) and may fold in a
:class:`~aidatasetkit.monitoring.PredictionDrift` and a
:class:`~aidatasetkit.monitoring.PerformanceCheck` the caller already ran.

Severity and recommendation are stated rules over the findings (see
:func:`severity_of` and :func:`recommend`):

* ``high`` -- performance degraded; or, against reference rows, the *median*
  column PSI is at least ``psi_major`` (0.25) or at least half the compared
  columns are over it; or a column at level ``major`` together with
  prediction drift. Without PSI values (a profile-only reference), a column at
  level ``major`` is enough, as before;
* ``medium`` -- the median PSI is at least ``psi_moderate`` (0.10), a column at
  level ``moderate`` or ``major``, prediction drift, or a column the model
  needs missing from the current rows;
* ``low`` -- only ``minor`` or ``unknown`` findings;
* ``none`` -- nothing found.

The PSI bands are the standard credit-scoring convention (< 0.10 none,
0.10-0.25 moderate, > 0.25 major; Siddiqi 2006, REF-25; Yurdakul & Naranjo
2020, REF-37). They are applied to the median and to the share of columns over
0.25 rather than to the largest single PSI, so one composition column (the set
of reporting cities) or ordinary seasonality in a few columns is a moderate
shift, while a shift of most columns is a major one (09-Q5, D-133).

The recommendation is one of ``"none"``, ``"investigate"``, ``"collect
labels"`` and ``"consider retraining"``. Labels are asked for when the
severity is high or the model's outputs moved; a moderate input shift alone
is investigated. It is advice: **no code path in this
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

__all__ = ["detect_drift", "psi_summary", "recommend", "severity_of"]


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
    severity = severity_of(features, missing, prediction, performance, thresholds=overrides)
    top = _top(features, top_n)
    median_psi, share_psi_major = psi_summary(features, overrides)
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
        median_psi=median_psi, share_psi_major=share_psi_major,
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


def _psi_band(name: str, overrides: Mapping[str, float] | None) -> float:
    default = next(t.value for t in THRESHOLDS if t.name == name)
    return float((overrides or {}).get(name, default))


def psi_summary(
    features: tuple[FeatureDrift, ...], thresholds: Mapping[str, float] | None = None
) -> tuple[float | None, float | None]:
    """``(median PSI, share of columns with PSI >= psi_major)`` over the columns
    that have a PSI, or ``(None, None)`` when none has one (D-133)."""
    values = sorted(float(f.psi) for f in features if f.psi is not None)
    if not values:
        return None, None
    middle = len(values) // 2
    median = values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2
    major = _psi_band("psi_major", thresholds)
    return median, sum(v >= major for v in values) / len(values)


def severity_of(
    features: tuple[FeatureDrift, ...],
    missing: tuple[str, ...],
    prediction: PredictionDrift | None,
    performance: PerformanceCheck | None,
    *,
    thresholds: Mapping[str, float] | None = None,
) -> str:
    """The report severity from the findings, by the rules in the module docs."""
    levels = {f.level for f in features}
    moved = prediction is not None and prediction.drifted
    if performance is not None and performance.degraded:
        return "high"
    median, share = psi_summary(features, thresholds)
    if median is None:
        if "major" in levels:
            return "high"
    elif (
        median >= _psi_band("psi_major", thresholds)
        or (share is not None and share >= 0.5)
        or ("major" in levels and moved)
    ):
        return "high"
    calibrated_moderate = median is not None and median >= _psi_band("psi_moderate", thresholds)
    if levels & {"moderate", "major"} or calibrated_moderate or missing or moved:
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
    moved = prediction is not None and prediction.drifted
    if (severity == "high" or (severity == "medium" and moved)) and performance is None:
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
