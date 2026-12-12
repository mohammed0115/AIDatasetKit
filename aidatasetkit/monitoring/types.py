"""Result records of the monitoring engine: per-feature drift, prediction drift,
performance checks and the drift report.

Every record is a frozen dataclass whose ``to_dict()`` is JSON-safe, states its
``schema`` (or is part of one that does), carries no row of data and holds or
belongs to a record with a guidance block. Thresholds travel with their
provenance, so a reader can see which numbers are statistics and which are
rules of thumb.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from aidatasetkit.core.types import jsonable
from aidatasetkit.evidence.guidance import Guidance

__all__ = [
    "DRIFT_REPORT_SCHEMA",
    "LEVELS",
    "PERFORMANCE_CHECK_SCHEMA",
    "PREDICTION_DRIFT_SCHEMA",
    "RECOMMENDATIONS",
    "SEVERITIES",
    "DriftReport",
    "DriftThreshold",
    "FeatureDrift",
    "PerformanceCheck",
    "PredictionDrift",
]

DRIFT_REPORT_SCHEMA = "aidatasetkit.monitoring.drift_report/1"
PREDICTION_DRIFT_SCHEMA = "aidatasetkit.monitoring.prediction_drift/1"
PERFORMANCE_CHECK_SCHEMA = "aidatasetkit.monitoring.performance_check/1"

#: Per-feature levels, weakest first. ``unknown`` = not enough rows to decide.
LEVELS: tuple[str, ...] = ("none", "unknown", "minor", "moderate", "major")

#: Report severities, weakest first.
SEVERITIES: tuple[str, ...] = ("none", "low", "medium", "high")

#: What the report may recommend. None of them is carried out by the library.
RECOMMENDATIONS: tuple[str, ...] = (
    "none", "investigate", "collect labels", "consider retraining",
)


@dataclass(frozen=True, slots=True)
class DriftThreshold:
    """A number a decision is compared with, and where it comes from.

    ``kind`` is ``"statistical"`` (a significance level), ``"rule of thumb"``
    (a convention from practice, not a test) or ``"guard"`` (a minimum the
    library needs before it computes anything).
    """

    name: str
    value: float
    kind: str
    source: str

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {"name": self.name, "value": self.value, "kind": self.kind,
                "source": self.source}


@dataclass(frozen=True, slots=True)
class FeatureDrift:
    """How one column (or one prediction output) moved between reference and current rows.

    Attributes:
        name: The column, as text.
        kind: ``"numeric"`` or ``"categorical"`` (``"datetime"``/``"other"`` when skipped).
        status: ``"tested"`` (distributions compared), ``"profile_only"`` (only
            a saved profile was available: ranges, categories, missing values),
            ``"insufficient"`` (fewer rows than the guard), ``"type_changed"``
            or ``"skipped"`` (with ``reason``).
        reason: Why the column was not tested, or ``None``.
        reference_rows, current_rows: Non-missing values compared.
        test: ``"ks_2samp"`` or ``"chi2_contingency"`` (SciPy), or ``None``.
        statistic, p_value: The test's statistic and raw p-value.
        adjusted_p_value: Benjamini-Hochberg adjusted p-value across every
            test of the same report (``scipy.stats.false_discovery_control``).
        psi: Population stability index on reference-quantile bins (numeric)
            or categories (categorical).
        wasserstein: ``scipy.stats.wasserstein_distance`` (numeric only), and
            ``wasserstein_scaled`` = that distance over the reference standard
            deviation.
        jensen_shannon: ``scipy.spatial.distance.jensenshannon`` (base 2, 0..1)
            of the same binned proportions as the PSI.
        reference_missing_rate, current_missing_rate: Share of missing values.
        missing_shift: The missing share changed by at least the threshold.
        new_categories: Distinct current values never seen in the reference
            (count only; the values are not copied into the report).
        new_category_share: Share of current values that are such categories.
        out_of_range_share: Share of current numeric values outside the
            reference minimum/maximum (profile-only references).
        low_expected_counts: Cells of the chi-square table with an expected
            count under 5 (Cochran's rule; the p-value is approximate then).
        level: ``"none"``, ``"unknown"``, ``"minor"``, ``"moderate"`` or ``"major"``.
    """

    name: str
    kind: str
    status: str
    level: str
    reason: str | None = None
    reference_rows: int | None = None
    current_rows: int | None = None
    test: str | None = None
    statistic: float | None = None
    p_value: float | None = None
    adjusted_p_value: float | None = None
    psi: float | None = None
    wasserstein: float | None = None
    wasserstein_scaled: float | None = None
    jensen_shannon: float | None = None
    reference_missing_rate: float | None = None
    current_missing_rate: float | None = None
    missing_shift: bool = False
    new_categories: int | None = None
    new_category_share: float | None = None
    out_of_range_share: float | None = None
    low_expected_counts: int | None = None

    @property
    def drifted(self) -> bool:
        """Whether the level is ``moderate`` or ``major``."""
        return self.level in ("moderate", "major")

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return jsonable({
            "name": self.name,
            "kind": self.kind,
            "status": self.status,
            "level": self.level,
            "drifted": self.drifted,
            "reason": self.reason,
            "reference_rows": self.reference_rows,
            "current_rows": self.current_rows,
            "test": self.test,
            "statistic": self.statistic,
            "p_value": self.p_value,
            "adjusted_p_value": self.adjusted_p_value,
            "psi": self.psi,
            "wasserstein": self.wasserstein,
            "wasserstein_scaled": self.wasserstein_scaled,
            "jensen_shannon": self.jensen_shannon,
            "reference_missing_rate": self.reference_missing_rate,
            "current_missing_rate": self.current_missing_rate,
            "missing_shift": self.missing_shift,
            "new_categories": self.new_categories,
            "new_category_share": self.new_category_share,
            "out_of_range_share": self.out_of_range_share,
            "low_expected_counts": self.low_expected_counts,
        })


@dataclass(frozen=True, slots=True)
class PredictionDrift:
    """How a model's outputs moved between reference rows and current rows (G2-MON-02).

    Attributes:
        model_name: The model whose outputs were compared.
        task_type: ``"classification"`` or ``"regression"``.
        reference_rows, current_rows: Rows predicted.
        outputs: One :class:`FeatureDrift` per output compared: the predicted
            labels (``"predicted_label"``), the positive-class probability of
            a binary classifier (``"probability_<label>"``), or the predicted
            value of a regressor (``"predicted_value"``).
        guidance: What it means and what to do.
    """

    model_name: str
    task_type: str
    reference_rows: int
    current_rows: int
    outputs: tuple[FeatureDrift, ...]
    guidance: Guidance

    @property
    def drifted(self) -> bool:
        """Whether any output drifted (level ``moderate`` or ``major``)."""
        return any(o.drifted for o in self.outputs)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key; no prediction values."""
        return {
            "schema": PREDICTION_DRIFT_SCHEMA,
            "model_name": self.model_name,
            "task_type": self.task_type,
            "reference_rows": self.reference_rows,
            "current_rows": self.current_rows,
            "drifted": self.drifted,
            "outputs": [o.to_dict() for o in self.outputs],
            "guidance": self.guidance.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class PerformanceCheck:
    """A model's metric on newly labelled rows against its baseline (G2-MON-02).

    Attributes:
        model_name: The model checked.
        metric: The metric compared (same definition as the library's evaluation).
        direction: ``"higher_is_better"`` or ``"lower_is_better"``.
        n_rows: Labelled rows scored.
        current: The metric on those rows.
        baseline: The value it is compared with.
        baseline_source: Where the baseline came from (``"caller"`` or an
            evidence schema).
        interval: Percentile bootstrap interval of the current metric
            (``scipy.stats.bootstrap``, rows resampled), or ``None`` when too
            few rows.
        decision: ``"degraded"`` (the whole interval is worse than the
            baseline), ``"improved"`` (the whole interval is better),
            ``"no_change_detected"`` (the interval contains the baseline) or
            ``"insufficient"`` (fewer rows than ``min_rows``).
        rows_also_in_training: Rows that are exact copies of training rows,
            or ``None`` when that cannot be told (a reloaded model).
        guidance: What it means and what to do.
    """

    model_name: str
    metric: str
    direction: str
    n_rows: int
    current: float | None
    baseline: float
    baseline_source: str
    interval: Any
    decision: str
    min_rows: int
    rows_also_in_training: int | None
    guidance: Guidance

    @property
    def degraded(self) -> bool:
        """True only when the interval lies entirely on the worse side of the baseline."""
        return self.decision == "degraded"

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key."""
        return jsonable({
            "schema": PERFORMANCE_CHECK_SCHEMA,
            "model_name": self.model_name,
            "metric": self.metric,
            "direction": self.direction,
            "n_rows": self.n_rows,
            "current": self.current,
            "baseline": self.baseline,
            "baseline_source": self.baseline_source,
            "interval": None if self.interval is None else self.interval.to_dict(),
            "decision": self.decision,
            "degraded": self.degraded,
            "min_rows": self.min_rows,
            "rows_also_in_training": self.rows_also_in_training,
            "guidance": self.guidance.to_dict(),
        })


@dataclass(frozen=True, slots=True)
class DriftReport:
    """Drift between reference and current rows, with a recommendation (G2-MON-01/03).

    The report recommends; it never acts. No function of the monitoring
    engine fits, refits or replaces a model.

    Attributes:
        reference_source: ``"frame"`` (distributions compared),
            ``"training_profile"`` (a fitted model's recorded input profile) or
            ``"model_signature"`` (a saved model's manifest).
        reference_rows: Reference rows (the training row count for a profile;
            ``None`` for a bare signature).
        current_rows: Current rows.
        features: One :class:`FeatureDrift` per compared column, in column order.
        missing_columns: Reference columns absent from the current rows.
        extra_columns: Current columns the reference does not have (not compared).
        correction: The multiple-testing correction applied to the p-values.
        thresholds: Every threshold used, with its kind and source.
        severity: ``"none"``, ``"low"``, ``"medium"`` or ``"high"``.
        top_features: The most drifted columns, strongest first.
        recommendation: One of :data:`RECOMMENDATIONS`.
        recommendation_detail: The recommendation in a sentence.
        prediction: Prediction drift folded into the report, or ``None``.
        performance: A performance check folded into the report, or ``None``.
        guidance: What it means and what to do.
        median_psi: Median PSI over the columns that have one (``None`` without
            reference rows); the severity reads it, not the largest PSI (D-133).
        share_psi_major: Share of those columns with a PSI of at least
            ``psi_major``.
        psi_weighting: ``"importance"`` when the median and share were weighted
            by the caller's feature importances, else ``"equal"`` (Gate 8, W12).
        major_share: The share of columns over ``psi_major`` that makes the
            severity high (default 0.5).
    """

    reference_source: str
    reference_rows: int | None
    current_rows: int
    features: tuple[FeatureDrift, ...]
    missing_columns: tuple[str, ...]
    extra_columns: tuple[str, ...]
    correction: str
    thresholds: tuple[DriftThreshold, ...]
    severity: str
    top_features: tuple[str, ...]
    recommendation: str
    recommendation_detail: str
    prediction: PredictionDrift | None
    performance: PerformanceCheck | None
    guidance: Guidance
    median_psi: float | None = None
    share_psi_major: float | None = None
    psi_weighting: str = "equal"
    major_share: float = 0.5

    @property
    def drifted_features(self) -> tuple[str, ...]:
        """Columns whose level is ``moderate`` or ``major``, in column order."""
        return tuple(f.name for f in self.features if f.drifted)

    def feature(self, name: str) -> FeatureDrift:
        """The entry for ``name``."""
        for entry in self.features:
            if entry.name == name:
                return entry
        raise KeyError(name)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key; no row values."""
        return {
            "schema": DRIFT_REPORT_SCHEMA,
            "reference_source": self.reference_source,
            "reference_rows": self.reference_rows,
            "current_rows": self.current_rows,
            "severity": self.severity,
            **({"median_psi": self.median_psi, "share_psi_major": self.share_psi_major}
               if self.median_psi is not None else {}),
            # Non-default settings only, so earlier reports keep their shape.
            **({"psi_weighting": self.psi_weighting}
               if self.psi_weighting != "equal" else {}),
            **({"major_share": self.major_share} if self.major_share != 0.5 else {}),
            "recommendation": self.recommendation,
            "recommendation_detail": self.recommendation_detail,
            "top_features": list(self.top_features),
            "drifted_features": list(self.drifted_features),
            "missing_columns": list(self.missing_columns),
            "extra_columns": list(self.extra_columns),
            "correction": self.correction,
            "thresholds": [t.to_dict() for t in self.thresholds],
            "features": [f.to_dict() for f in self.features],
            "prediction": None if self.prediction is None else self.prediction.to_dict(),
            "performance": None if self.performance is None else self.performance.to_dict(),
            "guidance": self.guidance.to_dict(),
        }
