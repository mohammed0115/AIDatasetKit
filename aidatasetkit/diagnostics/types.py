"""Result records of the diagnostics engine (calibration, thresholds, subgroups).

Every record is a frozen dataclass whose ``to_dict()`` is JSON-safe, states its
``schema``, carries no row of data and no fitted object, and holds a guidance
block. Fitted objects and row hashes travel in fields excluded from
``to_dict``, equality and ``repr``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from aidatasetkit.core.exceptions import DiagnosticsError
from aidatasetkit.core.types import TaskType, jsonable
from aidatasetkit.evidence.guidance import Guidance
from aidatasetkit.training import TrainingResult

__all__ = [
    "CALIBRATED_MODEL_SCHEMA",
    "CALIBRATION_SCHEMA",
    "SUBGROUP_SCHEMA",
    "THRESHOLD_EVALUATION_SCHEMA",
    "THRESHOLD_SELECTION_SCHEMA",
    "CalibratedModel",
    "CalibrationBin",
    "CalibrationReport",
    "Confusion",
    "CostMatrix",
    "SubgroupEvaluation",
    "SubgroupMetrics",
    "ThresholdEvaluation",
    "ThresholdSelection",
]

CALIBRATION_SCHEMA = "aidatasetkit.diagnostics.calibration/1"
CALIBRATED_MODEL_SCHEMA = "aidatasetkit.diagnostics.calibrated_model/1"
THRESHOLD_SELECTION_SCHEMA = "aidatasetkit.diagnostics.threshold_selection/1"
THRESHOLD_EVALUATION_SCHEMA = "aidatasetkit.diagnostics.threshold_evaluation/1"
SUBGROUP_SCHEMA = "aidatasetkit.diagnostics.subgroups/1"


@dataclass(frozen=True, slots=True)
class CalibrationBin:
    """One bin of a reliability curve: predicted vs observed rate of the positive class."""

    mean_predicted: float
    observed_rate: float
    count: int

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {
            "mean_predicted": float(self.mean_predicted),
            "observed_rate": float(self.observed_rate),
            "count": int(self.count),
        }


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    """How far predicted probabilities are from observed frequencies, on held-out rows.

    Attributes:
        model_name: The model (or ``"scores"`` for raw arrays).
        positive_label: The class whose probability is assessed.
        n_rows: Rows assessed.
        prevalence: Share of positive rows.
        n_bins: Bins requested.
        strategy: ``"uniform"`` or ``"quantile"`` bins.
        bins: Non-empty bins (``sklearn.calibration.calibration_curve``).
        brier_score: ``sklearn.metrics.brier_score_loss`` (lower is better).
        brier_reference: The Brier score of always predicting the prevalence.
        expected_calibration_error: Count-weighted mean ``|observed - predicted|``
            over the bins (ECE).
        max_calibration_error: The largest bin gap.
        rows_also_in_training: Rows equal to a training row (``None`` if unknown).
        guidance: Summary, caveats, next steps.
        brier_skill_score: ``1 - brier_score / brier_reference``: above 0 the
            probabilities beat always predicting the base rate, at or below 0
            they do not (D-116). ``None`` when the reference is 0 (one class).
        well_calibrated_ece: The ECE reading threshold used for these rows:
            ``WELL_CALIBRATED_ECE`` capped at a quarter of the rarer class's
            share, so a 0.1% prevalence is not judged on a two-point rule.
    """

    model_name: str
    positive_label: Any
    n_rows: int
    prevalence: float
    n_bins: int
    strategy: str
    bins: tuple[CalibrationBin, ...]
    brier_score: float
    brier_reference: float
    expected_calibration_error: float
    max_calibration_error: float
    rows_also_in_training: int | None
    guidance: Guidance
    brier_skill_score: float | None = None
    well_calibrated_ece: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key."""
        return {
            "brier_skill_score": self.brier_skill_score,
            "well_calibrated_ece": self.well_calibrated_ece,
            "schema": CALIBRATION_SCHEMA,
            "model_name": self.model_name,
            "positive_label": jsonable(self.positive_label),
            "n_rows": self.n_rows,
            "prevalence": float(self.prevalence),
            "n_bins": self.n_bins,
            "strategy": self.strategy,
            "bins": [b.to_dict() for b in self.bins],
            "brier_score": float(self.brier_score),
            "brier_reference": float(self.brier_reference),
            "expected_calibration_error": float(self.expected_calibration_error),
            "max_calibration_error": float(self.max_calibration_error),
            "rows_also_in_training": self.rows_also_in_training,
            "guidance": self.guidance.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class CalibratedModel:
    """A classifier whose probabilities were calibrated on its training rows only.

    ``training`` is a :class:`~aidatasetkit.training.TrainingResult` whose
    estimator is the fitted ``sklearn.calibration.CalibratedClassifierCV``; use
    it wherever a fitted model is accepted. ``uncalibrated`` is the same model
    without calibration, fitted on the same rows, for comparison. Neither is
    serialised.
    """

    model_name: str
    method: str
    cv: int
    train_rows: int
    positive_label: Any
    guidance: Guidance
    training: TrainingResult = field(repr=False, compare=False)
    uncalibrated: TrainingResult = field(repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key; no fitted object."""
        return {
            "schema": CALIBRATED_MODEL_SCHEMA,
            "model_name": self.model_name,
            "method": self.method,
            "cv": self.cv,
            "train_rows": self.train_rows,
            "positive_label": jsonable(self.positive_label),
            "training": self.training.to_dict(),
            "guidance": self.guidance.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class CostMatrix:
    """What each outcome of a binary decision costs (a benefit is a negative cost).

    Errors must cost more than the correct decision on the same row
    (``false_positive > true_negative`` and ``false_negative > true_positive``);
    otherwise no threshold trades one against the other.
    """

    false_positive: float = 1.0
    false_negative: float = 1.0
    true_positive: float = 0.0
    true_negative: float = 0.0

    def __post_init__(self) -> None:
        for name in ("false_positive", "false_negative", "true_positive", "true_negative"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise DiagnosticsError(f"CostMatrix({name}={value!r}): need a finite number.")
        if self.false_positive <= self.true_negative or self.false_negative <= self.true_positive:
            raise DiagnosticsError(
                "CostMatrix: a false positive must cost more than a true negative, and a "
                "false negative more than a true positive; otherwise there is nothing to "
                "trade and no threshold is better than predicting one class."
            )

    @classmethod
    def coerce(cls, value: CostMatrix | Mapping[str, float] | None) -> CostMatrix:
        """Accept a :class:`CostMatrix`, a mapping of its field names, or ``None`` (1/1/0/0)."""
        if value is None:
            return cls()
        if isinstance(value, CostMatrix):
            return value
        if isinstance(value, Mapping):
            unknown = sorted(set(value) - {"false_positive", "false_negative",
                                            "true_positive", "true_negative"})
            if unknown:
                raise DiagnosticsError(
                    f"costs has unknown key(s) {unknown}; use false_positive, "
                    "false_negative, true_positive, true_negative."
                )
            return cls(**{str(k): v for k, v in value.items()})
        raise DiagnosticsError(f"costs={value!r}: pass a CostMatrix or a mapping.")

    @property
    def bayes_threshold(self) -> float:
        """The cost-optimal threshold for perfectly calibrated probabilities."""
        wrong_positive = self.false_positive - self.true_negative
        wrong_negative = self.false_negative - self.true_positive
        return wrong_positive / (wrong_positive + wrong_negative)

    def total(self, confusion: Confusion) -> float:
        """Total cost of a confusion matrix."""
        return float(
            self.true_positive * confusion.true_positive
            + self.false_positive * confusion.false_positive
            + self.false_negative * confusion.false_negative
            + self.true_negative * confusion.true_negative
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {
            "false_positive": float(self.false_positive),
            "false_negative": float(self.false_negative),
            "true_positive": float(self.true_positive),
            "true_negative": float(self.true_negative),
        }


@dataclass(frozen=True, slots=True)
class Confusion:
    """Counts of a binary decision."""

    true_positive: int
    false_positive: int
    false_negative: int
    true_negative: int

    @property
    def total(self) -> int:
        """All rows."""
        return self.true_positive + self.false_positive + self.false_negative + self.true_negative

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {
            "true_positive": int(self.true_positive),
            "false_positive": int(self.false_positive),
            "false_negative": int(self.false_negative),
            "true_negative": int(self.true_negative),
        }


@dataclass(frozen=True, slots=True)
class ThresholdSelection:
    """The probability threshold that minimised cost on validation rows.

    Apply it, unchanged, with :func:`~aidatasetkit.diagnostics.apply_threshold`.

    Attributes:
        threshold: Predict the positive class when its probability is >= this.
        costs: The cost matrix used.
        bayes_threshold: The optimum if the probabilities were perfectly calibrated.
        model_name: The model it was chosen for.
        plan_fingerprint: Identity of that model's preprocessing plan.
        positive_label: The positive class.
        n_rows: Validation rows.
        positives: Positive rows among them.
        confusion: Counts at the chosen threshold.
        total_cost: Cost at the chosen threshold.
        cost_per_row: ``total_cost / n_rows``.
        cost_at_half: Cost per row at the default threshold 0.5.
        candidates: Thresholds compared (every distinct score, from
            ``sklearn.metrics.roc_curve``).
        predicts_no_positive: The cheapest choice was to predict no positive.
        rows_also_in_training: Validation rows equal to a training row.
        guidance: Summary, caveats, next steps.
    """

    threshold: float
    costs: CostMatrix
    bayes_threshold: float
    model_name: str
    plan_fingerprint: str
    positive_label: Any
    n_rows: int
    positives: int
    confusion: Confusion
    total_cost: float
    cost_per_row: float
    cost_at_half: float
    candidates: int
    predicts_no_positive: bool
    rows_also_in_training: int | None
    guidance: Guidance
    validation_row_hashes: np.ndarray | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key."""
        return {
            "schema": THRESHOLD_SELECTION_SCHEMA,
            "threshold": float(self.threshold),
            "costs": self.costs.to_dict(),
            "bayes_threshold": float(self.bayes_threshold),
            "model_name": self.model_name,
            "plan_fingerprint": self.plan_fingerprint,
            "positive_label": jsonable(self.positive_label),
            "n_rows": self.n_rows,
            "positives": self.positives,
            "confusion": self.confusion.to_dict(),
            "total_cost": float(self.total_cost),
            "cost_per_row": float(self.cost_per_row),
            "cost_at_half": float(self.cost_at_half),
            "candidates": self.candidates,
            "predicts_no_positive": self.predicts_no_positive,
            "rows_also_in_training": self.rows_also_in_training,
            "guidance": self.guidance.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class ThresholdEvaluation:
    """A chosen threshold applied, unchanged, to holdout rows."""

    threshold: float
    costs: CostMatrix
    model_name: str
    n_rows: int
    confusion: Confusion
    total_cost: float
    cost_per_row: float
    validation_cost_per_row: float
    precision: float
    recall: float
    rows_also_in_validation: int | None
    rows_also_in_training: int | None
    guidance: Guidance

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key."""
        return {
            "schema": THRESHOLD_EVALUATION_SCHEMA,
            "threshold": float(self.threshold),
            "costs": self.costs.to_dict(),
            "model_name": self.model_name,
            "n_rows": self.n_rows,
            "confusion": self.confusion.to_dict(),
            "total_cost": float(self.total_cost),
            "cost_per_row": float(self.cost_per_row),
            "validation_cost_per_row": float(self.validation_cost_per_row),
            "precision": float(self.precision),
            "recall": float(self.recall),
            "rows_also_in_validation": self.rows_also_in_validation,
            "rows_also_in_training": self.rows_also_in_training,
            "guidance": self.guidance.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class SubgroupMetrics:
    """The model's metrics on the rows of one value of the grouping column.

    ``correct`` (classification) and ``sum_squared_error`` (regression) are
    additive: summed over the groups they give the overall figure.
    """

    value: Any
    n_rows: int
    metrics: dict[str, float | None]
    small: bool
    class_counts: dict[str, int] | None = None
    correct: int | None = None
    sum_squared_error: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {
            "value": jsonable(self.value),
            "n_rows": self.n_rows,
            "metrics": dict(self.metrics),
            "small": self.small,
            "class_counts": None if self.class_counts is None else dict(self.class_counts),
            "correct": self.correct,
            "sum_squared_error": self.sum_squared_error,
        }


@dataclass(frozen=True, slots=True)
class SubgroupEvaluation:
    """Metrics per value of one column, beside the overall metrics, on held-out rows.

    Attributes:
        column: The grouping column, as given by the caller.
        task_type: The task.
        model_name: The model.
        primary_metric: The metric the gap is read on (f1 or rmse).
        overall: The same metrics on all rows together.
        groups: One entry per value, largest first; missing values form the
            group ``"(missing)"``.
        n_rows: All rows (equals the sum of the groups' rows).
        min_group_rows: Groups smaller than this are flagged ``small``.
        largest_gap: Best minus worst primary metric among groups that are not
            small (``None`` with fewer than two such groups).
        rows_also_in_training: Rows equal to a training row.
        guidance: Summary, caveats, next steps.
    """

    column: str
    task_type: TaskType
    model_name: str
    primary_metric: str
    overall: SubgroupMetrics
    groups: tuple[SubgroupMetrics, ...]
    n_rows: int
    min_group_rows: int
    largest_gap: float | None
    rows_also_in_training: int | None
    guidance: Guidance

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key."""
        return {
            "schema": SUBGROUP_SCHEMA,
            "column": self.column,
            "task_type": self.task_type.value,
            "model_name": self.model_name,
            "primary_metric": self.primary_metric,
            "overall": self.overall.to_dict(),
            "groups": [g.to_dict() for g in self.groups],
            "n_rows": self.n_rows,
            "min_group_rows": self.min_group_rows,
            "largest_gap": self.largest_gap,
            "rows_also_in_training": self.rows_also_in_training,
            "guidance": self.guidance.to_dict(),
        }
