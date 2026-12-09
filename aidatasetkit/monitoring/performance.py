"""Performance degradation once labels arrive (G2-MON-02).

The model's metric on newly labelled rows is computed with scikit-learn, with
the same definitions as the library's evaluation (binary precision/recall/f1
on the resolved positive class, macro averaging over the training classes
otherwise, ``zero_division=0``; ``rmse`` is the root of ``mean_squared_error``).
Its uncertainty is a percentile bootstrap interval over the labelled rows
(``scipy.stats.bootstrap`` with rows resampled in pairs, through
:func:`aidatasetkit.statistics.bootstrap_paired_interval`).

The decision rule is stated and narrow: the model is called **degraded only
when the whole interval is worse than the baseline**. An interval that contains
the baseline is "no change detected", however far the point estimate moved.
The baseline is a number (the caller's, or the headline of a library evidence
record: a holdout score first, else a cross-validation mean); its own
uncertainty is not modelled, which the guidance says.

Nothing is refitted: the check predicts with the fitted model and scores.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.exceptions import MonitoringError
from aidatasetkit.core.types import TaskType
from aidatasetkit.evaluation import DEFAULT_RANKING_METRIC, MetricDirection, metric_direction
from aidatasetkit.evidence.guidance import build_guidance
from aidatasetkit.lifecycle.manifest import evidence_summaries
from aidatasetkit.lifecycle.types import LoadedModel
from aidatasetkit.monitoring.models import fitted_training
from aidatasetkit.monitoring.types import PerformanceCheck
from aidatasetkit.statistics import bootstrap_paired_interval
from aidatasetkit.training import TrainingResult, overlap_caveat, require_held_out

__all__ = ["SUPPORTED_METRICS", "check_performance", "metric_function"]

#: Metrics the check can bootstrap, per task.
SUPPORTED_METRICS: dict[TaskType, tuple[str, ...]] = {
    TaskType.CLASSIFICATION: ("accuracy", "precision", "recall", "f1"),
    TaskType.REGRESSION: ("mae", "mse", "rmse", "r2"),
}


def check_performance(
    model: Any,
    frame: pd.DataFrame,
    *,
    target: str,
    baseline: Any = None,
    metric: str | None = None,
    confidence_level: float = 0.95,
    n_resamples: int = 1000,
    random_state: int = 0,
    min_rows: int = 30,
) -> PerformanceCheck:
    """Score a fitted model on newly labelled rows and compare with its baseline.

    Args:
        model: A fitted ``TrainingResult``, ``CalibratedModel`` or ``LoadedModel``.
        frame: Recent rows with the ``target`` column. Rows whose label has not
            arrived yet (missing target) are left out and counted. Read, never
            modified.
        target: The label column.
        baseline: A number; a library evidence record (``HoldoutSelectionResult``,
            ``CrossValidationResult``, or its manifest summary) measured with
            the same metric; or ``None`` to read it from a ``LoadedModel``'s
            manifest evidence.
        metric: One of :data:`SUPPORTED_METRICS` for the task; defaults to the
            library's ranking metric (``f1`` / ``rmse``).
        confidence_level: Of the bootstrap interval.
        n_resamples: Bootstrap resamples (each scores the metric once).
        random_state: Seed of the bootstrap.
        min_rows: Fewer labelled rows than this: ``decision="insufficient"``.

    Raises:
        MonitoringError: Unsupported metric, no usable baseline, or no target.
        HeldOutRowsError: Every labelled row is a training row.
    """
    training = fitted_training(model)
    metric = metric or DEFAULT_RANKING_METRIC.get(training.task_type, "")
    statistic = metric_function(training, metric)
    value, source = resolve_baseline(baseline, model, metric)
    labelled = _labelled(frame, target)
    seen = require_held_out(training, labelled, purpose="a performance check")
    truth, predicted = _pairs(training, labelled, target)
    current = float(statistic(truth, predicted))
    direction = metric_direction(metric)
    interval = None
    decision = "insufficient"
    if len(labelled) >= max(min_rows, 2):
        interval = bootstrap_paired_interval(
            (truth, predicted), statistic, confidence_level=confidence_level,
            n_resamples=n_resamples, random_state=random_state,
        )
        decision = _decide(interval.low, interval.high, value, direction)
    return PerformanceCheck(
        model_name=training.model_name, metric=metric, direction=direction.value,
        n_rows=int(len(labelled)), current=current, baseline=value, baseline_source=source,
        interval=interval, decision=decision, min_rows=min_rows, rows_also_in_training=seen,
        guidance=_guidance(training.model_name, metric, current, value, interval, decision,
                           len(frame) - len(labelled), seen, len(labelled), min_rows),
    )


def _decide(low: float, high: float, baseline: float, direction: MetricDirection) -> str:
    higher = direction is MetricDirection.HIGHER_IS_BETTER
    if (high < baseline) if higher else (low > baseline):
        return "degraded"
    if (low > baseline) if higher else (high < baseline):
        return "improved"
    return "no_change_detected"


def metric_function(training: TrainingResult, metric: str) -> Callable[[Any, Any], float]:
    """A scikit-learn scorer of (truth, prediction) with the evaluation module's settings.

    Raises:
        MonitoringError: If the metric is not supported for the model's task.
    """
    from sklearn import metrics as sk

    supported = SUPPORTED_METRICS.get(training.task_type, ())
    if metric not in supported:
        raise MonitoringError(
            f"metric={metric!r} is not supported for a {training.task_type.value} check; "
            f"choose one of {list(supported)}."
        )
    if training.task_type is TaskType.REGRESSION:
        return {
            "mae": sk.mean_absolute_error,
            "mse": sk.mean_squared_error,
            "rmse": lambda t, p: math.sqrt(sk.mean_squared_error(t, p)),
            "r2": sk.r2_score,
        }[metric]
    if metric == "accuracy":
        return sk.accuracy_score
    function = {"precision": sk.precision_score, "recall": sk.recall_score,
                "f1": sk.f1_score}[metric]
    encoding = training.target_encoding.encoding
    labels = list(range(len(encoding.classes)))
    positive = encoding.positive_label_encoded if encoding.positive_label_resolved else None
    if len(labels) == 2 and positive is not None:
        code = int(positive)
        return lambda t, p: function(t, p, pos_label=code, average="binary", zero_division=0.0)
    return lambda t, p: function(t, p, labels=labels, average="macro", zero_division=0.0)


def resolve_baseline(baseline: Any, model: Any, metric: str) -> tuple[float, str]:
    """The baseline value and where it came from.

    Raises:
        MonitoringError: When none is given and none can be read, or the record
            was measured with a different metric.
    """
    if isinstance(baseline, (int, float, np.number)) and not isinstance(baseline, bool):
        if not math.isfinite(float(baseline)):
            raise MonitoringError("baseline must be a finite number.")
        return float(baseline), "caller"
    if baseline is None:
        if not isinstance(model, LoadedModel):
            raise MonitoringError(
                "No baseline: pass baseline= (a number or the evidence record of the "
                "model's holdout or cross-validation), or a LoadedModel saved with evidence."
            )
        records: list[Mapping[str, Any]] = [dict(e) for e in model.manifest.evidence]
    elif isinstance(baseline, Mapping):
        records = [baseline]
    else:
        records = [dict(s) for s in evidence_summaries([baseline])]
    for record in records:
        if record.get("metric") != metric:
            continue
        for key in ("holdout_score", "mean"):
            value = record.get(key)
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                return float(value), f"{record.get('schema', 'evidence')}:{key}"
    raise MonitoringError(
        f"No {metric!r} baseline in the evidence given ({[r.get('metric') for r in records]}); "
        "pass a record measured with the same metric, or a number."
    )


def _labelled(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or target not in frame.columns:
        raise MonitoringError(
            f"The frame needs the target column {target!r}: a performance check compares "
            "predictions with the labels that have arrived."
        )
    labelled = frame.loc[frame[target].notna()]
    if not len(labelled):
        raise MonitoringError("No row of the frame has a label yet; nothing to score.")
    return labelled


def _pairs(training: TrainingResult, frame: pd.DataFrame, target: str) -> tuple[Any, Any]:
    predicted = np.asarray(training.predict(frame.drop(columns=[target])))
    if training.task_type is TaskType.REGRESSION:
        return np.asarray(frame[target], dtype="float64"), predicted.astype("float64")
    return np.asarray(training.target_encoding.transform(frame[target])), predicted


def _guidance(
    name: str, metric: str, current: float, baseline: float, interval: Any, decision: str,
    unlabelled: int, seen: int | None, rows: int, min_rows: int,
) -> Any:
    span = "" if interval is None else (
        f" ({interval.confidence_level:.0%} interval {interval.low:.3f} to {interval.high:.3f})"
    )
    meaning = {
        "degraded": "the whole interval is worse than the baseline: performance has dropped",
        "improved": "the whole interval is better than the baseline",
        "no_change_detected": "the interval contains the baseline: no change can be told "
        "apart from noise on these rows",
        "insufficient": f"fewer than {min_rows} labelled rows, so no interval was computed",
    }[decision]
    return build_guidance(
        f"{name} scores {metric} {current:.3f} on {rows} newly labelled rows{span} against "
        f"a baseline of {baseline:.3f}; {meaning}.",
        [
            "The baseline is treated as a fixed number; its own uncertainty (a holdout or "
            "cross-validation estimate) is not included, so a borderline call deserves care.",
            "Rows are assumed independent; rows from the same customer or day are not.",
            (f"{unlabelled} row(s) have no label yet and were left out; if labels arrive "
             "later for some kinds of rows first, the score is biased towards them."
             if unlabelled else None),
            overlap_caveat(seen, rows, purpose="the performance check"),
        ],
        [
            {"degraded": "Consider retraining with recent labelled rows: validate the new "
             "model with cross_validate and compare it with this one before replacing it. "
             "Nothing is retrained automatically.",
             "improved": "Keep the model; record this check as evidence.",
             "no_change_detected": "Keep monitoring; collect more labelled rows to narrow "
             "the interval.",
             "insufficient": f"Collect at least {min_rows} labelled rows before judging."}[decision],
            "Run detect_drift to see which inputs moved.",
        ],
    )
