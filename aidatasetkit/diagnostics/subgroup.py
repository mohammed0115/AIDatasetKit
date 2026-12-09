"""Model metrics per value of one column, on held-out rows (G2-EVA-01).

Each group's metrics come from the training layer's ``ModelTrainer.evaluate``
-- the same metric policy as every other evaluation -- applied to that group's
rows. Additive counts (rows, correct predictions, squared error) are reported
per group so that they visibly sum to the overall figures.

The groups are the values of the column the caller names, as they are. Nothing
is inferred: no attribute of a person is guessed from other columns, and a
column with many distinct values is refused rather than binned behind the
caller's back.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.exceptions import DiagnosticsError
from aidatasetkit.core.types import TaskType, jsonable
from aidatasetkit.diagnostics.types import SubgroupEvaluation, SubgroupMetrics
from aidatasetkit.evaluation import DEFAULT_RANKING_METRIC, MetricDirection, metric_direction
from aidatasetkit.evidence.guidance import build_guidance
from aidatasetkit.training import ModelTrainer, TrainingResult, overlap_caveat, require_held_out

__all__ = ["MISSING_GROUP", "evaluate_subgroups"]

#: The group of rows whose grouping value is missing.
MISSING_GROUP = "(missing)"


def evaluate_subgroups(
    result: TrainingResult,
    frame: pd.DataFrame,
    *,
    target: str,
    by: str,
    min_group_rows: int = 30,
    max_groups: int = 20,
) -> SubgroupEvaluation:
    """Metrics of a fitted model for each value of ``by``, beside the overall metrics.

    Args:
        result: A fitted model.
        frame: Held-out rows with the target and the ``by`` column. Read, never
            modified. ``by`` may be a model feature or any other column.
        target: The label column.
        by: The column whose values define the groups, used exactly as given.
        min_group_rows: Groups with fewer rows are flagged ``small`` and left out
            of the gap.
        max_groups: More distinct values than this is refused (bin the column first).

    Returns:
        A :class:`~aidatasetkit.diagnostics.types.SubgroupEvaluation`.

    Raises:
        HeldOutRowsError: If every row of ``frame`` is a training row.
        DiagnosticsError: For a missing column, ``by`` equal to the target, or too
            many distinct values.
    """
    _check(frame, target, by, min_group_rows, max_groups)
    seen = require_held_out(result, frame, purpose="subgroup evaluation")
    keys = frame[by].astype(object).where(frame[by].notna(), MISSING_GROUP)
    model_frame = frame if by in result.input_columns else frame.drop(columns=[by])
    trainer = ModelTrainer()
    predictions = result.predict(model_frame.drop(columns=[target]))
    overall = _metrics(trainer, result, model_frame, target, predictions, "(all rows)", False)
    groups = []
    for value in keys.value_counts(sort=True).index:
        mask = (keys == value).to_numpy()
        groups.append(_metrics(
            trainer, result, model_frame.loc[mask], target, predictions[mask], value,
            int(mask.sum()) < min_group_rows,
        ))
    primary = DEFAULT_RANKING_METRIC[result.task_type]
    gap = _gap(groups, primary)
    return SubgroupEvaluation(
        column=str(by),
        task_type=result.task_type,
        model_name=result.model_name,
        primary_metric=primary,
        overall=overall,
        groups=tuple(groups),
        n_rows=int(len(frame)),
        min_group_rows=min_group_rows,
        largest_gap=gap,
        rows_also_in_training=seen,
        guidance=_guidance(result, by, primary, overall, groups, gap, min_group_rows, seen),
    )


def _check(frame: pd.DataFrame, target: str, by: str, min_rows: int, max_groups: int) -> None:
    if not isinstance(frame, pd.DataFrame) or not len(frame):
        raise DiagnosticsError("Subgroup evaluation needs rows; the frame is empty.")
    for name, column in (("target", target), ("by", by)):
        if column not in frame.columns:
            raise DiagnosticsError(f"{name}={column!r} is not a column of the frame.")
    if by == target:
        raise DiagnosticsError("by= is the target; group by another column.")
    for name, value in (("min_group_rows", min_rows), ("max_groups", max_groups)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise DiagnosticsError(f"{name}={value!r}: need a whole number >= 1.")
    distinct = int(frame[by].nunique(dropna=True)) + int(frame[by].isna().any())
    if distinct > max_groups:
        raise DiagnosticsError(
            f"{by!r} has {distinct} distinct values, more than max_groups={max_groups}. "
            "Group a numeric or high-cardinality column into a few bands first (for "
            "example with assign_numeric_bins), then evaluate by the band."
        )


def _metrics(
    trainer: ModelTrainer,
    result: TrainingResult,
    rows: pd.DataFrame,
    target: str,
    predictions: np.ndarray,
    value: Any,
    small: bool,
) -> SubgroupMetrics:
    report = trainer.evaluate(result, rows, target=target)
    metrics = {m.name: (m.value if m.is_available else None) for m in report}
    truth = rows[target]
    if result.task_type is TaskType.REGRESSION:
        error = np.asarray(truth, dtype="float64") - np.asarray(predictions, dtype="float64")
        return SubgroupMetrics(
            value=value, n_rows=int(len(rows)), metrics=metrics, small=small,
            sum_squared_error=float(np.sum(error**2)),
        )
    counts = truth.value_counts()
    encoded = np.asarray(result.target_encoding.transform(truth))
    return SubgroupMetrics(
        value=value, n_rows=int(len(rows)), metrics=metrics, small=small,
        class_counts={str(jsonable(k)): int(v) for k, v in counts.items()},
        correct=int(np.sum(encoded == np.asarray(predictions))),
    )


def _gap(groups: list[SubgroupMetrics], primary: str) -> float | None:
    values = [
        g.metrics.get(primary) for g in groups
        if not g.small and g.metrics.get(primary) is not None
    ]
    numbers = [float(v) for v in values if v is not None]
    if len(numbers) < 2:
        return None
    return float(max(numbers) - min(numbers))


def _guidance(
    result: TrainingResult,
    by: str,
    primary: str,
    overall: SubgroupMetrics,
    groups: list[SubgroupMetrics],
    gap: float | None,
    min_rows: int,
    seen: int | None,
) -> Any:
    direction = metric_direction(primary)
    scored = [g for g in groups if not g.small and g.metrics.get(primary) is not None]
    overall_value = overall.metrics.get(primary)
    head = (
        f"{result.model_name} scores {primary} {overall_value:.3f} on all "
        f"{overall.n_rows} rows" if overall_value is not None
        else f"{result.model_name}'s {primary} is unavailable on all {overall.n_rows} rows"
    )
    if gap is not None and scored:
        better = direction is MetricDirection.HIGHER_IS_BETTER
        ordered = sorted(scored, key=lambda g: float(g.metrics[primary] or 0.0), reverse=better)
        best, worst = ordered[0], ordered[-1]
        summary = (
            f"{head}; across the {len(groups)} values of {by!r} it ranges from "
            f"{worst.metrics[primary]:.3f} ({worst.value!r}, worst) to "
            f"{best.metrics[primary]:.3f} ({best.value!r}, best), a gap of {gap:.3f}."
        )
    else:
        summary = f"{head}; fewer than two groups of {by!r} are large enough to compare."
    small = [g.value for g in groups if g.small]
    caveats = (
        (
            f"{len(small)} group(s) have fewer than {min_rows} rows ({small[:5]}); their "
            "metrics are too noisy to compare and are left out of the gap."
            if small else None
        ),
        f"Groups are the values of {by!r} exactly as given; the library infers nothing "
        "about people from other columns. A gap is a difference in this model's errors "
        "on these rows, not evidence of its cause.",
        "Group metrics are not additive (an f1 or rmse of the whole is not the average "
        "of the groups'); the row, correct-prediction and squared-error counts are.",
        overlap_caveat(seen, overall.n_rows, purpose="subgroup evaluation"),
    )
    steps = (
        "If a group matters and is small, collect more of its rows before concluding.",
        "If a gap matters, check the groups' class balance and feature coverage, and "
        "compare a model trained with class weights or per-group data review.",
    )
    return build_guidance(summary, caveats, steps)
