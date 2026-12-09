"""Recommending a validation strategy from facts about the data (G2-GUI-02).

What this does: read a handful of facts -- the task type (from the shared task
detector), the row count, the class counts, the number of distinct time points
or groups -- and apply fixed, documented rules. Every reason in the answer
quotes the fact that triggered it.

What it does not do: learn, score, or try strategies. There is no ML here; the
same facts always give the same recommendation.

Rules, in order:

1. ``time_column`` given -> ``time_series`` (forward-chaining).
2. ``group_column`` given -> ``group``.
3. Fewer than :data:`SMALL_DATA_ROWS` rows -> ``repeated`` (stratified for
   classification), because one way of cutting few rows moves the estimate.
4. Classification -> ``stratified``; regression -> ``kfold``.

``n_splits`` is 5, lowered when the data cannot fill 5 folds (smallest class,
distinct groups, distinct time points).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from aidatasetkit.core.config import KitConfig
from aidatasetkit.core.counting import value_counts
from aidatasetkit.core.exceptions import CrossValidationError
from aidatasetkit.core.types import TargetProfile, TaskType
from aidatasetkit.evidence.guidance import (
    MINORITY_CLASS_RATIO,
    build_guidance,
    imbalance_caveat,
    small_fold_caveat,
    temporal_caveat,
)
from aidatasetkit.profiling import TaskDetector
from aidatasetkit.profiling.task_detector import UNRESOLVED
from aidatasetkit.validation.strategies import DEFAULT_REPEATS
from aidatasetkit.validation.types import Strategy, ValidationRecommendation

__all__ = ["DEFAULT_SPLITS", "SMALL_DATA_ROWS", "recommend_validation"]

#: Folds recommended when the data can fill them.
DEFAULT_SPLITS = 5

#: Below this many rows, repeated folds are recommended.
SMALL_DATA_ROWS = 300


def recommend_validation(
    frame: pd.DataFrame,
    target: str,
    *,
    time_column: str | None = None,
    group_column: str | None = None,
    task: TaskType | str | None = None,
    positive_label: Any = UNRESOLVED,
    config: KitConfig | None = None,
) -> ValidationRecommendation:
    """Recommend a validation strategy and fold count, with reasons.

    Args:
        frame: Features and target. Read, never modified.
        target: The label column.
        time_column: Column giving the time order of the rows, if any.
        group_column: Column whose rows belong together, if any.
        task: Optional task hint, checked by the task detector.
        positive_label: Passed to the task detector.
        config: Shared configuration (task-detection thresholds).

    Raises:
        CrossValidationError: If no valid strategy exists for this data (both a
            time and a group column, or too little data to fill two folds).
    """
    settings = config if config is not None else KitConfig()
    require_columns(frame, target, group_column, time_column)
    profile = TaskDetector(settings).detect(
        frame[target], hint=task, target_name=target, positive_label=positive_label
    )
    facts = _facts(frame, target, profile, time_column, group_column)
    strategy, n_splits, reasons = _decide(facts)
    n_repeats = DEFAULT_REPEATS if strategy is Strategy.REPEATED else 1
    guidance = build_guidance(
        summary=(
            f"Use {strategy.value!r} validation with {n_splits} folds"
            + (f" repeated {n_repeats} times" if n_repeats > 1 else "")
            + ". " + reasons[0]
        ),
        caveats=(
            small_fold_caveat(facts["rows"] // n_splits),
            imbalance_caveat(facts.get("minority_ratio"), facts.get("smallest_class_count")),
            temporal_caveat(time_column, facts["datetime_columns"]),
        ),
        next_steps=(
            "Run cross_validate with this strategy, then compare models with the "
            "same strategy, n_splits and random_state so they see identical folds.",
            "Keep a final holdout untouched until you have chosen a model.",
        ),
    )
    return ValidationRecommendation(
        strategy=strategy,
        n_splits=n_splits,
        n_repeats=n_repeats,
        reasons=tuple(reasons),
        facts=facts,
        guidance=guidance,
    )


def require_columns(
    frame: pd.DataFrame, target: str, group_column: str | None, time_column: str | None
) -> None:
    """Refuse a missing frame, column, or a column used in two roles."""
    if not isinstance(frame, pd.DataFrame):
        raise CrossValidationError(
            f"frame must be a pandas DataFrame, got {type(frame).__name__}."
        )
    for role, column in (("target", target), ("group_column", group_column),
                         ("time_column", time_column)):
        if column is not None and column not in frame.columns:
            raise CrossValidationError(
                f"{role}={column!r} is not a column of the frame. Available: "
                f"{[str(c) for c in list(frame.columns)[:20]]}."
            )
    named = [c for c in (target, group_column, time_column) if c is not None]
    if len(named) != len(set(named)):
        raise CrossValidationError(
            "target, group_column and time_column must be different columns; one "
            "column cannot play two roles."
        )
    if group_column is not None and time_column is not None:
        raise CrossValidationError(
            "Both group_column and time_column were given. scikit-learn has no "
            "splitter that keeps groups apart and time in order at once, and "
            "honouring only one silently would hide the other leak. Choose the one "
            "that matters for how the model will be used."
        )


def _facts(
    frame: pd.DataFrame,
    target: str,
    profile: TargetProfile,
    time_column: str | None,
    group_column: str | None,
) -> dict[str, Any]:
    roles = {target, time_column, group_column}
    facts: dict[str, Any] = {
        "task_type": profile.task_type.value,
        "rows": int(len(frame)),
        "time_column": time_column,
        "group_column": group_column,
        "datetime_columns": sorted(
            str(c) for c in frame.columns
            if c not in roles and pd.api.types.is_datetime64_any_dtype(frame[c])
        ),
    }
    if profile.task_type is TaskType.CLASSIFICATION:
        counts = value_counts(frame[target].dropna())
        facts["n_classes"] = int(len(counts))
        facts["smallest_class_count"] = int(counts.min())
        facts["minority_ratio"] = float(counts.min() / counts.sum())
    if time_column is not None:
        facts["distinct_time_points"] = int(frame[time_column].nunique())
    if group_column is not None:
        facts["distinct_groups"] = int(frame[group_column].nunique())
    return facts


def _decide(facts: dict[str, Any]) -> tuple[Strategy, int, list[str]]:
    rows = facts["rows"]
    if facts["time_column"] is not None:
        points = facts["distinct_time_points"]
        return Strategy.TIME_SERIES, _at_least_two(min(DEFAULT_SPLITS, points - 1), (
            f"{points} distinct time points in {facts['time_column']!r} cannot fill "
            "two forward-chaining folds"
        )), [
            f"Rows are ordered in time by {facts['time_column']!r} ({points} distinct "
            "time points): validate forward in time, never on shuffled rows, or the "
            "model is scored with knowledge of the future."
        ]
    if facts["group_column"] is not None:
        groups = facts["distinct_groups"]
        return Strategy.GROUP, _at_least_two(min(DEFAULT_SPLITS, groups), (
            f"{groups} distinct group(s) in {facts['group_column']!r} cannot fill two folds"
        )), [
            f"Rows belong to {groups} groups in {facts['group_column']!r}: keep each "
            "group on one side of every fold, so the score reflects unseen groups."
        ]
    return _decide_iid(facts, rows)


def _decide_iid(facts: dict[str, Any], rows: int) -> tuple[Strategy, int, list[str]]:
    reasons: list[str] = []
    if facts["task_type"] == TaskType.CLASSIFICATION.value:
        smallest = facts["smallest_class_count"]
        n_splits = _at_least_two(min(DEFAULT_SPLITS, smallest), (
            f"the smallest class has {smallest} row(s); stratified folds need at "
            "least 2"
        ))
        base, strategy = Strategy.STRATIFIED, Strategy.STRATIFIED
        reasons.append(
            f"Classification with {facts['n_classes']} classes; the smallest has "
            f"{smallest} rows ({facts['minority_ratio']:.1%}): stratify so every fold "
            "keeps the class proportions."
            + (" Minority class below 10%: accuracy will mislead."
               if facts["minority_ratio"] < MINORITY_CLASS_RATIO else "")
        )
        if smallest < DEFAULT_SPLITS:
            reasons.append(f"n_splits lowered to {n_splits} to match the smallest class.")
    else:
        n_splits = _at_least_two(min(DEFAULT_SPLITS, rows), f"{rows} row(s)")
        base, strategy = Strategy.KFOLD, Strategy.KFOLD
        reasons.append(
            f"Regression on {rows} rows with no time or group structure declared: "
            "shuffled k-fold."
        )
    if rows < SMALL_DATA_ROWS:
        strategy = Strategy.REPEATED
        reasons.append(
            f"Only {rows} rows (< {SMALL_DATA_ROWS}): one way of cutting them moves "
            f"the estimate, so repeat {base.value} folds {DEFAULT_REPEATS} times with "
            "different seeds."
        )
    if facts["datetime_columns"]:
        reasons.append(
            f"Datetime column(s) {facts['datetime_columns']} present but no "
            "time_column given; if rows are a sequence in time, pass time_column=."
        )
    return strategy, n_splits, reasons


def _at_least_two(n_splits: int, why: str) -> int:
    if n_splits < 2:
        raise CrossValidationError(
            f"No valid cross-validation exists here: {why}. Collect more data, or "
            "evaluate on a separate holdout set instead."
        )
    return int(n_splits)
