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
2b. Neither given, and a column looks like a group key (its name identifies
   an entity -- ``subject``, ``patient_id``, any ``*_id`` -- and its values
   repeat; :func:`~aidatasetkit.validation.structure.group_candidates`) ->
   ``group`` on that column, named in the reasons (D-115). Pass
   ``strategy=`` explicitly to override.
3. Fewer than :data:`SMALL_DATA_ROWS` rows -> ``repeated`` (stratified for
   classification), because one way of cutting few rows moves the estimate.
4. Classification -> ``stratified``; regression -> ``kfold``.

``n_splits`` is 5, lowered when the data cannot fill 5 folds (smallest class,
distinct groups, distinct time points).

A date-like column (datetime dtype, ISO text, a ``*_year``/``*_month`` split)
never switches the strategy on its own -- a date does not say the rows are a
sequence -- but it is named in the reasons and the caveats with the fix
(``time_column=``), so shuffled folds over dated rows are never chosen in
silence (D-115). Imbalance is read as the rarest class's rows over the
largest class's (``KitConfig.imbalance_threshold``, D-069 / D-116), so a target
with many balanced classes is not called imbalanced.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from aidatasetkit.core.config import KitConfig
from aidatasetkit.core.counting import value_counts
from aidatasetkit.core.exceptions import CrossValidationError
from aidatasetkit.core.types import TargetProfile, TaskType
from aidatasetkit.evidence.guidance import (
    build_guidance,
    imbalance_caveat,
    small_fold_caveat,
    temporal_caveat,
)
from aidatasetkit.profiling import TaskDetector
from aidatasetkit.profiling.task_detector import UNRESOLVED
from aidatasetkit.validation.strategies import DEFAULT_REPEATS
from aidatasetkit.validation.structure import date_like_columns, group_candidates
from aidatasetkit.validation.types import Strategy, ValidationRecommendation

__all__ = ["DEFAULT_SPLITS", "SMALL_DATA_ROWS", "recommend_validation", "structure_caveat"]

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
    facts = _facts(frame, target, profile, time_column, group_column, settings)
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
            imbalance_caveat(
                facts.get("minority_ratio"), facts.get("smallest_class_count"),
                minority_to_majority=facts.get("minority_to_majority"),
                ratio_threshold=settings.imbalance_threshold,
            ),
            temporal_caveat(time_column, facts["datetime_columns"]),
            structure_caveat(facts),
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


def structure_caveat(facts: dict[str, Any]) -> str | None:
    """The sentence naming a detected group key or date column (D-115), or ``None``."""
    if facts.get("group_column_detected"):
        return (
            f"{facts['group_column']!r} looks like the identity of a group of rows "
            f"({facts['distinct_groups']} values, each on many rows), so folds keep "
            "each group on one side: the score is for unseen groups. Shuffled folds "
            "would score new rows of groups the model has already seen, which is "
            "usually optimistic. Pass strategy= explicitly to choose otherwise."
        )
    dates = facts.get("date_like_columns") or []
    if facts.get("time_column") is None and dates:
        return (
            f"{dates} look like dates, and the folds were not ordered in time. If the "
            "rows are a sequence and the model will predict later periods, shuffled "
            "folds let it learn from the future and the score is optimistic: pass "
            "time_column= (one datetime or ISO date column; build one from a year/month "
            "split first). 'auto' does not choose this itself, because a date alone "
            "does not say the rows are a sequence."
        )
    return None


def _facts(
    frame: pd.DataFrame,
    target: str,
    profile: TargetProfile,
    time_column: str | None,
    group_column: str | None,
    config: KitConfig | None = None,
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
        facts["minority_to_majority"] = float(counts.min() / counts.max())
        facts["imbalance_threshold"] = float(
            (config if config is not None else KitConfig()).imbalance_threshold
        )
    facts["date_like_columns"] = list(date_like_columns(frame, roles))
    facts["group_column_detected"] = False
    if time_column is None and group_column is None:
        candidates = group_candidates(frame, roles)
        facts["group_candidates"] = [c.column for c in candidates]
        if candidates:
            group_column = candidates[0].column
            facts["group_column"] = group_column
            facts["group_column_detected"] = True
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
        detected = (
            " It was not passed as group_column; it was chosen because its name "
            "identifies an entity and its values repeat (pass strategy= explicitly "
            "to override)."
            if facts.get("group_column_detected") else ""
        )
        return Strategy.GROUP, _at_least_two(min(DEFAULT_SPLITS, groups), (
            f"{groups} distinct group(s) in {facts['group_column']!r} cannot fill two folds"
        )), [
            f"Rows belong to {groups} groups in {facts['group_column']!r}: keep each "
            "group on one side of every fold, so the score reflects unseen groups."
            + detected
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
            + (
                f" The rarest class has {facts['minority_to_majority']:.3g} times the "
                "rows of the largest: accuracy will mislead."
                if facts["minority_to_majority"] < facts["imbalance_threshold"] else ""
            )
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
    if facts["date_like_columns"]:
        reasons.append(
            f"Date-like column(s) {facts['date_like_columns']} present but no "
            "time_column given; shuffled folds were chosen. If rows are a sequence "
            "in time, pass time_column= (validated forward in time): shuffled folds "
            "over dated rows are usually optimistic."
        )
    return strategy, n_splits, reasons


def _at_least_two(n_splits: int, why: str) -> int:
    if n_splits < 2:
        raise CrossValidationError(
            f"No valid cross-validation exists here: {why}. Collect more data, or "
            "evaluate on a separate holdout set instead."
        )
    return int(n_splits)
