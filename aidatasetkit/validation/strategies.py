"""Turning a strategy name into folds, by calling scikit-learn's splitters.

Every fold comes from a scikit-learn splitter: ``KFold``, ``StratifiedKFold``,
``GroupKFold`` or ``TimeSeriesSplit``. The code here only checks that the
requested strategy is valid for the data -- and refuses it with the reason and
the fix when it is not -- then records which rows landed where.

Two choices are orchestration rather than algorithms, and both are recorded in
``docs/cto/DECISION_LOG.md`` (D-095):

* **Repeated folds** run the base splitter once per repeat with seeds
  ``random_state, random_state + 1, ...`` instead of calling
  ``RepeatedKFold``. scikit-learn's repeated splitters derive each repeat's
  state from one generator and do not expose it, so the per-repeat seed could
  not be recorded. The folds of one repeat are exactly
  ``KFold(shuffle=True, random_state=seed)`` (or ``StratifiedKFold``).
* **Time series** folds are drawn by ``TimeSeriesSplit`` over the *distinct*
  timestamps, then mapped back to rows. Splitting rows directly would let two
  rows sharing a timestamp fall on both sides of a boundary, breaking the
  promise that every evaluation timestamp is strictly after every training one.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.config import KitConfig
from aidatasetkit.core.counting import value_counts
from aidatasetkit.core.exceptions import CrossValidationError
from aidatasetkit.core.types import TaskType
from aidatasetkit.validation.structure import is_iso_text, parse_iso_text
from aidatasetkit.validation.types import FoldAssignment, SplitPlan, Strategy

__all__ = ["DEFAULT_REPEATS", "FoldRequest", "coerce_strategy", "plan_folds"]

#: Repeats used by ``strategy="repeated"`` when the caller names none.
DEFAULT_REPEATS = 3


@dataclass(frozen=True, slots=True)
class FoldRequest:
    """What the caller asked for, before it is checked against the data."""

    strategy: Strategy
    n_splits: int
    n_repeats: int | None = None
    group_column: str | None = None
    time_column: str | None = None


def coerce_strategy(strategy: Strategy | str) -> Strategy:
    """Return the :class:`Strategy` named by ``strategy``, or refuse."""
    try:
        return Strategy(str(strategy).strip().lower())
    except ValueError:
        raise CrossValidationError(
            f"Unknown validation strategy {strategy!r}. Choose one of "
            f"{[s.value for s in Strategy]}, or 'auto' to let the advisor choose."
        ) from None


def plan_folds(
    frame: pd.DataFrame,
    labels: pd.Series,
    task_type: TaskType,
    request: FoldRequest,
    config: KitConfig,
) -> SplitPlan:
    """Check ``request`` against the data and draw its folds.

    Raises:
        CrossValidationError: With the fact that made the strategy invalid and
            the fix.
    """
    _refuse_invalid_request(frame, task_type, request)
    builder = {
        Strategy.KFOLD: _kfold_plan,
        Strategy.STRATIFIED: _stratified_plan,
        Strategy.GROUP: _group_plan,
        Strategy.TIME_SERIES: _time_series_plan,
        Strategy.REPEATED: _repeated_plan,
    }[request.strategy]
    return builder(frame, labels, task_type, request, config)


# --------------------------------------------------------------------------- #
# Refusals that do not depend on the strategy's own splitter
# --------------------------------------------------------------------------- #


def _refuse_invalid_request(
    frame: pd.DataFrame, task_type: TaskType, request: FoldRequest
) -> None:
    strategy, rows = request.strategy, len(frame)
    if request.n_splits < 2:
        raise CrossValidationError(
            f"n_splits={request.n_splits}: cross-validation needs at least 2 folds, "
            "so every row is scored by a model that did not see it."
        )
    if request.n_splits > rows:
        raise CrossValidationError(
            f"n_splits={request.n_splits} is more than the {rows} rows in the frame; "
            "each fold needs at least one evaluation row. Use n_splits <= "
            f"{rows}, or collect more data."
        )
    if request.time_column is not None and strategy is not Strategy.TIME_SERIES:
        raise CrossValidationError(
            f"time_column={request.time_column!r} says the rows are ordered in time, "
            f"but strategy={strategy.value!r} would mix past and future rows in "
            "training, so the model would be scored with knowledge of the future. "
            "Use strategy='time_series' (forward-chaining), or drop time_column if "
            "the order really does not matter."
        )
    if strategy is Strategy.TIME_SERIES and request.time_column is None:
        raise CrossValidationError(
            "strategy='time_series' needs time_column=: the datetime (or numeric "
            "order) column that says which rows come first."
        )
    if strategy is Strategy.STRATIFIED and task_type is not TaskType.CLASSIFICATION:
        raise CrossValidationError(
            f"strategy='stratified' keeps class proportions equal across folds, and "
            f"this target is {task_type.value}: it has no classes. Use 'kfold' (or "
            "'repeated') for a continuous target."
        )
    _refuse_group_misuse(strategy, request.group_column)
    _refuse_repeats_misuse(strategy, request.n_repeats)


def _refuse_group_misuse(strategy: Strategy, group_column: str | None) -> None:
    if strategy is Strategy.GROUP and group_column is None:
        raise CrossValidationError(
            "strategy='group' needs group_column=: the column whose rows belong "
            "together (a customer, a patient, a store) and must never be split "
            "between training and evaluation."
        )
    if group_column is not None and strategy is not Strategy.GROUP:
        raise CrossValidationError(
            f"group_column={group_column!r} was given with strategy="
            f"{strategy.value!r}, which ignores groups: rows of one group would sit "
            "on both sides of a fold and the score would be optimistic. Use "
            "strategy='group', or drop group_column."
        )


def _refuse_repeats_misuse(strategy: Strategy, n_repeats: int | None) -> None:
    if strategy is Strategy.REPEATED:
        if n_repeats is not None and n_repeats < 2:
            raise CrossValidationError(
                f"n_repeats={n_repeats}: repeating needs at least 2 repeats. For a "
                "single pass use strategy='kfold' or 'stratified'."
            )
        return
    if n_repeats not in (None, 1):
        raise CrossValidationError(
            f"n_repeats={n_repeats} only applies to strategy='repeated', and "
            f"{strategy.value!r} was asked for. Ignoring it silently would report a "
            "run that was not the one requested."
        )


def _refuse_too_few_per_class(labels: pd.Series, n_splits: int) -> None:
    counts = value_counts(labels)
    smallest = int(counts.min())
    if smallest < n_splits:
        raise CrossValidationError(
            f"n_splits={n_splits} is more than the {smallest} row(s) of the smallest "
            f"class (of {len(counts)} classes), so some evaluation folds could not "
            "contain that class and its scores would be undefined. Use n_splits <= "
            f"{smallest}, or collect more rows of that class."
        )


# --------------------------------------------------------------------------- #
# One builder per strategy, each delegating the split to scikit-learn
# --------------------------------------------------------------------------- #


def _assignments(
    pairs: Iterable[tuple[Any, Any]], *, repeat: int = 0, seed: int | None, start: int = 0
) -> list[FoldAssignment]:
    folds = []
    for offset, (train, evaluation) in enumerate(pairs):
        train_positions = np.sort(np.asarray(train, dtype="int64"))
        evaluation_positions = np.sort(np.asarray(evaluation, dtype="int64"))
        train_positions.flags.writeable = False
        evaluation_positions.flags.writeable = False
        folds.append(
            FoldAssignment(
                index=start + offset,
                repeat=repeat,
                train_positions=train_positions,
                evaluation_positions=evaluation_positions,
                seed=seed,
            )
        )
    return folds


def _shuffled_seed(config: KitConfig) -> int | None:
    return int(config.random_state) if config.shuffle else None


def _kfold_plan(
    frame: pd.DataFrame,
    labels: pd.Series,
    task_type: TaskType,
    request: FoldRequest,
    config: KitConfig,
) -> SplitPlan:
    from sklearn.model_selection import KFold

    seed = _shuffled_seed(config)
    splitter = KFold(n_splits=request.n_splits, shuffle=config.shuffle, random_state=seed)
    folds = _assignments(splitter.split(np.zeros(len(frame))), seed=seed)
    reason = f"{request.n_splits} folds over {len(frame)} rows" + (
        f", shuffled with seed {seed}" if seed is not None else ", in row order"
    )
    return _plan(request, reason, "sklearn.model_selection.KFold", folds, config)


def _stratified_plan(
    frame: pd.DataFrame,
    labels: pd.Series,
    task_type: TaskType,
    request: FoldRequest,
    config: KitConfig,
) -> SplitPlan:
    from sklearn.model_selection import StratifiedKFold

    _refuse_too_few_per_class(labels, request.n_splits)
    seed = _shuffled_seed(config)
    splitter = StratifiedKFold(
        n_splits=request.n_splits, shuffle=config.shuffle, random_state=seed
    )
    folds = _assignments(splitter.split(np.zeros(len(frame)), labels.to_numpy()), seed=seed)
    reason = (
        f"{request.n_splits} folds keeping the proportions of "
        f"{labels.nunique()} classes equal in every fold"
    )
    return _plan(request, reason, "sklearn.model_selection.StratifiedKFold", folds, config)


def _group_plan(
    frame: pd.DataFrame,
    labels: pd.Series,
    task_type: TaskType,
    request: FoldRequest,
    config: KitConfig,
) -> SplitPlan:
    from sklearn.model_selection import GroupKFold

    groups = frame[request.group_column]
    missing = int(groups.isna().sum())
    if missing:
        raise CrossValidationError(
            f"group_column={request.group_column!r} has {missing} missing value(s); "
            "a row without a group cannot be kept on one side. Fill or drop them "
            "deliberately first."
        )
    distinct = int(groups.nunique())
    if distinct < request.n_splits:
        raise CrossValidationError(
            f"group_column={request.group_column!r} has {distinct} distinct groups, "
            f"fewer than n_splits={request.n_splits}; each fold needs at least one "
            f"whole group to evaluate on. Use n_splits <= {distinct}."
        )
    codes = pd.factorize(groups, sort=True)[0]
    splitter = GroupKFold(n_splits=request.n_splits)
    folds = _assignments(splitter.split(np.zeros(len(frame)), groups=codes), seed=None)
    reason = (
        f"{request.n_splits} folds over {distinct} groups in "
        f"{request.group_column!r}; no group is on both sides of any fold"
    )
    return _plan(request, reason, "sklearn.model_selection.GroupKFold", folds, config)


def _time_series_plan(
    frame: pd.DataFrame,
    labels: pd.Series,
    task_type: TaskType,
    request: FoldRequest,
    config: KitConfig,
) -> SplitPlan:
    from sklearn.model_selection import TimeSeriesSplit

    order = _time_order(frame, str(request.time_column))
    distinct = int(order.max()) + 1
    if distinct <= request.n_splits:
        raise CrossValidationError(
            f"time_column={request.time_column!r} has {distinct} distinct time "
            f"points; forward-chaining with n_splits={request.n_splits} needs at "
            f"least {request.n_splits + 1}. Use n_splits <= {distinct - 1}."
        )
    splitter = TimeSeriesSplit(n_splits=request.n_splits)
    pairs = (
        (np.flatnonzero(np.isin(order, train)), np.flatnonzero(np.isin(order, test)))
        for train, test in splitter.split(np.arange(distinct))
    )
    folds = _assignments(pairs, seed=None)
    reason = (
        f"{request.n_splits} forward-chaining folds over {distinct} distinct time "
        f"points of {request.time_column!r}; every evaluation time is after every "
        "training time"
    )
    return _plan(request, reason, "sklearn.model_selection.TimeSeriesSplit", folds, config)


def _time_order(frame: pd.DataFrame, column: str) -> np.ndarray:
    """Dense rank of each row's time point, 0 for the earliest."""
    values = frame[column]
    if is_iso_text(values):
        # ISO 8601 text ("2019-03-01", "2002-12-31 01:00:00") has one reading;
        # the audit already recognises it, so it orders the folds (09-Q2).
        parsed = parse_iso_text(values)
        unparsed = int((parsed.isna() & values.notna()).sum())
        if unparsed:
            raise CrossValidationError(
                f"time_column={column!r} is ISO date text, but {unparsed} value(s) "
                "are not ISO dates. Convert it first (pandas.to_datetime)."
            )
        values = parsed
    if not (
        pd.api.types.is_datetime64_any_dtype(values)
        or (pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values))
    ):
        raise CrossValidationError(
            f"time_column={column!r} has dtype {values.dtype}, which has no reliable "
            "time order. Convert it first (pandas.to_datetime for dates, or a "
            "numeric period index)."
        )
    missing = int(values.isna().sum())
    if missing:
        raise CrossValidationError(
            f"time_column={column!r} has {missing} missing value(s); a row without "
            "a time cannot be placed before or after the others."
        )
    return values.rank(method="dense").to_numpy(dtype="int64") - 1


def _repeated_plan(
    frame: pd.DataFrame,
    labels: pd.Series,
    task_type: TaskType,
    request: FoldRequest,
    config: KitConfig,
) -> SplitPlan:
    from sklearn.model_selection import KFold, StratifiedKFold

    stratify = task_type is TaskType.CLASSIFICATION
    if stratify:
        _refuse_too_few_per_class(labels, request.n_splits)
    repeats = request.n_repeats or DEFAULT_REPEATS
    seeds = tuple(int(config.random_state) + repeat for repeat in range(repeats))
    folds: list[FoldAssignment] = []
    for repeat, seed in enumerate(seeds):
        splitter: Any = (StratifiedKFold if stratify else KFold)(
            n_splits=request.n_splits, shuffle=True, random_state=seed
        )
        folds += _assignments(
            splitter.split(np.zeros(len(frame)), labels.to_numpy()),
            repeat=repeat,
            seed=seed,
            start=len(folds),
        )
    base = "StratifiedKFold" if stratify else "KFold"
    reason = (
        f"{base} with {request.n_splits} folds, repeated {repeats} times with seeds "
        f"{list(seeds)}, so the estimate does not hinge on one way of cutting the rows"
    )
    return SplitPlan(
        strategy=request.strategy,
        reason=reason,
        n_splits=request.n_splits,
        n_repeats=repeats,
        shuffle=True,
        seeds=seeds,
        splitter=f"sklearn.model_selection.{base} x {repeats}",
        folds=tuple(folds),
    )


def _plan(
    request: FoldRequest,
    reason: str,
    splitter: str,
    folds: list[FoldAssignment],
    config: KitConfig,
) -> SplitPlan:
    shuffled = request.strategy in (Strategy.KFOLD, Strategy.STRATIFIED) and config.shuffle
    return SplitPlan(
        strategy=request.strategy,
        reason=reason,
        n_splits=request.n_splits,
        n_repeats=1,
        shuffle=shuffled,
        seeds=(int(config.random_state),) if shuffled else (),
        splitter=splitter,
        folds=tuple(folds),
        group_column=request.group_column,
        time_column=request.time_column,
    )
