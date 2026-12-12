"""Permutation importance on held-out rows (G2-EXP-01).

The computation is ``sklearn.inspection.permutation_importance``, unchanged.
What this module adds:

* the rows must be held out -- a frame made only of training rows is refused
  (:func:`~aidatasetkit.training.require_held_out`), a partial overlap is a caveat;
* the importance can be read per **original column** (``city``, the default:
  the whole column is shuffled before preprocessing, so all its one-hot
  columns move together) or per **transformed column** (what the estimator
  received);
* the method's assumptions and a plain-language guidance block travel with
  the numbers.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.exceptions import ExplanationError
from aidatasetkit.core.types import TaskType
from aidatasetkit.explain.adapter import coerce_level, dense, frame_model, split_frame
from aidatasetkit.explain.types import Explanation, ExplanationMethod, FeatureImportance, Level
from aidatasetkit.explain.wording import (
    ASSOCIATION,
    CORRELATED,
    PERMUTATION_HELD_OUT,
    importance_guidance,
    ranked,
)
from aidatasetkit.training import TrainingResult, overlap_caveat, require_held_out
from aidatasetkit.validation.types import Strategy

__all__ = ["DEFAULT_SCORING", "permutation_importance"]

#: Default scikit-learn scorer per task. ``balanced_accuracy`` needs no positive
#: label and is not fooled by a majority class; RMSE keeps the target's unit.
DEFAULT_SCORING: dict[TaskType, str] = {
    TaskType.CLASSIFICATION: "balanced_accuracy",
    TaskType.REGRESSION: "neg_root_mean_squared_error",
}


def permutation_importance(
    result: TrainingResult | pd.DataFrame,
    frame: pd.DataFrame | str,
    *,
    target: str,
    scoring: str | Callable[..., float] | None = None,
    n_repeats: int = 5,
    random_state: int = 42,
    level: Level | str = Level.ORIGINAL,
    task: TaskType | str | None = None,
    strategy: Strategy | str = "auto",
    group_column: str | None = None,
    time_column: str | None = None,
    available_after_outcome: Sequence[str] | None = None,
) -> Explanation:
    """How much the model's score drops when one column is shuffled, on held-out rows.

    Two call forms:

    * ``permutation_importance(result, holdout, target=...)``: a model you
      already fitted, scored on held-out rows you supply;
    * ``permutation_importance(frame, "random_forest", target=...)``, like
      ``cross_validate``: the folds are planned exactly as ``cross_validate``
      plans them -- a detected group key keeps a group's rows on one side, a
      ``time_column`` puts the latest rows on the evaluation side -- and the
      last fold is used: the named model is fitted on its training rows only
      and the importance is measured on its evaluation rows (01-F2, D-135;
      Gate 8, W12). The group and time columns, and any
      ``available_after_outcome`` column, are not model inputs. One fold, not
      all of them: for a stable ranking use ``explanation_stability``.

    Args:
        result: A fitted model (``ModelTrainer.train``, the facade's
            ``training``, or ``select_then_evaluate(...).training``), or the
            whole frame for the second form.
        frame: **Held-out** rows with the target: a validation or test frame.
            Read, never modified. In the second form, a registered model name.
        target: The label column.
        scoring: A scikit-learn scorer name or callable. Default
            ``balanced_accuracy`` (classification) or
            ``neg_root_mean_squared_error`` (regression). Classification
            scorers see the encoded labels; a binary scorer such as ``"f1"``
            treats encoded class 1 as positive.
        n_repeats: Shuffles per column (>= 1); the mean and std are reported.
        random_state: Seed of the shuffles.
        level: ``"original"`` (columns of ``frame``) or ``"transformed"``
            (columns the estimator received).
        task: Second form only: an optional task hint for the task detector.
        strategy, group_column, time_column: Second form only: as for
            ``cross_validate``; ``"auto"`` detects a group key.
        available_after_outcome: Second form only: columns recorded after the
            outcome, left out of the inputs (D-141).

    Returns:
        An :class:`~aidatasetkit.explain.types.Explanation`.

    Raises:
        HeldOutRowsError: If every row of ``frame`` is a training row.
        ExplanationError: For an empty frame, a missing column or an invalid option.
    """
    from sklearn.inspection import permutation_importance as sklearn_permutation_importance

    split_notes: tuple[str, ...] = ()
    if isinstance(result, pd.DataFrame):
        result, frame, split_notes = _fit_on_a_split(
            result, frame, target, task,
            _SplitRequest(strategy, group_column, time_column, available_after_outcome),
        )
    elif task is not None or available_after_outcome is not None or (
        group_column is not None or time_column is not None
        or str(strategy).strip().lower() != "auto"
    ):
        raise ExplanationError(
            "task=, strategy=, group_column=, time_column= and "
            "available_after_outcome= apply only to the (frame, model) form; a "
            "fitted model already knows its task and its inputs."
        )
    if not isinstance(frame, pd.DataFrame):
        raise ExplanationError(
            f"frame must be held-out rows (a DataFrame); got {type(frame).__name__}."
        )
    if isinstance(n_repeats, bool) or not isinstance(n_repeats, int) or n_repeats < 1:
        raise ExplanationError(f"n_repeats={n_repeats!r}: need a whole number >= 1.")
    chosen_level = coerce_level(level)
    seen = require_held_out(result, frame, purpose="permutation importance")
    X, y = split_frame(result, frame, target, need_target=True)
    scorer = scoring if scoring is not None else DEFAULT_SCORING[result.task_type]
    if chosen_level is Level.ORIGINAL:
        estimator: Any = frame_model(result)
        data: Any = X
        names = [str(c) for c in X.columns]
    else:
        estimator = result.estimator
        data = dense(result.preprocessor.transform(X))
        names = [str(n) for n in result.feature_names]
    bunch = sklearn_permutation_importance(
        estimator, data, y, scoring=scorer, n_repeats=n_repeats, random_state=random_state
    )
    return _explanation(
        result, chosen_level, names, bunch, scorer, n_repeats, random_state, len(X), seen,
        split_notes,
    )


@dataclass(frozen=True)
class _SplitRequest:
    strategy: Strategy | str
    group_column: str | None
    time_column: str | None
    available_after_outcome: Sequence[str] | None


def _fit_on_a_split(
    data: pd.DataFrame,
    model: Any,
    target: str,
    task: TaskType | str | None,
    request: _SplitRequest,
) -> tuple[TrainingResult, pd.DataFrame, tuple[str, ...]]:
    """Fit ``model`` on the training side of the last planned fold; return its evaluation side.

    The fold comes from the same planner as ``cross_validate``, so groups and
    time order are respected (Gate 8, W12).
    """
    from aidatasetkit.core.exceptions import CrossValidationError
    from aidatasetkit.profiling import TaskDetector
    from aidatasetkit.training import ModelTrainer
    from aidatasetkit.validation import plan_validation
    from aidatasetkit.validation.runner import declared_after_outcome
    from aidatasetkit.validation.structure import group_candidates

    if not isinstance(model, str):
        raise ExplanationError(
            "In the (frame, model) form, model must be a registered model name such "
            f"as 'random_forest'; got {type(model).__name__}. Fit an estimator "
            "yourself and pass (result, holdout) instead."
        )
    if target not in data.columns:
        raise ExplanationError(f"target={target!r} is not a column of the frame.")
    try:
        declared = declared_after_outcome(
            data, target, request.available_after_outcome,
            (request.group_column, request.time_column),
        )
        plan = plan_validation(
            data, target=target, strategy=request.strategy,
            group_column=request.group_column, time_column=request.time_column, task=task,
        )
    except CrossValidationError as error:
        raise ExplanationError(str(error)) from error
    fold = plan.folds[-1]
    roles = {plan.group_column, plan.time_column, *declared} - {None}
    inputs = data.drop(columns=[c for c in data.columns if c in roles])
    profile = TaskDetector().detect(data[target], hint=task, target_name=target)
    training = ModelTrainer().train(
        inputs.iloc[fold.train_positions], target=target, model=model,
        target_profile=profile,
    )
    notes: list[str] = [
        f"Measured on one {plan.strategy.value} fold ({len(fold.evaluation_positions)} "
        "evaluation rows) planned as cross_validate plans it."
    ]
    if plan.strategy is Strategy.GROUP and request.group_column is None:
        notes.append(
            f"Rows were kept together by {plan.group_column!r}, detected as a group "
            "key; it is not an input. Pass group_column= or strategy= to choose otherwise."
        )
    elif plan.strategy is not Strategy.GROUP:
        unused = [g.column for g in group_candidates(data, {target, *roles})]
        if unused:
            notes.append(
                f"Column(s) {unused} look like a group key but the rows were not "
                "grouped by them: a column that identifies the entity can score "
                "importance by memorising it. Pass group_column= to keep each "
                "entity on one side."
            )
    if declared:
        notes.append(
            f"Column(s) {list(declared)} were declared available only after the "
            "outcome and were not inputs."
        )
    return training, data.iloc[fold.evaluation_positions], tuple(notes)


def scorer_name(scorer: str | Callable[..., float]) -> str:
    """A JSON-safe name for a scorer."""
    return scorer if isinstance(scorer, str) else str(getattr(scorer, "__name__", repr(scorer)))


def sources_for(result: TrainingResult, level: Level) -> dict[str, tuple[str, ...]]:
    """Original column -> transformed columns, or the reverse for the transformed level."""
    lineage = {str(k): tuple(str(v) for v in vs) for k, vs in result.lineage.items()}
    if level is Level.ORIGINAL:
        return lineage
    reverse: dict[str, tuple[str, ...]] = {}
    for source, produced in lineage.items():
        for name in produced:
            reverse[name] = (source,)
    return reverse


def build_importances(
    names: list[str],
    values: np.ndarray,
    stds: np.ndarray | None,
    sources: dict[str, tuple[str, ...]],
) -> tuple[FeatureImportance, ...]:
    """Ranked importance records, most important first (stable on ties)."""
    ranks = ranked([float(v) for v in values])
    items = [
        FeatureImportance(
            feature=name,
            importance=float(values[i]),
            std=None if stds is None else float(stds[i]),
            rank=ranks[i],
            sources=sources.get(name, ()),
        )
        for i, name in enumerate(names)
    ]
    return tuple(sorted(items, key=lambda item: (item.rank, names.index(item.feature))))


def _explanation(
    result: TrainingResult,
    level: Level,
    names: list[str],
    bunch: Any,
    scorer: str | Callable[..., float],
    n_repeats: int,
    random_state: int,
    n_rows: int,
    seen: int | None,
    split_notes: tuple[str, ...] = (),
) -> Explanation:
    name = scorer_name(scorer)
    importances = build_importances(
        names, np.asarray(bunch.importances_mean), np.asarray(bunch.importances_std),
        sources_for(result, level),
    )
    unit = (
        f"the drop in {name} on held-out rows when the column is shuffled "
        f"(mean of {n_repeats} shuffles; for an error scorer the error rises by this much)"
    )
    assumptions = (PERMUTATION_HELD_OUT, ASSOCIATION, CORRELATED)
    guidance = importance_guidance(
        method_phrase=f"permutation importance on {n_rows} held-out rows",
        model_name=result.model_name,
        top=[(i.feature, i.importance) for i in importances if i.importance > 0],
        unit=unit,
        caveats=(*assumptions, overlap_caveat(seen, n_rows, purpose="permutation importance"),
                 _small_caveat(n_rows), *split_notes),
        non_positive=[i.feature for i in importances if i.importance <= 0],
    )
    return Explanation(
        method=ExplanationMethod.PERMUTATION,
        scope="global",
        level=level,
        model_name=result.model_name,
        task_type=result.task_type,
        unit=unit,
        n_rows=n_rows,
        computed_on="evaluation rows",
        importances=importances,
        assumptions=assumptions,
        guidance=guidance,
        rows_also_in_training=seen,
        scoring=name,
        n_repeats=n_repeats,
        random_state=random_state,
    )


def _small_caveat(n_rows: int) -> str | None:
    if n_rows >= 30:
        return None
    return (
        f"Only {n_rows} held-out rows: a shuffle moves few predictions, so the "
        "importances are noisy. Use more rows or explanation_stability over folds."
    )
