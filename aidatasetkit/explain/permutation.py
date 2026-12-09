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

from collections.abc import Callable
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

__all__ = ["DEFAULT_SCORING", "permutation_importance"]

#: Default scikit-learn scorer per task. ``balanced_accuracy`` needs no positive
#: label and is not fooled by a majority class; RMSE keeps the target's unit.
DEFAULT_SCORING: dict[TaskType, str] = {
    TaskType.CLASSIFICATION: "balanced_accuracy",
    TaskType.REGRESSION: "neg_root_mean_squared_error",
}


def permutation_importance(
    result: TrainingResult,
    frame: pd.DataFrame,
    *,
    target: str,
    scoring: str | Callable[..., float] | None = None,
    n_repeats: int = 5,
    random_state: int = 42,
    level: Level | str = Level.ORIGINAL,
) -> Explanation:
    """How much the model's score drops when one column is shuffled, on held-out rows.

    Args:
        result: A fitted model (``ModelTrainer.train``, the facade's
            ``training``, or ``select_then_evaluate(...).training``).
        frame: **Held-out** rows with the target: a validation or test frame.
            Read, never modified.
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

    Returns:
        An :class:`~aidatasetkit.explain.types.Explanation`.

    Raises:
        HeldOutRowsError: If every row of ``frame`` is a training row.
        ExplanationError: For an empty frame, a missing column or an invalid option.
    """
    from sklearn.inspection import permutation_importance as sklearn_permutation_importance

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
        result, chosen_level, names, bunch, scorer, n_repeats, random_state, len(X), seen
    )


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
                 _small_caveat(n_rows)),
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
