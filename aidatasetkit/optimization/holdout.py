"""Select on development rows, then evaluate once on a holdout (G2-OPT-05).

The holdout frame is a separate argument that the search never receives:
:func:`select_then_evaluate` calls :func:`~aidatasetkit.optimization.tune` with
the development frame alone, and only after the search has returned does it
refit the chosen configuration on all development rows and score it, once, on
the holdout -- through the training layer's ``ModelTrainer.evaluate``, the same
final-evaluation path as the facade's ``evaluate_final``.

Checks before anything runs: the two frames have the same columns, the holdout
is not empty, and, with a ``time_column``, every holdout time is after every
development time (a holdout from the past would score the model on rows it
could have learned from).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from aidatasetkit.core.config import KitConfig
from aidatasetkit.core.exceptions import CrossValidationError, SchemaError
from aidatasetkit.core.types import TaskType
from aidatasetkit.optimization.guidance import HoldoutFacts, holdout_guidance
from aidatasetkit.optimization.refit import fit_and_score, without_roles
from aidatasetkit.optimization.space import SpaceLike
from aidatasetkit.optimization.tune import tune
from aidatasetkit.optimization.types import (
    Budget,
    CancelSignal,
    HoldoutSelectionResult,
    Method,
)
from aidatasetkit.preprocessing import PreprocessingConfig
from aidatasetkit.profiling.task_detector import UNRESOLVED
from aidatasetkit.validation import Strategy
from aidatasetkit.validation.external import resolve_model
from aidatasetkit.validation.runner import resolve_target_profile, without_declared

__all__ = ["select_then_evaluate"]


def select_then_evaluate(
    dev_frame: pd.DataFrame,
    holdout_frame: pd.DataFrame,
    *,
    target: str,
    model: Any,
    space: SpaceLike | None = None,
    method: Method | str = "grid",
    budget: Budget | None = None,
    metric: str | None = None,
    strategy: Strategy | str = "auto",
    n_splits: int | None = None,
    n_repeats: int | None = None,
    group_column: str | None = None,
    time_column: str | None = None,
    task: TaskType | str | None = None,
    positive_label: Any = UNRESOLVED,
    fixed_params: Mapping[str, Any] | None = None,
    compare_to_defaults: bool = True,
    cancel: CancelSignal | None = None,
    config: KitConfig | None = None,
    preprocessing_config: PreprocessingConfig | None = None,
    available_after_outcome: Sequence[str] | None = None,
) -> HoldoutSelectionResult:
    """Tune on ``dev_frame`` only, refit the best on all of it, score once on ``holdout_frame``.

    Arguments other than the two frames are those of
    :func:`~aidatasetkit.optimization.tune`. Neither frame is modified.

    Raises:
        SchemaError: If the frames' columns differ or the holdout is empty.
        CrossValidationError: If a holdout time is not after every development time.
        SearchError, SearchSpaceError: As for :func:`~aidatasetkit.optimization.tune`.
    """
    roles = (group_column, time_column)
    dev_frame = without_declared(dev_frame, target, available_after_outcome, roles)
    holdout_frame = without_declared(holdout_frame, target, available_after_outcome, roles)
    settings = config if config is not None else KitConfig()
    _check_frames(dev_frame, holdout_frame, time_column)
    search = tune(
        dev_frame, target=target, model=model, space=space, method=method, budget=budget,
        metric=metric, strategy=strategy, n_splits=n_splits, n_repeats=n_repeats,
        group_column=group_column, time_column=time_column, task=task,
        positive_label=positive_label, fixed_params=fixed_params,
        compare_to_defaults=compare_to_defaults, cancel=cancel, config=settings,
        preprocessing_config=preprocessing_config,
    )
    # The search has returned. From here on, the holdout is read exactly once.
    profile = resolve_target_profile(dev_frame, target, task, positive_label, settings)
    roles = (group_column, time_column)
    refit = fit_and_score(
        without_roles(dev_frame, roles), without_roles(holdout_frame, roles),
        target=target, profile=profile, resolved=resolve_model(model, profile),
        model_params=search.model_params, config=settings, preprocessing=preprocessing_config,
    )
    score = refit.metrics.get(search.metric)
    baseline = refit.baseline_metrics.get(search.metric)
    shared = _rows_shared(holdout_frame, dev_frame)
    guidance = holdout_guidance(HoldoutFacts(
        model=search.model_name, metric=search.metric, direction=search.direction,
        params=search.best_params, development_rows=len(dev_frame),
        holdout_rows=len(holdout_frame), holdout_score=score,
        baseline_model=refit.baseline_model,
        baseline_score=baseline, cv_estimate=search.best.mean, cv_std=search.best.std,
        rows_shared=shared,
    ))
    return HoldoutSelectionResult(
        search=search,
        model_name=search.model_name,
        model_params=search.model_params,
        development_rows=int(len(dev_frame)),
        holdout_rows=int(len(holdout_frame)),
        metric=search.metric,
        holdout_metrics=dict(refit.metrics),
        holdout_score=score,
        baseline_holdout_score=baseline,
        cv_estimate=search.best.mean,
        rows_also_in_development=shared,
        guidance=guidance,
        training=refit.training,
    )


def _check_frames(
    dev_frame: pd.DataFrame, holdout_frame: pd.DataFrame, time_column: str | None
) -> None:
    if not isinstance(holdout_frame, pd.DataFrame) or not isinstance(dev_frame, pd.DataFrame):
        raise SchemaError("dev_frame and holdout_frame must both be pandas DataFrames.")
    if not len(holdout_frame):
        raise SchemaError("The holdout frame has no rows; there is nothing to evaluate on.")
    missing = [str(c) for c in dev_frame.columns if c not in holdout_frame.columns]
    extra = [str(c) for c in holdout_frame.columns if c not in dev_frame.columns]
    if missing or extra:
        raise SchemaError(
            f"The holdout frame's columns differ from the development frame's: missing "
            f"{missing}, extra {extra}. Both must hold the same features and target."
        )
    if time_column is None:
        return
    latest = dev_frame[time_column].max()
    earliest = holdout_frame[time_column].min()
    if not earliest > latest:
        raise CrossValidationError(
            f"time_column={time_column!r}: the holdout starts at {earliest!r}, not after "
            f"the development rows end ({latest!r}). A holdout for ordered data must be "
            "the period after development; split by time first."
        )


def _rows_shared(holdout_frame: pd.DataFrame, dev_frame: pd.DataFrame) -> int | None:
    """Holdout rows that are exact copies (values and dtypes) of a development row."""
    columns = list(dev_frame.columns)
    try:
        seen = set(pd.util.hash_pandas_object(dev_frame[columns], index=False).tolist())
        hashes = pd.util.hash_pandas_object(holdout_frame[columns], index=False).tolist()
    except TypeError:
        return None
    return sum(1 for value in hashes if value in seen)
