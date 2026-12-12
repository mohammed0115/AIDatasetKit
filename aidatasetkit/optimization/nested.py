"""Nested cross-validation: selection inside, estimate outside (G2-VAL-06).

The outer folds come from the validation engine (:func:`plan_validation`, so
every W1 refusal applies). For each outer fold:

1. :func:`~aidatasetkit.optimization.tune` runs on the outer **training** rows
   only -- its own inner folds are drawn from those rows, and the outer test
   rows are never passed to it;
2. the chosen configuration is refitted on all outer training rows and scored
   once on the outer test rows (:func:`fit_and_score`, the trainer's public
   path), together with the task's baseline.

The mean of the outer scores estimates how well the *procedure* -- search,
then fit -- does on unseen rows. The per-fold choices show whether the tuned
values are stable (Cawley and Talbot 2010; Varma and Simon 2006).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from aidatasetkit.core.config import KitConfig
from aidatasetkit.core.exceptions import SearchError
from aidatasetkit.core.types import TaskType
from aidatasetkit.evaluation import metric_direction
from aidatasetkit.optimization.guidance import NestedFacts, nested_guidance
from aidatasetkit.optimization.refit import fit_and_score, without_roles
from aidatasetkit.optimization.search import coerce_method
from aidatasetkit.optimization.space import SpaceLike
from aidatasetkit.optimization.tune import tune
from aidatasetkit.optimization.types import (
    Budget,
    CancelSignal,
    Method,
    NestedCrossValidationResult,
    NestedFold,
    ParameterStability,
)
from aidatasetkit.preprocessing import PreprocessingConfig
from aidatasetkit.profiling.task_detector import UNRESOLVED
from aidatasetkit.validation import FoldOutcome, Strategy, plan_validation
from aidatasetkit.validation.external import resolve_model
from aidatasetkit.validation.runner import resolve_target_profile, without_declared
from aidatasetkit.validation.summary import summarise_metric

__all__ = ["DEFAULT_INNER_SPLITS", "nested_cross_validate"]

#: Inner folds when the caller names none: fewer than the outer 5, because each
#: inner search repeats every trial this many times on already-reduced rows.
DEFAULT_INNER_SPLITS = 3


def nested_cross_validate(
    frame: pd.DataFrame,
    *,
    target: str,
    model: Any,
    space: SpaceLike | None = None,
    method: Method | str = "grid",
    budget: Budget | None = None,
    metric: str | None = None,
    outer: Strategy | str = "auto",
    inner: Strategy | str = "auto",
    outer_splits: int | None = None,
    inner_splits: int | None = DEFAULT_INNER_SPLITS,
    group_column: str | None = None,
    time_column: str | None = None,
    task: TaskType | str | None = None,
    positive_label: Any = UNRESOLVED,
    fixed_params: Mapping[str, Any] | None = None,
    cancel: CancelSignal | None = None,
    config: KitConfig | None = None,
    preprocessing_config: PreprocessingConfig | None = None,
    available_after_outcome: Sequence[str] | None = None,
) -> NestedCrossValidationResult:
    """Estimate a tuned model honestly: search inside each outer training fold.

    Args:
        frame: Features, target, and any group or time column. Read, never modified.
        target, model, space, method, metric, fixed_params, task, positive_label,
            config, preprocessing_config, available_after_outcome: As for
            :func:`~aidatasetkit.optimization.tune`.
        budget: Applies to **each** inner search.
        outer: Outer validation strategy (``"auto"`` asks the advisor).
        inner: Inner validation strategy, drawn on each outer training fold.
        outer_splits: Outer folds (``None``: the advisor's or 5).
        inner_splits: Inner folds (default 3).
        group_column: Kept on one side of every outer and inner fold.
        time_column: Forward-chaining outside and inside.
        cancel: Passed to each inner search and checked between outer folds; a
            cancelled nested run raises instead of returning a partial estimate.

    Raises:
        CrossValidationError: If an outer or inner strategy is invalid.
        SearchError: If cancelled, or if every trial of an inner search failed.
    """
    frame = without_declared(
        frame, target, available_after_outcome, (group_column, time_column)
    )
    settings = config if config is not None else KitConfig()
    chosen = coerce_method(method)
    plan = plan_validation(
        frame, target=target, strategy=outer, n_splits=outer_splits,
        group_column=group_column, time_column=time_column, task=task,
        positive_label=positive_label, config=settings,
    )
    profile = resolve_target_profile(frame, target, task, positive_label, settings)
    resolved = resolve_model(model, profile)
    roles = (group_column, time_column)
    folds: list[NestedFold] = []
    for assignment in plan.folds:
        _refuse_if_cancelled(cancel, len(folds), len(plan.folds))
        outer_train = assignment.take(frame)
        search = tune(
            outer_train, target=target, model=model, space=space, method=chosen,
            budget=budget, metric=metric, strategy=inner, n_splits=inner_splits,
            group_column=group_column, time_column=time_column, task=task,
            positive_label=positive_label, fixed_params=fixed_params,
            compare_to_defaults=False, cancel=cancel, config=settings,
            preprocessing_config=preprocessing_config,
        )
        refit = fit_and_score(
            without_roles(outer_train, roles),
            without_roles(assignment.take(frame, evaluation=True), roles),
            target=target, profile=profile, resolved=resolved,
            model_params=search.model_params, config=settings,
            preprocessing=preprocessing_config,
        )
        folds.append(NestedFold(
            assignment=assignment,
            search=search,
            outer_score=refit.metrics.get(search.metric),
            baseline_score=refit.baseline_metrics.get(search.metric),
        ))
    return _assemble(folds, plan, chosen, inner, inner_splits, time_column, settings)


def _refuse_if_cancelled(cancel: CancelSignal | None, done: int, total: int) -> None:
    if cancel is None:
        return
    fired = cancel.is_set() if hasattr(cancel, "is_set") else bool(cancel())
    if fired:
        raise SearchError(
            f"Nested cross-validation was cancelled after {done} of {total} outer folds. "
            "A partial nested estimate is not reported, because it would not cover "
            "every row."
        )


def stability(folds: Sequence[NestedFold]) -> tuple[ParameterStability, ...]:
    """Per searched parameter: the value each outer fold chose, and how often each won."""
    names = list(dict.fromkeys(name for fold in folds for name in fold.search.best_params))
    result = []
    for name in names:
        chosen = tuple(fold.search.best_params.get(name) for fold in folds)
        counts = Counter(repr(value) for value in chosen)
        top_repr, top_count = counts.most_common(1)[0]
        top = next(value for value in chosen if repr(value) == top_repr)
        result.append(ParameterStability(
            name=name,
            chosen=chosen,
            distinct=len(counts),
            most_common=top,
            most_common_share=top_count / len(chosen),
        ))
    return tuple(result)


def _assemble(
    folds: list[NestedFold],
    plan: Any,
    method: Method,
    inner: Strategy | str,
    inner_splits: int | None,
    time_column: str | None,
    config: KitConfig,
) -> NestedCrossValidationResult:
    first = folds[0].search
    metric = first.metric
    outcomes = [
        FoldOutcome(
            assignment=fold.assignment,
            metrics={metric: fold.outer_score},
            baseline_metrics={metric: fold.baseline_score},
            unavailable={},
            duplicate_rows_across_boundary=0,
        )
        for fold in folds
    ]
    summary = summarise_metric(metric, outcomes, int(config.random_state))
    stable = stability(folds)
    guidance = nested_guidance(NestedFacts(
        model=first.model_name,
        baseline_model=first.baseline_model,
        summary=summary,
        inner_best=[fold.search.best.mean for fold in folds],
        stability=stable,
        smallest_outer_fold=min(len(f.assignment.evaluation_positions) for f in folds),
        direction=metric_direction(metric),
        inner_stops=[fold.search.stop_reason for fold in folds],
        inner_failed=sum(len(fold.search.failed_trials) for fold in folds),
        time_column=time_column,
    ))
    return NestedCrossValidationResult(
        task_type=first.task_type,
        target_name=first.target_name,
        model_name=first.model_name,
        method=method,
        metric=metric,
        outer_plan=plan,
        inner_strategy=str(getattr(inner, "value", inner)),
        inner_splits=inner_splits,
        folds=tuple(folds),
        summary=summary,
        stability=stable,
        baseline_model=first.baseline_model,
        guidance=guidance,
    )
