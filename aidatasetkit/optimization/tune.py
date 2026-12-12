"""Tuning one model: every configuration cross-validated by the validation engine.

The order:

1. check everything that does not depend on a configuration, once, before any
   trial: the folds (``plan_validation``, with all of W1's refusals), the model,
   the metric, the space (every name must be a parameter the model accepts) and
   the fixed parameters;
2. cross-validate the model's default parameters, as the reference a tuned
   gain is judged against (``compare_to_defaults``);
3. hand the space and an objective to :func:`run_search`; the objective is one
   call to :func:`~aidatasetkit.validation.cross_validate`, so preprocessing is
   fitted inside every fold of every trial, and every trial sees the same folds
   (same strategy, same seed);
4. pick the best trial, mark the Pareto set, and word the guidance.

Only the frame passed in is ever read. There is no holdout argument: a final
evaluation is :func:`~aidatasetkit.optimization.holdout.select_then_evaluate`.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.config import KitConfig
from aidatasetkit.core.exceptions import (
    CrossValidationError,
    IncompatibleModelError,
    MissingDependencyError,
    SearchError,
    SearchSpaceError,
    UnknownModelError,
    ValidationTypeError,
)
from aidatasetkit.core.types import TargetProfile, TaskType, jsonable
from aidatasetkit.evaluation import (
    CLASSIFICATION_METRICS,
    DEFAULT_RANKING_METRIC,
    REGRESSION_METRICS,
    MetricDirection,
    metric_direction,
)
from aidatasetkit.models import ModelFactory
from aidatasetkit.optimization.defaults import default_space
from aidatasetkit.optimization.guidance import SearchFacts, oriented, search_guidance
from aidatasetkit.optimization.search import (
    Evaluation,
    SearchLog,
    coerce_method,
    model_bytes,
    pareto_front,
    record_trial,
    run_search,
)
from aidatasetkit.optimization.space import SearchSpace, SpaceLike, coerce_space
from aidatasetkit.optimization.types import (
    Budget,
    CancelSignal,
    Method,
    SearchResult,
    TrialRecord,
)
from aidatasetkit.preprocessing import PreprocessingConfig
from aidatasetkit.profiling.task_detector import UNRESOLVED
from aidatasetkit.validation import SplitPlan, Strategy, cross_validate, plan_validation
from aidatasetkit.validation.external import ResolvedModel, resolve_model
from aidatasetkit.validation.runner import resolve_target_profile, without_declared

__all__ = ["tune"]

#: Errors that belong to the request, not to one configuration: they stop the
#: search instead of being recorded as a failed trial.
FATAL_ERRORS: tuple[type[BaseException], ...] = (
    CrossValidationError,
    IncompatibleModelError,
    MissingDependencyError,
    SearchSpaceError,
    UnknownModelError,
    ValidationTypeError,
)


def tune(
    frame: pd.DataFrame,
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
) -> SearchResult:
    """Search hyper-parameters of one model by cross-validation on ``frame``.

    Args:
        frame: The development rows only: features, target, and any group or
            time column. Read, never modified. Keep a holdout out of it.
        target: The label column.
        model: A registered model name or alias, or an estimator object (then
            ``space`` is required).
        space: A :class:`~aidatasetkit.optimization.SearchSpace` or a mapping of
            parameter name to ``IntRange`` / ``FloatRange`` / ``Categorical`` /
            list. ``None``: the model's default space.
        method: ``"grid"`` (scikit-learn ``ParameterGrid``), ``"random"``
            (``ParameterSampler``, seeded) or ``"bayesian"`` (Optuna TPE, seeded;
            needs ``pip install 'aidatasetkit[optimization]'``).
        budget: Trial and time limits; see :class:`~aidatasetkit.optimization.Budget`.
        metric: The metric to optimise, from the task's policy. ``None``: ``f1``
            for classification, ``rmse`` for regression.
        strategy, n_splits, n_repeats, group_column, time_column, task,
            positive_label: As for :func:`~aidatasetkit.validation.cross_validate`;
            every trial uses the same folds.
        fixed_params: Parameters held constant in every trial (for example
            ``{"max_iter": 2000}``). Must not overlap the space.
        compare_to_defaults: Also cross-validate the model's default parameters,
            so the guidance can say whether tuning gained more than noise.
        cancel: A ``threading.Event`` or a callable returning True; checked
            between trials.
        config: Seed (folds, samplers, models), shuffle and thresholds.
        preprocessing_config: Preparation strategies, as for training.
        available_after_outcome: Columns recorded only after the outcome; left
            out of every trial's inputs, as in ``cross_validate`` (D-141).

    Returns:
        A :class:`~aidatasetkit.optimization.SearchResult`.

    Raises:
        SearchSpaceError: For an unknown parameter or an invalid space.
        CrossValidationError: If the validation strategy is invalid for this data.
        SearchError: If every trial failed, or the search was cancelled first.
        MissingDependencyError: For ``"bayesian"`` without Optuna.
    """
    frame = without_declared(
        frame, target, available_after_outcome, (group_column, time_column)
    )
    settings = config if config is not None else KitConfig()
    request = _Request.build(
        frame, target, model, space, method, budget, metric, task, positive_label,
        fixed_params, settings,
    )
    plan = plan_validation(
        frame, target=target, strategy=strategy, n_splits=n_splits, n_repeats=n_repeats,
        group_column=group_column, time_column=time_column, task=task,
        positive_label=positive_label, config=settings,
    )
    objective = _CrossValidated(
        frame, target, model, request.fixed, request.metric, settings,
        {
            "strategy": strategy, "n_splits": n_splits, "n_repeats": n_repeats,
            "group_column": group_column, "time_column": time_column, "task": task,
            "positive_label": positive_label, "preprocessing_config": preprocessing_config,
        },
    )
    started = time.monotonic()
    seed = int(settings.random_state)
    reference = (
        record_trial(-1, {}, objective, FATAL_ERRORS, seed, time.monotonic)
        if compare_to_defaults else None
    )
    log = run_search(
        request.space, objective, method=request.method, budget=request.budget,
        direction=request.direction, seed=seed, cancel=cancel, fatal=FATAL_ERRORS,
        started_at=started,
    )
    return _assemble(request, log, reference, objective, plan, time.monotonic() - started, seed)


@dataclass(frozen=True, slots=True)
class _Request:
    """Everything checked once, before any trial."""

    target: str
    profile: TargetProfile
    resolved: ResolvedModel
    model_name: str
    space: SearchSpace
    fixed: dict[str, Any]
    method: Method
    budget: Budget
    metric: str
    direction: MetricDirection

    @classmethod
    def build(
        cls,
        frame: pd.DataFrame,
        target: str,
        model: Any,
        space: SpaceLike | None,
        method: Method | str,
        budget: Budget | None,
        metric: str | None,
        task: Any,
        positive_label: Any,
        fixed_params: Mapping[str, Any] | None,
        config: KitConfig,
    ) -> _Request:
        chosen_method = coerce_method(method)
        if budget is not None and not isinstance(budget, Budget):
            raise SearchError(f"budget must be a Budget(...) or None; got {budget!r}.")
        if target not in frame.columns:
            raise CrossValidationError(f"The target {target!r} is not a column of the frame.")
        profile = resolve_target_profile(frame, target, task, positive_label, config)
        resolved = resolve_model(model, profile)
        name, accepted = _identity(model, resolved, profile, config)
        searched = _space(space, name, resolved.external)
        searched.check_names(accepted, name)
        fixed = _fixed(fixed_params, searched, accepted, name)
        chosen_metric = _metric(metric, profile.task_type)
        return cls(
            target=target, profile=profile, resolved=resolved, model_name=name,
            space=searched, fixed=fixed, method=chosen_method,
            budget=budget if budget is not None else Budget(),
            metric=chosen_metric, direction=metric_direction(chosen_metric),
        )


def _identity(
    model: Any, resolved: ResolvedModel, profile: TargetProfile, config: KitConfig
) -> tuple[str, tuple[str, ...]]:
    """The canonical name and the parameter names the model accepts."""
    if resolved.external:
        return resolved.name, tuple(model.get_params(deep=False))
    entry = ModelFactory.registration(model, task=profile.task_type)
    estimator = ModelFactory.create(entry.canonical_name, target=profile, config=config)
    return entry.canonical_name, tuple(estimator.get_params(deep=False))


def _space(space: SpaceLike | None, model: str, external: bool) -> SearchSpace:
    if space is not None:
        return coerce_space(space)
    if external:
        raise SearchSpaceError(
            f"{model} is your own estimator, so the library has no default space for it. "
            "Pass space={'param': [values]} with the parameters you want searched."
        )
    return default_space(model)


def _fixed(
    fixed_params: Mapping[str, Any] | None,
    space: SearchSpace,
    accepted: Sequence[str],
    model: str,
) -> dict[str, Any]:
    fixed = dict(fixed_params or {})
    overlap = sorted(set(fixed) & set(space.names))
    if overlap:
        raise SearchSpaceError(
            f"{overlap} are both searched and fixed. Remove them from fixed_params or "
            "from the space."
        )
    unknown = sorted(set(fixed) - set(accepted))
    if unknown:
        raise SearchSpaceError(
            f"fixed_params {unknown} are not parameters of {model!r}. It accepts: "
            f"{', '.join(sorted(accepted))}."
        )
    return fixed


def _metric(metric: str | None, task_type: TaskType) -> str:
    policy = CLASSIFICATION_METRICS if task_type is TaskType.CLASSIFICATION else REGRESSION_METRICS
    if metric is None:
        return str(DEFAULT_RANKING_METRIC[task_type])
    if metric not in policy:
        raise CrossValidationError(
            f"metric={metric!r}: a {task_type.value} search can optimise one of "
            f"{list(policy)}."
        )
    return str(metric)


@dataclass
class _CrossValidated:
    """The objective: one W1 cross-validation per configuration."""

    frame: pd.DataFrame
    target: str
    model: Any
    fixed: dict[str, Any]
    metric: str
    config: KitConfig
    options: dict[str, Any]
    baseline_model: str = ""
    baseline_mean: float | None = None
    validation: dict[str, Any] = field(default_factory=dict)
    smallest_fold: int | None = None

    def __call__(self, params: dict[str, Any]) -> Evaluation:
        result = cross_validate(
            self.frame, target=self.target, model=self.model,
            model_params={**self.fixed, **params}, metrics=(self.metric,),
            config=self.config, **self.options,
        )
        summary = result.primary
        self.baseline_model = result.baseline_model
        if not self.validation:
            self.validation = result.plan.to_dict()
            self.baseline_mean = summary.baseline_mean
            self.smallest_fold = min(
                len(fold.assignment.evaluation_positions) for fold in result.folds
            )
        if summary.mean is None:
            raise SearchError(
                f"{self.metric} was unavailable in every fold: {'; '.join(result.warnings)}"
            )
        trainings = [fold.training for fold in result.folds if fold.training is not None]
        fits = [t.fit_seconds for t in trainings if t.fit_seconds is not None]
        sizes = [size for t in trainings if (size := model_bytes(t.estimator)) is not None]
        return Evaluation(
            mean=summary.mean,
            std=summary.std,
            fold_scores=summary.values,
            fit_seconds=float(np.mean(fits)) if fits else None,
            model_bytes=float(np.mean(sizes)) if sizes else None,
        )


def _assemble(
    request: _Request,
    log: SearchLog,
    reference: TrialRecord | None,
    objective: _CrossValidated,
    plan: SplitPlan,
    elapsed: float,
    seed: int,
) -> SearchResult:
    best = _best(log.trials, request.direction)
    pareto, objectives = _pareto(log.trials, request.direction)
    guidance = search_guidance(SearchFacts(
        model=request.model_name,
        method=request.method,
        metric=request.metric,
        direction=request.direction,
        space=request.space,
        trials=log.trials,
        best=best,
        reference=reference,
        baseline_model=objective.baseline_model,
        baseline_mean=objective.baseline_mean,
        stop_reason=log.stop_reason,
        pareto_size=len(pareto),
        smallest_fold=objective.smallest_fold,
        time_column=plan.time_column,
    ))
    return SearchResult(
        task_type=request.profile.task_type,
        target_name=str(request.target),
        model_name=request.model_name,
        external_model=request.resolved.external,
        method=request.method,
        sampler=log.sampler,
        metric=request.metric,
        direction=request.direction,
        space=request.space,
        budget=request.budget,
        fixed_params={str(k): jsonable(v) for k, v in request.fixed.items()},
        trials=log.trials,
        best_number=best.number,
        stop_reason=log.stop_reason,
        pareto=pareto,
        pareto_objectives=objectives,
        reference=reference,
        baseline_model=objective.baseline_model,
        baseline_mean=objective.baseline_mean,
        validation=objective.validation or plan.to_dict(),
        seed=seed,
        elapsed_seconds=float(elapsed),
        guidance=guidance,
    )


def _best(trials: Sequence[TrialRecord], direction: MetricDirection) -> TrialRecord:
    """Highest oriented mean; the earliest trial wins a tie."""
    scored = [t for t in trials if t.ok and t.mean is not None]
    return max(scored, key=lambda t: (oriented(direction, float(t.mean or 0.0)), -t.number))


def _pareto(
    trials: Sequence[TrialRecord], direction: MetricDirection
) -> tuple[tuple[int, ...], tuple[str, ...]]:
    """Trial numbers on the (score, fit time, size) front, and the objectives used.

    An objective missing for any scored trial is left out for all of them, so
    every trial is compared on the same axes.
    """
    scored = [t for t in trials if t.ok and t.mean is not None]
    names = ["score"]
    if all(t.fit_seconds is not None for t in scored):
        names.append("fit_seconds")
    if all(t.model_bytes is not None for t in scored):
        names.append("model_bytes")
    points = [
        [-oriented(direction, float(t.mean or 0.0))]
        + ([float(t.fit_seconds or 0.0)] if "fit_seconds" in names else [])
        + ([float(t.model_bytes or 0.0)] if "model_bytes" in names else [])
        for t in scored
    ]
    return tuple(scored[i].number for i in pareto_front(points)), tuple(names)
