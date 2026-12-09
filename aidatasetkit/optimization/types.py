"""Result records of the optimisation engine.

Every record is a frozen dataclass whose ``to_dict()`` is JSON-safe and carries
no data value and no fitted object. The three top-level results state their
``schema``. Parameters are plain JSON values by construction (see
:class:`~aidatasetkit.optimization.space.Categorical`).
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from aidatasetkit.core.exceptions import SearchError
from aidatasetkit.core.types import TaskType
from aidatasetkit.evaluation import MetricDirection
from aidatasetkit.evidence.guidance import Guidance
from aidatasetkit.optimization.space import SearchSpace
from aidatasetkit.training import TrainingResult
from aidatasetkit.validation import FoldAssignment, MetricSummary, SplitPlan

__all__ = [
    "HOLDOUT_SELECTION_SCHEMA",
    "NESTED_CROSS_VALIDATION_SCHEMA",
    "SEARCH_SCHEMA",
    "Budget",
    "CancelSignal",
    "HoldoutSelectionResult",
    "Method",
    "NestedCrossValidationResult",
    "NestedFold",
    "ParameterStability",
    "SearchResult",
    "StopReason",
    "TrialRecord",
    "TrialStatus",
]

SEARCH_SCHEMA = "aidatasetkit.optimization.search/1"
NESTED_CROSS_VALIDATION_SCHEMA = "aidatasetkit.optimization.nested_cross_validation/1"
HOLDOUT_SELECTION_SCHEMA = "aidatasetkit.optimization.holdout_selection/1"

#: A cancellation request: a ``threading.Event`` or a callable returning True
#: to stop. Checked between trials, never inside one.
CancelSignal = Callable[[], bool] | threading.Event


class Method(StrEnum):
    """Search methods, each backed by a library sampler."""

    GRID = "grid"  # sklearn.model_selection.ParameterGrid
    RANDOM = "random"  # sklearn.model_selection.ParameterSampler
    BAYESIAN = "bayesian"  # optuna.samplers.TPESampler (extra "optimization")


class StopReason(StrEnum):
    """Why a search stopped."""

    EXHAUSTED = "exhausted"  # every configuration the method would try was tried
    MAX_TRIALS = "max_trials"  # Budget.max_trials reached first
    MAX_SECONDS = "max_seconds"  # Budget.max_seconds passed (checked between trials)
    CANCELLED = "cancelled"  # the cancel signal fired (checked between trials)


class TrialStatus(StrEnum):
    """Whether a trial produced a score."""

    OK = "ok"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class Budget:
    """Limits of one search.

    Attributes:
        max_trials: Trials at most. ``None``: the whole grid for ``"grid"``,
            :data:`~aidatasetkit.optimization.search.DEFAULT_TRIALS` for
            ``"random"`` and ``"bayesian"``.
        max_seconds: Wall-clock seconds, checked **between** trials: a trial that
            has started is finished, so a search can overrun by one trial. The
            first trial always runs.
    """

    max_trials: int | None = None
    max_seconds: float | None = None

    def __post_init__(self) -> None:
        trials = self.max_trials
        if trials is not None and (
            isinstance(trials, bool) or not isinstance(trials, int) or trials < 1
        ):
            raise SearchError(f"Budget(max_trials={trials!r}): need a whole number >= 1, or None.")
        seconds = self.max_seconds
        if seconds is not None and (
            isinstance(seconds, bool)
            or not isinstance(seconds, (int, float))
            or not math.isfinite(seconds)
            or seconds <= 0
        ):
            raise SearchError(f"Budget(max_seconds={seconds!r}): need a number > 0, or None.")

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {
            "max_trials": self.max_trials,
            "max_seconds": None if self.max_seconds is None else float(self.max_seconds),
        }


@dataclass(frozen=True, slots=True)
class TrialRecord:
    """One configuration, cross-validated, or the reason it could not be.

    Attributes:
        number: 0-based order of the trial; ``-1`` for the reference run with
            the model's default parameters.
        params: The searched parameters only (``fixed_params`` are in the result).
        status: ``ok`` or ``failed``.
        mean: Mean fold score of the primary metric.
        std: Sample standard deviation of the fold scores.
        fold_scores: One score per fold.
        fit_seconds: Mean preprocessing-plus-fit time per fold (observational).
        model_bytes: Mean size of the fitted model's arrays per fold, in bytes --
            a size proxy, see :func:`~aidatasetkit.optimization.search.model_bytes`.
        seconds: Wall-clock time of the whole trial, all folds and the baseline.
        seed: The ``random_state`` the folds and the model used.
        error_type: For a failed trial, the exception class name.
        error_message: For a failed trial, its message (first 500 characters).
    """

    number: int
    params: dict[str, Any]
    status: TrialStatus
    mean: float | None = None
    std: float | None = None
    fold_scores: tuple[float, ...] = ()
    fit_seconds: float | None = None
    model_bytes: float | None = None
    seconds: float = 0.0
    seed: int | None = None
    error_type: str | None = None
    error_message: str | None = None

    @property
    def ok(self) -> bool:
        """Whether the trial produced a score."""
        return self.status is TrialStatus.OK

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {
            "number": self.number,
            "params": dict(self.params),
            "status": self.status.value,
            "mean": self.mean,
            "std": self.std,
            "fold_scores": list(self.fold_scores),
            "fit_seconds": self.fit_seconds,
            "model_bytes": self.model_bytes,
            "seconds": self.seconds,
            "seed": self.seed,
            "error_type": self.error_type,
            "error_message": self.error_message,
        }


@dataclass(frozen=True, slots=True)
class SearchResult:
    """A hyper-parameter search: every trial, the best one, and why it stopped.

    ``best`` is chosen by the mean cross-validated score of :attr:`metric`; ties
    go to the earlier trial. ``pareto`` lists the trials no other trial beats on
    score, fit time and model size at once (G2-OPT-06).
    """

    task_type: TaskType
    target_name: str
    model_name: str
    external_model: bool
    method: Method
    sampler: str
    metric: str
    direction: MetricDirection
    space: SearchSpace
    budget: Budget
    fixed_params: dict[str, Any]
    trials: tuple[TrialRecord, ...]
    best_number: int
    stop_reason: StopReason
    pareto: tuple[int, ...]
    pareto_objectives: tuple[str, ...]
    reference: TrialRecord | None
    baseline_model: str
    baseline_mean: float | None
    validation: dict[str, Any]
    seed: int
    elapsed_seconds: float
    guidance: Guidance

    @property
    def best(self) -> TrialRecord:
        """The best trial."""
        return next(t for t in self.trials if t.number == self.best_number)

    @property
    def best_params(self) -> dict[str, Any]:
        """The searched parameters of the best trial."""
        return dict(self.best.params)

    @property
    def model_params(self) -> dict[str, Any]:
        """Everything to fit the chosen model with: ``fixed_params`` plus ``best_params``."""
        return {**self.fixed_params, **self.best.params}

    @property
    def failed_trials(self) -> tuple[TrialRecord, ...]:
        """The trials that raised."""
        return tuple(t for t in self.trials if not t.ok)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key; no data, no fitted object."""
        return {
            "schema": SEARCH_SCHEMA,
            "task_type": self.task_type.value,
            "target_name": self.target_name,
            "model_name": self.model_name,
            "external_model": self.external_model,
            "method": self.method.value,
            "sampler": self.sampler,
            "metric": self.metric,
            "direction": self.direction.value,
            "space": self.space.to_dict(),
            "budget": self.budget.to_dict(),
            "fixed_params": dict(self.fixed_params),
            "trials": [trial.to_dict() for trial in self.trials],
            "best_number": self.best_number,
            "best_params": self.best_params,
            "stop_reason": self.stop_reason.value,
            "pareto": list(self.pareto),
            "pareto_objectives": list(self.pareto_objectives),
            "reference": None if self.reference is None else self.reference.to_dict(),
            "baseline_model": self.baseline_model,
            "baseline_mean": self.baseline_mean,
            "validation": dict(self.validation),
            "seed": self.seed,
            "elapsed_seconds": self.elapsed_seconds,
            "guidance": self.guidance.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class ParameterStability:
    """What the inner searches chose for one parameter across the outer folds."""

    name: str
    chosen: tuple[Any, ...]
    distinct: int
    most_common: Any
    most_common_share: float

    @property
    def stable(self) -> bool:
        """Whether every outer fold chose the same value."""
        return self.distinct == 1

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {
            "name": self.name,
            "chosen": list(self.chosen),
            "distinct": self.distinct,
            "most_common": self.most_common,
            "most_common_share": self.most_common_share,
            "stable": self.stable,
        }


@dataclass(frozen=True, slots=True)
class NestedFold:
    """One outer fold: the inner search on its training rows, scored on its test rows."""

    assignment: FoldAssignment
    search: SearchResult
    outer_score: float | None
    baseline_score: float | None

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {
            **self.assignment.to_dict(),
            "chosen_params": self.search.best_params,
            "inner_best_mean": self.search.best.mean,
            "outer_score": self.outer_score,
            "baseline_score": self.baseline_score,
            "inner_trials": len(self.search.trials),
            "inner_stop_reason": self.search.stop_reason.value,
            "search": self.search.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class NestedCrossValidationResult:
    """An estimate of the whole procedure "search, then fit" (G2-VAL-06).

    ``summary`` is over the outer-fold scores: each comes from a model whose
    parameters were chosen without its outer test rows.
    """

    task_type: TaskType
    target_name: str
    model_name: str
    method: Method
    metric: str
    outer_plan: SplitPlan
    inner_strategy: str
    inner_splits: int | None
    folds: tuple[NestedFold, ...]
    summary: MetricSummary
    stability: tuple[ParameterStability, ...]
    baseline_model: str
    guidance: Guidance

    @property
    def stable(self) -> bool:
        """Whether every parameter was chosen identically in every outer fold."""
        return all(p.stable for p in self.stability)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key."""
        return {
            "schema": NESTED_CROSS_VALIDATION_SCHEMA,
            "task_type": self.task_type.value,
            "target_name": self.target_name,
            "model_name": self.model_name,
            "method": self.method.value,
            "metric": self.metric,
            "outer_plan": self.outer_plan.to_dict(),
            "inner_strategy": self.inner_strategy,
            "inner_splits": self.inner_splits,
            "folds": [fold.to_dict() for fold in self.folds],
            "summary": self.summary.to_dict(),
            "stability": [p.to_dict() for p in self.stability],
            "stable": self.stable,
            "baseline_model": self.baseline_model,
            "guidance": self.guidance.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class HoldoutSelectionResult:
    """Tuned on development rows only, refitted on all of them, scored once on the holdout.

    ``training`` is the refitted model (preprocessor included), for prediction;
    it is not serialised.
    """

    search: SearchResult
    model_name: str
    model_params: dict[str, Any]
    development_rows: int
    holdout_rows: int
    metric: str
    holdout_metrics: dict[str, float | None]
    holdout_score: float | None
    baseline_holdout_score: float | None
    cv_estimate: float | None
    rows_also_in_development: int | None
    guidance: Guidance
    training: TrainingResult | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key; no data, no fitted object."""
        return {
            "schema": HOLDOUT_SELECTION_SCHEMA,
            "model_name": self.model_name,
            "model_params": dict(self.model_params),
            "development_rows": self.development_rows,
            "holdout_rows": self.holdout_rows,
            "metric": self.metric,
            "holdout_metrics": dict(self.holdout_metrics),
            "holdout_score": self.holdout_score,
            "baseline_holdout_score": self.baseline_holdout_score,
            "cv_estimate": self.cv_estimate,
            "rows_also_in_development": self.rows_also_in_development,
            "search": self.search.to_dict(),
            "guidance": self.guidance.to_dict(),
        }
