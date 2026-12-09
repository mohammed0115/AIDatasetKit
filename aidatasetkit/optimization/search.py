"""The search loop: ask a sampler for a configuration, score it, record it.

What this module does:

* asks the method's library sampler for candidates -- scikit-learn's
  ``ParameterGrid`` (grid), ``ParameterSampler`` (random, seeded) or Optuna's
  ``TPESampler`` through ``study.ask`` / ``study.tell`` (Bayesian, seeded);
* enforces the budget (trials, seconds) and the cancel signal **between**
  trials, and records why the search stopped;
* records a trial that raises as ``failed``, with its error class and message,
  and carries on -- a search fails as a whole only when no trial succeeded;
* marks the Pareto set over (score, fit time, model size) (G2-OPT-06).

What it does not do: score anything itself. The objective is a callable handed
in by :func:`~aidatasetkit.optimization.tune.tune` (cross-validation through the
validation engine) or by a test (an analytic function).
"""

from __future__ import annotations

import threading
import time
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from aidatasetkit.core.exceptions import MissingDependencyError, SearchError
from aidatasetkit.evaluation import MetricDirection
from aidatasetkit.optimization.space import SearchSpace
from aidatasetkit.optimization.types import (
    Budget,
    CancelSignal,
    Method,
    StopReason,
    TrialRecord,
    TrialStatus,
)

__all__ = [
    "DEFAULT_TRIALS",
    "Evaluation",
    "SearchLog",
    "coerce_method",
    "model_bytes",
    "pareto_front",
    "record_trial",
    "run_search",
]

#: Trials for ``"random"`` and ``"bayesian"`` when the budget names none.
DEFAULT_TRIALS = 20

#: Install command named by the error when Optuna is missing.
OPTUNA_INSTALL = "pip install 'aidatasetkit[optimization]'"

_SAMPLERS = {
    Method.GRID: "sklearn.model_selection.ParameterGrid",
    Method.RANDOM: "sklearn.model_selection.ParameterSampler",
    Method.BAYESIAN: "optuna.samplers.TPESampler",
}


@dataclass(frozen=True, slots=True)
class Evaluation:
    """What an objective returns for one configuration."""

    mean: float
    std: float | None = None
    fold_scores: tuple[float, ...] = ()
    fit_seconds: float | None = None
    model_bytes: float | None = None


@dataclass(frozen=True, slots=True)
class SearchLog:
    """The raw outcome of :func:`run_search`."""

    trials: tuple[TrialRecord, ...]
    stop_reason: StopReason
    sampler: str
    planned: int


def coerce_method(method: Method | str) -> Method:
    """Return the :class:`Method` named by ``method``, or refuse."""
    try:
        return Method(str(method).strip().lower())
    except ValueError:
        raise SearchError(
            f"Unknown search method {method!r}. Choose one of {[m.value for m in Method]}."
        ) from None


def run_search(
    space: SearchSpace,
    objective: Callable[[dict[str, Any]], Evaluation],
    *,
    method: Method | str = Method.GRID,
    budget: Budget | None = None,
    direction: MetricDirection = MetricDirection.HIGHER_IS_BETTER,
    seed: int = 0,
    cancel: CancelSignal | None = None,
    fatal: tuple[type[BaseException], ...] = (),
    started_at: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> SearchLog:
    """Search ``space`` with ``method``, scoring each configuration with ``objective``.

    Args:
        space: The parameters to search.
        objective: Scores one configuration. An exception it raises marks that
            trial failed -- unless it is one of ``fatal``, which stops the search.
        method: ``"grid"``, ``"random"`` or ``"bayesian"``.
        budget: Trial and time limits.
        direction: Whether a higher or a lower score is better (Optuna needs it).
        seed: Seed of the random and Bayesian samplers.
        cancel: Checked before every trial.
        fatal: Exception types that are a property of the request, not of one
            configuration, and so must not be recorded as a failed trial.
        started_at: ``clock()`` value at which the time budget started (default:
            now); lets a caller count work it did before the search.
        clock: Monotonic clock, replaceable in tests.

    Raises:
        SearchError: If cancelled before any trial, or if every trial failed.
        MissingDependencyError: For ``"bayesian"`` without Optuna.
    """
    chosen = coerce_method(method)
    limits = budget if budget is not None else Budget()
    proposer = _proposer(space, chosen, limits, direction, seed)
    start = clock() if started_at is None else started_at
    trials: list[TrialRecord] = []
    stop = StopReason.EXHAUSTED
    with proposer:
        while True:
            reason = _should_stop(len(trials), proposer, limits, cancel, clock() - start)
            if reason is not None:
                stop = reason
                break
            params = proposer.ask()
            record = record_trial(len(trials), params, objective, fatal, seed, clock)
            proposer.tell(record)
            trials.append(record)
    _require_a_success(trials, stop)
    return SearchLog(tuple(trials), stop, _SAMPLERS[chosen], proposer.planned)


def _should_stop(
    done: int,
    proposer: _Proposer,
    budget: Budget,
    cancel: CancelSignal | None,
    elapsed: float,
) -> StopReason | None:
    if _cancelled(cancel):
        return StopReason.CANCELLED
    if done >= proposer.planned:
        return proposer.end_reason
    if done and budget.max_seconds is not None and elapsed >= budget.max_seconds:
        return StopReason.MAX_SECONDS
    return None


def _cancelled(cancel: CancelSignal | None) -> bool:
    if cancel is None:
        return False
    if isinstance(cancel, threading.Event):
        return cancel.is_set()
    return bool(cancel())


def record_trial(
    number: int,
    params: dict[str, Any],
    objective: Callable[[dict[str, Any]], Evaluation],
    fatal: tuple[type[BaseException], ...],
    seed: int,
    clock: Callable[[], float],
) -> TrialRecord:
    """Run ``objective`` on ``params`` once and record the outcome as a trial.

    An exception in ``fatal`` propagates; any other is recorded as a failed
    trial with its class name and message.
    """
    began = clock()
    try:
        outcome = objective(dict(params))
    except fatal:
        raise
    except Exception as error:  # noqa: BLE001 - recorded, not swallowed: see module docstring
        return TrialRecord(
            number=number,
            params=dict(params),
            status=TrialStatus.FAILED,
            seconds=float(clock() - began),
            seed=seed,
            error_type=type(error).__name__,
            error_message=str(error)[:500],
        )
    return TrialRecord(
        number=number,
        params=dict(params),
        status=TrialStatus.OK,
        mean=float(outcome.mean),
        std=None if outcome.std is None else float(outcome.std),
        fold_scores=tuple(float(v) for v in outcome.fold_scores),
        fit_seconds=outcome.fit_seconds,
        model_bytes=outcome.model_bytes,
        seconds=float(clock() - began),
        seed=seed,
    )


def _require_a_success(trials: Sequence[TrialRecord], stop: StopReason) -> None:
    if not trials:
        raise SearchError(
            f"The search stopped ({stop.value}) before any trial ran, so there is no "
            "result to report."
        )
    if not any(trial.ok for trial in trials):
        first = trials[0]
        raise SearchError(
            f"All {len(trials)} trial(s) failed; none produced a score. The first failed "
            f"with {first.error_type}: {first.error_message}"
        )


# --------------------------------------------------------------------------- #
# Proposers: one per method, each a thin wrapper over the library sampler
# --------------------------------------------------------------------------- #


class _Proposer:
    """Hands out candidates in order; ``tell`` reports each outcome back."""

    planned: int
    end_reason: StopReason

    def __enter__(self) -> _Proposer:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def ask(self) -> dict[str, Any]:
        raise NotImplementedError

    def tell(self, record: TrialRecord) -> None:
        return None


class _ListProposer(_Proposer):
    """Grid and random search: the sampler's whole list is drawn up front."""

    def __init__(self, candidates: list[dict[str, Any]], limit: int | None) -> None:
        self._candidates = candidates
        self.planned = len(candidates) if limit is None else min(limit, len(candidates))
        self.end_reason = (
            StopReason.EXHAUSTED if self.planned == len(candidates) else StopReason.MAX_TRIALS
        )
        self._next = 0

    def ask(self) -> dict[str, Any]:
        params = self._candidates[self._next]
        self._next += 1
        return params


class _OptunaProposer(_Proposer):
    """Bayesian search: Optuna's TPE sampler through the ask/tell interface."""

    def __init__(self, space: SearchSpace, planned: int, direction: MetricDirection, seed: int):
        optuna = _import_optuna()
        self._optuna = optuna
        self._distributions = space.optuna_distributions()
        self.planned = planned
        self.end_reason = StopReason.MAX_TRIALS
        self._verbosity: int | None = None
        self._study: Any = None
        self._direction = (
            "maximize" if direction is MetricDirection.HIGHER_IS_BETTER else "minimize"
        )
        self._seed = seed
        self._trial: Any = None

    def __enter__(self) -> _OptunaProposer:
        # Optuna logs every trial at INFO by default; quiet it for the duration
        # of this search only, and restore the caller's setting afterwards.
        self._verbosity = self._optuna.logging.get_verbosity()
        self._optuna.logging.set_verbosity(self._optuna.logging.WARNING)
        self._study = self._optuna.create_study(
            direction=self._direction,
            sampler=self._optuna.samplers.TPESampler(seed=self._seed),
        )
        return self

    def __exit__(self, *exc: object) -> None:
        if self._verbosity is not None:
            self._optuna.logging.set_verbosity(self._verbosity)

    def ask(self) -> dict[str, Any]:
        self._trial = self._study.ask(self._distributions)
        return {name: self._trial.params[name] for name in self._distributions}

    def tell(self, record: TrialRecord) -> None:
        if record.ok:
            self._study.tell(self._trial, record.mean)
        else:
            self._study.tell(self._trial, state=self._optuna.trial.TrialState.FAIL)


def _import_optuna() -> Any:
    try:
        import optuna
    except ImportError:
        raise MissingDependencyError(
            "method='bayesian' uses Optuna's TPE sampler, and the 'optuna' package is "
            f"not installed. Install it with: {OPTUNA_INSTALL} -- or use "
            "method='random' or 'grid', which need nothing extra."
        ) from None
    return optuna


def _proposer(
    space: SearchSpace,
    method: Method,
    budget: Budget,
    direction: MetricDirection,
    seed: int,
) -> _Proposer:
    if method is Method.GRID:
        return _ListProposer(space.grid(), budget.max_trials)
    trials = budget.max_trials if budget.max_trials is not None else DEFAULT_TRIALS
    if method is Method.RANDOM:
        candidates = space.sample(trials, seed)
        proposer = _ListProposer(candidates, None)
        if space.size is None or trials < space.size:
            proposer.end_reason = StopReason.MAX_TRIALS
        return proposer
    return _OptunaProposer(space, trials, direction, seed)


# --------------------------------------------------------------------------- #
# Trade-off report (G2-OPT-06)
# --------------------------------------------------------------------------- #


def pareto_front(points: Sequence[Sequence[float]]) -> tuple[int, ...]:
    """Indices of the points no other point dominates; every objective is minimised.

    ``a`` dominates ``b`` when ``a`` is no worse on every objective and strictly
    better on at least one. Identical points do not dominate each other, so all
    copies of a non-dominated point are kept. O(n^2) pairwise comparison, which
    is exact and ample for the tens to hundreds of trials of a search; no
    library offers this for plain lists (D-096).
    """
    table = np.asarray(points, dtype="float64")
    if table.size == 0:
        return ()
    keep = []
    for index, row in enumerate(table):
        no_worse = np.all(table <= row, axis=1)
        better = np.any(table < row, axis=1)
        if not np.any(no_worse & better):
            keep.append(index)
    return tuple(keep)


def model_bytes(estimator: Any) -> int | None:
    """Bytes held in NumPy arrays reachable from a fitted estimator: a size proxy.

    Walks the estimator's attributes (and their state, for scikit-learn's
    Cython trees) and sums ``ndarray.nbytes``. It is a proxy for "how big is
    this model", comparable across configurations of one model -- deeper trees,
    more neighbours stored, more estimators all grow it -- not an exact
    in-memory or on-disk size. ``None`` when nothing could be measured.
    """
    seen: set[int] = set()
    total = _array_bytes(estimator, seen, depth=0)
    return total if total > 0 else None


_MAX_DEPTH = 8
_SKIP = (str, bytes, int, float, bool, complex, type(None), type, types.ModuleType)


def _array_bytes(value: Any, seen: set[int], depth: int) -> int:
    if depth > _MAX_DEPTH or isinstance(value, _SKIP) or id(value) in seen:
        return 0
    if isinstance(value, (types.FunctionType, types.MethodType, types.BuiltinFunctionType)):
        return 0
    seen.add(id(value))
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            return sum(_array_bytes(item, seen, depth + 1) for item in value.ravel())
        return int(value.nbytes)
    if isinstance(value, Mapping):
        return sum(_array_bytes(item, seen, depth + 1) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_array_bytes(item, seen, depth + 1) for item in value)
    state = _state(value)
    return sum(_array_bytes(item, seen, depth + 1) for item in state.values())


def _state(value: Any) -> dict[str, Any]:
    try:
        state = value.__getstate__()
    except Exception:  # noqa: BLE001 - an object that cannot describe itself adds nothing
        return {}
    return state if isinstance(state, dict) else {}
