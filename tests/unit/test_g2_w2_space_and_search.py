"""G2-OPT-01..04, 06: search spaces, the search loop, budgets, failures and Pareto.

References: the grid and random candidates are compared with scikit-learn's
own ``ParameterGrid`` / ``ParameterSampler`` output; the Bayesian search with
an analytic quadratic whose optimum is known; the Pareto set with a fixed table
whose answer is worked out by hand.
"""

from __future__ import annotations

import sys
import threading

import numpy as np
import pytest
from aidatasetkit.core.exceptions import (
    CrossValidationError,
    MissingDependencyError,
    SearchError,
    SearchSpaceError,
)
from aidatasetkit.evaluation import MetricDirection
from aidatasetkit.models import ModelFactory
from aidatasetkit.optimization import (
    DEFAULT_SPACES,
    Budget,
    Categorical,
    FloatRange,
    IntRange,
    SearchSpace,
    StopReason,
    default_space,
)
from aidatasetkit.optimization.guidance import edge_hits
from aidatasetkit.optimization.search import (
    DEFAULT_TRIALS,
    Evaluation,
    model_bytes,
    pareto_front,
    run_search,
)
from sklearn.model_selection import ParameterGrid, ParameterSampler

# --------------------------------------------------------------------------- #
# Typed search space
# --------------------------------------------------------------------------- #


def test_ranges_list_their_values() -> None:
    assert IntRange(2, 10, step=4).values() == (2, 6, 10)
    assert FloatRange(0.0, 1.0, grid_points=3).values() == (0.0, 0.5, 1.0)
    assert FloatRange(1e-3, 1e1, log=True, grid_points=5).values() == pytest.approx(
        (1e-3, 1e-2, 1e-1, 1.0, 1e1)
    )
    assert Categorical((None, "a", 2)).values() == (None, "a", 2)


@pytest.mark.parametrize(
    "build, needle",
    [
        (lambda: IntRange(5, 1), "low <= high"),
        (lambda: IntRange(1, 10, step=4), "multiple of step"),
        (lambda: IntRange(1.5, 3), "whole numbers"),
        (lambda: FloatRange(1.0, 1.0), "low < high"),
        (lambda: FloatRange(0.0, 1.0, log=True), "low > 0"),
        (lambda: FloatRange(0.0, float("inf")), "finite"),
        (lambda: FloatRange(0.0, 1.0, grid_points=1), ">= 2"),
        (lambda: Categorical(()), "at least one"),
        (lambda: Categorical((object(),)), "None, bool, int"),
        (lambda: Categorical((1, 1)), "repeat"),
        (lambda: SearchSpace({}), "empty"),
        (lambda: SearchSpace({"C": 3}), "not a range"),
    ],
)
def test_invalid_ranges_are_refused_with_the_fix(build, needle) -> None:
    with pytest.raises(SearchSpaceError, match=needle):
        build()


def test_a_list_stands_for_categorical_and_sizes_are_counted() -> None:
    space = SearchSpace({"a": [1, 2], "b": IntRange(0, 4, step=2)})
    assert isinstance(space.dimensions["a"], Categorical)
    assert space.size == 6 and space.grid_size == 6 and space.is_finite
    continuous = SearchSpace({"a": [1, 2], "c": FloatRange(0.0, 1.0, grid_points=4)})
    assert continuous.size is None and continuous.grid_size == 8


def test_the_grid_is_sklearn_parameter_grid() -> None:
    space = SearchSpace({"b": [1, 2], "a": ["x", "y", "z"]})
    assert space.grid() == list(ParameterGrid({"b": [1, 2], "a": ["x", "y", "z"]}))


def test_random_candidates_are_sklearn_parameter_sampler_with_the_seed() -> None:
    from scipy.stats import loguniform

    space = SearchSpace({"C": FloatRange(1e-3, 1e2, log=True), "k": IntRange(1, 5)})
    expected = list(
        ParameterSampler({"C": loguniform(1e-3, 1e2), "k": [1, 2, 3, 4, 5]}, n_iter=7,
                         random_state=11)
    )
    drawn = space.sample(7, 11)
    assert [d["k"] for d in drawn] == [e["k"] for e in expected]
    assert [d["C"] for d in drawn] == pytest.approx([e["C"] for e in expected])
    assert all(type(d["C"]) is float and type(d["k"]) is int for d in drawn)


def test_a_finite_space_caps_random_sampling_at_its_size() -> None:
    space = SearchSpace({"a": [1, 2, 3]})
    drawn = space.sample(50, 0)
    assert sorted(d["a"] for d in drawn) == [1, 2, 3]


def test_unknown_parameters_are_refused_with_a_suggestion() -> None:
    space = SearchSpace({"max_dept": [2, 3]})
    accepted = ModelFactory.create("decision_tree_classifier").get_params(deep=False)
    with pytest.raises(SearchSpaceError, match="Did you mean 'max_depth'"):
        space.check_names(accepted, "decision_tree_classifier")


@pytest.mark.parametrize("name", sorted(DEFAULT_SPACES))
def test_every_default_space_names_real_parameters_of_its_model(name: str) -> None:
    space = default_space(name)
    # Built from the strategy without the availability check, so the spaces of
    # optional-backend models (the W7 PyTorch MLP) are checked without torch too.
    accepted = ModelFactory.registration(name).strategy_type().build().get_params(deep=False)
    space.check_names(accepted, name)
    assert space.grid_size <= 16


def test_every_registered_supervised_model_has_a_default_or_a_reason() -> None:
    for entry in ModelFactory.catalog(include_unavailable=False):
        if entry["task_type"] == "clustering":
            continue
        name = entry["canonical_name"]
        if name in DEFAULT_SPACES:
            continue
        with pytest.raises(SearchSpaceError, match="no default search space"):
            default_space(name)


def test_edges_are_detected_per_kind() -> None:
    space = SearchSpace({
        "i": IntRange(1, 9, step=2),
        "f": FloatRange(1e-3, 1e3, log=True),
        "c": Categorical((1, 5, 20)),
        "s": Categorical(("a", "b", "c")),
    })
    hits = edge_hits(space, {"i": 9, "f": 1.05e-3, "c": 5, "s": "a"})
    assert hits == [("i", "upper", 9), ("f", "lower", 1.05e-3)]
    assert edge_hits(space, {"i": 5, "f": 1.0, "c": 20, "s": "c"}) == [("c", "upper", 20)]


# --------------------------------------------------------------------------- #
# Budget
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "kwargs", [{"max_trials": 0}, {"max_trials": 2.5}, {"max_trials": True},
               {"max_seconds": 0}, {"max_seconds": float("nan")}, {"max_seconds": "5"}]
)
def test_invalid_budgets_are_refused(kwargs) -> None:
    with pytest.raises(SearchError, match="Budget"):
        Budget(**kwargs)


# --------------------------------------------------------------------------- #
# The search loop with analytic objectives
# --------------------------------------------------------------------------- #


def _quadratic(params: dict) -> Evaluation:
    """Maximum 0 at x = 1.5, y = -2."""
    return Evaluation(mean=-((params["x"] - 1.5) ** 2) - (params["y"] + 2.0) ** 2)


_PLANE = SearchSpace({"x": FloatRange(-5.0, 5.0), "y": FloatRange(-5.0, 5.0)})


def test_grid_tries_every_configuration_and_reports_exhausted() -> None:
    space = SearchSpace({"x": [0.0, 1.5, 3.0], "y": IntRange(-3, -1)})
    log = run_search(space, _quadratic, method="grid")
    assert [t.params for t in log.trials] == space.grid()
    assert log.stop_reason is StopReason.EXHAUSTED
    best = max(log.trials, key=lambda t: t.mean)
    assert best.params == {"x": 1.5, "y": -2}


def test_grid_honours_max_trials() -> None:
    space = SearchSpace({"x": [0.0, 1.5, 3.0], "y": IntRange(-3, -1)})
    log = run_search(space, _quadratic, method="grid", budget=Budget(max_trials=4))
    assert len(log.trials) == 4 and log.stop_reason is StopReason.MAX_TRIALS


def test_random_stays_within_budget_and_is_reproducible() -> None:
    first = run_search(_PLANE, _quadratic, method="random", budget=Budget(max_trials=6), seed=3)
    again = run_search(_PLANE, _quadratic, method="random", budget=Budget(max_trials=6), seed=3)
    other = run_search(_PLANE, _quadratic, method="random", budget=Budget(max_trials=6), seed=4)
    assert len(first.trials) == 6 and first.stop_reason is StopReason.MAX_TRIALS
    assert [t.params for t in first.trials] == [t.params for t in again.trials]
    assert [t.params for t in first.trials] != [t.params for t in other.trials]
    assert all(t.seed == 3 for t in first.trials)


def test_random_without_a_trial_budget_uses_the_documented_default() -> None:
    log = run_search(_PLANE, _quadratic, method="random")
    assert len(log.trials) == DEFAULT_TRIALS


def test_random_over_a_small_finite_space_is_exhausted() -> None:
    log = run_search(SearchSpace({"x": [1.5, 0.0], "y": [-2]}), _quadratic, method="random",
                     budget=Budget(max_trials=10))
    assert len(log.trials) == 2 and log.stop_reason is StopReason.EXHAUSTED


def test_bayesian_finds_the_optimum_of_a_known_quadratic() -> None:
    pytest.importorskip("optuna")
    log = run_search(_PLANE, _quadratic, method="bayesian", budget=Budget(max_trials=60),
                     seed=0)
    best = max(log.trials, key=lambda t: t.mean)
    assert abs(best.params["x"] - 1.5) < 0.5 and abs(best.params["y"] + 2.0) < 0.5
    assert log.sampler == "optuna.samplers.TPESampler"
    assert log.stop_reason is StopReason.MAX_TRIALS and len(log.trials) == 60
    again = run_search(_PLANE, _quadratic, method="bayesian", budget=Budget(max_trials=60),
                       seed=0)
    assert [t.params for t in again.trials] == [t.params for t in log.trials]


def test_bayesian_minimises_a_lower_is_better_score_and_survives_failures() -> None:
    pytest.importorskip("optuna")

    def loss(params: dict) -> Evaluation:
        if params["x"] > 4.0:
            raise ValueError("diverged")
        return Evaluation(mean=(params["x"] - 1.0) ** 2)

    log = run_search(SearchSpace({"x": FloatRange(-5.0, 5.0)}), loss, method="bayesian",
                     budget=Budget(max_trials=40), direction=MetricDirection.LOWER_IS_BETTER)
    best = min((t for t in log.trials if t.ok), key=lambda t: t.mean)
    assert abs(best.params["x"] - 1.0) < 0.5


def test_bayesian_without_optuna_names_the_extra(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "optuna", None)
    with pytest.raises(MissingDependencyError, match=r"aidatasetkit\[optimization\]"):
        run_search(_PLANE, _quadratic, method="bayesian", budget=Budget(max_trials=2))


def test_an_unknown_method_is_refused() -> None:
    with pytest.raises(SearchError, match="Unknown search method"):
        run_search(_PLANE, _quadratic, method="genetic")


# --------------------------------------------------------------------------- #
# Budgets, cancellation and failures (G2-OPT-04)
# --------------------------------------------------------------------------- #


class _Clock:
    """A clock that moves one second per objective call, so time is exact."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def objective(self, params: dict) -> Evaluation:
        self.now += 1.0
        return _quadratic(params)


def test_the_time_budget_is_checked_between_trials() -> None:
    clock = _Clock()
    log = run_search(_PLANE, clock.objective, method="random",
                     budget=Budget(max_trials=50, max_seconds=2.5), clock=clock)
    assert len(log.trials) == 3 and log.stop_reason is StopReason.MAX_SECONDS
    assert [t.seconds for t in log.trials] == [1.0, 1.0, 1.0]


def test_the_first_trial_always_runs_even_past_the_time_budget() -> None:
    clock = _Clock()
    clock.now = 100.0
    log = run_search(_PLANE, clock.objective, method="random",
                     budget=Budget(max_trials=5, max_seconds=1.0), clock=clock, started_at=0.0)
    assert len(log.trials) == 1 and log.stop_reason is StopReason.MAX_SECONDS


def test_cancellation_by_event_and_by_callable() -> None:
    event = threading.Event()

    def objective(params: dict) -> Evaluation:
        event.set()
        return _quadratic(params)

    log = run_search(_PLANE, objective, method="random", budget=Budget(max_trials=9),
                     cancel=event)
    assert len(log.trials) == 1 and log.stop_reason is StopReason.CANCELLED
    calls = iter([False, False, True])
    log = run_search(_PLANE, _quadratic, method="random", budget=Budget(max_trials=9),
                     cancel=lambda: next(calls))
    assert len(log.trials) == 2 and log.stop_reason is StopReason.CANCELLED


def test_cancelled_before_any_trial_is_an_error_not_an_empty_result() -> None:
    with pytest.raises(SearchError, match="before any trial"):
        run_search(_PLANE, _quadratic, cancel=lambda: True, method="random")


def test_failed_trials_are_recorded_and_the_search_continues() -> None:
    def objective(params: dict) -> Evaluation:
        if params["x"] == 0.0:
            raise ValueError("x must not be zero")
        return _quadratic(params)

    space = SearchSpace({"x": [0.0, 1.5], "y": [-2.0]})
    log = run_search(space, objective, method="grid")
    failed, ok = log.trials
    assert failed.status.value == "failed" and failed.mean is None
    assert failed.error_type == "ValueError" and "must not be zero" in failed.error_message
    assert ok.ok and ok.mean == 0.0


def test_all_trials_failing_raises_a_typed_error() -> None:
    def objective(params: dict) -> Evaluation:
        raise RuntimeError("broken backend")

    with pytest.raises(SearchError, match="All 2 trial.*RuntimeError: broken backend"):
        run_search(SearchSpace({"x": [1, 2]}), objective)


def test_fatal_errors_stop_the_search_instead_of_failing_a_trial() -> None:
    def objective(params: dict) -> Evaluation:
        raise CrossValidationError("bad strategy")

    with pytest.raises(CrossValidationError):
        run_search(SearchSpace({"x": [1, 2]}), objective, fatal=(CrossValidationError,))


# --------------------------------------------------------------------------- #
# Pareto set (G2-OPT-06) and the size proxy
# --------------------------------------------------------------------------- #


def test_pareto_front_on_a_fixed_table() -> None:
    # (negated score, fit seconds, bytes); all minimised.
    table = [
        (-0.90, 2.0, 100),  # 0: best score -> on the front
        (-0.85, 1.0, 100),  # 1: faster, slightly worse -> on the front
        (-0.85, 1.0, 50),   # 2: dominates 1 (same score and time, smaller)
        (-0.80, 3.0, 200),  # 3: dominated by 0
        (-0.70, 0.5, 400),  # 4: fastest -> on the front
        (-0.90, 2.0, 100),  # 5: copy of 0 -> kept with it
    ]
    assert pareto_front(table) == (0, 2, 4, 5)
    assert pareto_front([(1.0, 1.0), (2.0, 0.0), (0.0, 2.0), (2.0, 2.0)]) == (0, 1, 2)
    assert pareto_front([]) == ()


def test_model_bytes_grows_with_model_size() -> None:
    from sklearn.tree import DecisionTreeClassifier

    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(200, 3)), rng.integers(0, 2, 200)
    shallow = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y)
    deep = DecisionTreeClassifier(random_state=0).fit(X, y)
    assert 0 < model_bytes(shallow) < model_bytes(deep)
    assert model_bytes(object()) is None
