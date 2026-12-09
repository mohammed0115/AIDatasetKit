"""G2-OPT-01..06 end to end: tune() over the W1 cross-validation engine.

The reference for every grid score is an independent loop calling
scikit-learn's splitter, estimator and metric directly.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from aidatasetkit.core.config import KitConfig
from aidatasetkit.core.exceptions import (
    CrossValidationError,
    IncompatibleModelError,
    SearchError,
    SearchSpaceError,
)
from aidatasetkit.optimization import (
    SEARCH_SCHEMA,
    Budget,
    FloatRange,
    IntRange,
    SearchResult,
    StopReason,
    tune,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def _churn(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"tenure": rng.normal(30, 10, n), "spend": rng.normal(100, 20, n)})
    score = -(frame["tenure"] - 30) / 10 + rng.normal(scale=0.7, size=n)
    frame["churn"] = np.where(score > 0.0, "yes", "no")
    return frame


def _manual_f1(frame: pd.DataFrame, make) -> float:
    X, y = frame[["tenure", "spend"]].to_numpy(), frame["churn"].to_numpy()
    scores = []
    for train, test in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
        model = make().fit(X[train], y[train])
        scores.append(f1_score(y[test], model.predict(X[test]), pos_label="yes"))
    return float(np.mean(scores))


# --------------------------------------------------------------------------- #
# G2-OPT-01: grid best equals an exhaustive manual scikit-learn loop
# --------------------------------------------------------------------------- #


def test_grid_scores_and_best_equal_an_exhaustive_manual_loop_logistic() -> None:
    frame = _churn()
    grid = [0.003, 0.01, 0.1, 1.0]
    result = tune(frame, target="churn", model="logistic_regression", space={"C": grid},
                  strategy="stratified", positive_label="yes")

    def scaled(c: float):
        class _Scaled:
            def fit(self, X, y):
                self.scaler = StandardScaler().fit(X)
                self.model = LogisticRegression(C=c, max_iter=1000, random_state=42)
                self.model.fit(self.scaler.transform(X), y)
                return self

            def predict(self, X):
                return self.model.predict(self.scaler.transform(X))

        return _Scaled

    manual = {c: _manual_f1(frame, scaled(c)) for c in grid}
    assert [t.mean for t in result.trials] == pytest.approx([manual[c] for c in grid], abs=1e-12)
    assert result.best_params == {"C": max(grid, key=lambda c: (manual[c], -grid.index(c)))}
    assert result.stop_reason is StopReason.EXHAUSTED
    assert result.sampler == "sklearn.model_selection.ParameterGrid"


def test_grid_over_two_parameters_follows_parameter_grid_and_matches_manual() -> None:
    frame = _churn()
    space = {"max_depth": [1, 2, 4], "min_samples_leaf": [1, 10]}
    result = tune(frame, target="churn", model="decision_tree_classifier", space=space,
                  strategy="stratified", positive_label="yes", compare_to_defaults=False)
    order = list(ParameterGrid(space))
    assert [t.params for t in result.trials] == order
    manual = [
        _manual_f1(frame, lambda p=p: DecisionTreeClassifier(random_state=42, **p))
        for p in order
    ]
    assert [t.mean for t in result.trials] == pytest.approx(manual, abs=1e-12)
    best = max(range(len(order)), key=lambda i: (manual[i], -i))
    assert result.best_params == order[best]
    assert result.reference is None


# --------------------------------------------------------------------------- #
# G2-OPT-02/03 through tune
# --------------------------------------------------------------------------- #


def test_random_tune_is_reproducible_and_within_budget() -> None:
    frame = _churn()
    kwargs = dict(target="churn", model="logistic_regression", method="random",
                  budget=Budget(max_trials=3), strategy="stratified", compare_to_defaults=False)
    first = tune(frame, **kwargs)
    again = tune(frame, **kwargs)
    other = tune(frame, config=KitConfig(random_state=7), **kwargs)
    assert len(first.trials) == 3 and first.stop_reason is StopReason.MAX_TRIALS
    assert [t.params for t in first.trials] == [t.params for t in again.trials]
    assert [t.mean for t in first.trials] == [t.mean for t in again.trials]
    assert [t.params for t in first.trials] != [t.params for t in other.trials]
    low, high = 1e-3, 1e2
    assert all(low <= t.params["C"] <= high for t in first.trials)


def test_bayesian_tune_runs_through_optuna_when_installed() -> None:
    pytest.importorskip("optuna")
    result = tune(_churn(), target="churn", model="logistic_regression", method="bayesian",
                  budget=Budget(max_trials=4), strategy="stratified", compare_to_defaults=False)
    assert len(result.trials) == 4 and result.sampler == "optuna.samplers.TPESampler"
    assert all(t.ok for t in result.trials)


# --------------------------------------------------------------------------- #
# G2-OPT-04: failures, budgets, cancellation
# --------------------------------------------------------------------------- #


def test_a_configuration_the_estimator_rejects_is_a_recorded_failure() -> None:
    result = tune(_churn(), target="churn", model="logistic_regression",
                  space={"C": [1.0, -1.0]}, strategy="stratified")
    good, bad = result.trials
    assert good.ok and not bad.ok
    assert bad.error_type == "InvalidParameterError" and "C" in bad.error_message
    assert result.best_params == {"C": 1.0}
    assert result.failed_trials == (bad,)
    assert any("1 of 2 trial(s) failed" in c for c in result.guidance.caveats)


def test_every_configuration_failing_raises() -> None:
    with pytest.raises(SearchError, match="All 2 trial"):
        tune(_churn(), target="churn", model="logistic_regression",
             space={"C": [-1.0, -2.0]}, strategy="stratified", compare_to_defaults=False)


def test_the_time_budget_stops_a_real_search() -> None:
    result = tune(_churn(), target="churn", model="logistic_regression",
                  budget=Budget(max_seconds=0.01), strategy="stratified")
    assert len(result.trials) == 1 and result.stop_reason is StopReason.MAX_SECONDS
    assert any("time budget" in c for c in result.guidance.caveats)


def test_cancel_between_trials() -> None:
    calls = iter([False, False, True])
    result = tune(_churn(), target="churn", model="logistic_regression", strategy="stratified",
                  cancel=lambda: next(calls), compare_to_defaults=False)
    assert len(result.trials) == 2 and result.stop_reason is StopReason.CANCELLED


# --------------------------------------------------------------------------- #
# Refusals before any trial
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "kwargs, error, needle",
    [
        ({"space": {"C_value": [1.0]}}, SearchSpaceError, "does not accept"),
        ({"space": {"C": [1.0]}, "fixed_params": {"C": 2.0}}, SearchSpaceError,
         "both searched and fixed"),
        ({"fixed_params": {"nope": 1}}, SearchSpaceError, "not parameters"),
        ({"model": "linear_regression"}, IncompatibleModelError, ""),
        ({"model": "dummy_classifier"}, SearchSpaceError, "baseline"),
        ({"metric": "rmse"}, CrossValidationError, "can optimise one of"),
        ({"strategy": "stratified", "n_splits": 500}, CrossValidationError, "n_splits"),
        ({"method": "annealing"}, SearchError, "Unknown search method"),
        ({"budget": 5}, SearchError, "Budget"),
    ],
)
def test_refusals_happen_before_any_trial(kwargs, error, needle) -> None:
    call = {"target": "churn", "model": "logistic_regression", "strategy": "stratified"}
    call.update(kwargs)
    with pytest.raises(error, match=needle):
        tune(_churn(), **call)


def test_an_external_estimator_needs_a_space_and_is_checked_against_its_params() -> None:
    mine = LogisticRegression(max_iter=1000)
    with pytest.raises(SearchSpaceError, match="your own estimator"):
        tune(_churn(), target="churn", model=mine, strategy="stratified")
    result = tune(_churn(), target="churn", model=mine, space={"C": [0.1, 1.0]},
                  strategy="stratified", compare_to_defaults=False)
    assert result.external_model and result.model_name == "external_LogisticRegression"
    assert mine.get_params()["C"] == 1.0 and not hasattr(mine, "coef_")


# --------------------------------------------------------------------------- #
# Result contract, guidance, Pareto, no mutation
# --------------------------------------------------------------------------- #


def test_to_dict_is_json_safe_versioned_and_round_trips() -> None:
    result = tune(_churn(), target="churn", model="decision_tree_classifier",
                  space={"max_depth": IntRange(1, 3), "min_samples_leaf": [1, 5]},
                  strategy="stratified", fixed_params={"criterion": "entropy"})
    assert isinstance(result, SearchResult)
    payload = result.to_dict()
    assert payload["schema"] == SEARCH_SCHEMA
    assert json.loads(json.dumps(payload)) == payload
    assert payload["fixed_params"] == {"criterion": "entropy"}
    assert result.model_params == {"criterion": "entropy", **result.best_params}
    assert set(payload["guidance"]) == {"summary", "caveats", "next_steps"}
    assert "positions" not in json.dumps(payload)  # folds as counts and digests only


def test_pareto_trials_are_scored_and_non_dominated() -> None:
    result = tune(_churn(), target="churn", model="decision_tree_classifier",
                  space={"max_depth": [1, 2, 3, None]}, strategy="stratified",
                  compare_to_defaults=False)
    assert result.pareto_objectives == ("score", "fit_seconds", "model_bytes")
    front = {t.number: t for t in result.trials if t.number in result.pareto}
    assert result.best_number in front
    for t in front.values():
        for other in result.trials:
            beaten = (other.mean >= t.mean and other.fit_seconds <= t.fit_seconds
                      and other.model_bytes <= t.model_bytes)
            strictly = (other.mean > t.mean or other.fit_seconds < t.fit_seconds
                        or other.model_bytes < t.model_bytes)
            assert not (beaten and strictly)
    shallow = next(t for t in result.trials if t.params["max_depth"] == 1)
    full = next(t for t in result.trials if t.params["max_depth"] is None)
    assert shallow.model_bytes < full.model_bytes


def test_guidance_says_widen_the_range_when_the_best_is_at_an_edge() -> None:
    result = tune(_churn(), target="churn", model="logistic_regression",
                  space={"C": FloatRange(1e-4, 1e-2, log=True, grid_points=3)},
                  strategy="stratified")
    assert result.best_params == {"C": 1e-2}
    assert any("upper end" in c for c in result.guidance.caveats)
    assert any("Widen the range of 'C'" in s for s in result.guidance.next_steps)


def test_guidance_says_within_noise_when_tuning_gains_nothing() -> None:
    result = tune(_churn(), target="churn", model="logistic_regression",
                  space={"C": [1.0, 10.0]}, strategy="stratified")
    assert any("within noise" in c for c in result.guidance.caveats)
    assert any("optimistic" in c for c in result.guidance.caveats)


def test_guidance_flags_few_trials_for_the_space() -> None:
    result = tune(_churn(), target="churn", model="decision_tree_classifier",
                  space={"max_depth": IntRange(1, 6)}, budget=Budget(max_trials=2),
                  strategy="stratified", compare_to_defaults=False)
    assert any("Only 2 of the 6" in c for c in result.guidance.caveats)


def test_no_input_is_modified() -> None:
    frame = _churn()
    frame["when"] = pd.date_range("2024-01-01", periods=len(frame), freq="D")
    before = frame.copy(deep=True)
    space = {"max_depth": [1, 2]}
    fixed = {"criterion": "gini"}
    tune(frame, target="churn", model="decision_tree_classifier", space=space,
         strategy="time_series", time_column="when", n_splits=3, fixed_params=fixed)
    pd.testing.assert_frame_equal(frame, before)
    assert space == {"max_depth": [1, 2]} and fixed == {"criterion": "gini"}


def test_every_trial_used_the_same_folds() -> None:
    from aidatasetkit.validation import plan_validation

    frame = _churn()
    result = tune(frame, target="churn", model="logistic_regression", space={"C": [0.1, 1.0]},
                  strategy="stratified")
    plan = plan_validation(frame, target="churn", strategy="stratified")
    assert result.validation == plan.to_dict()


# --------------------------------------------------------------------------- #
# Facade and package root
# --------------------------------------------------------------------------- #


def _stable(payload: dict) -> dict:
    """The result without wall-clock fields and what they feed (the Pareto set,
    and the next step that counts it)."""
    if isinstance(payload, dict):
        return {k: _stable(v) for k, v in payload.items()
                if k not in {"seconds", "fit_seconds", "elapsed_seconds", "pareto",
                             "next_steps"}}
    if isinstance(payload, list):
        return [_stable(v) for v in payload]
    return payload


def test_the_facade_returns_what_the_engine_returns() -> None:
    from aidatasetkit import AIDataFacade

    frame = _churn()
    session = AIDataFacade.for_analytics()
    kwargs = dict(target="churn", model="logistic_regression", space={"C": [0.1, 1.0]},
                  strategy="stratified")
    assert _stable(session.tune(frame, **kwargs).to_dict()) == _stable(
        tune(frame, **kwargs).to_dict()
    )


def test_importing_the_package_loads_no_optional_backend() -> None:
    script = (
        "import sys, aidatasetkit;"
        "names = aidatasetkit.__all__;"
        "print(any(m.split('.')[0] in ('sklearn', 'scipy', 'optuna') for m in sys.modules));"
        "print('aidatasetkit.optimization' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         check=True).stdout.split()
    assert out == ["False", "False"]


def test_grid_and_random_never_import_optuna() -> None:
    script = (
        "import sys, numpy as np, pandas as pd;"
        "from aidatasetkit import Budget, tune;"
        "rng = np.random.default_rng(0);"
        "f = pd.DataFrame({'a': rng.normal(size=60), 'b': rng.normal(size=60)});"
        "f['y'] = np.where(f['a'] > 0, 'p', 'q');"
        "tune(f, target='y', model='logistic_regression', space={'C': [0.1, 1.0]});"
        "tune(f, target='y', model='logistic_regression', method='random',"
        "     budget=Budget(max_trials=2));"
        "print('optuna' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         check=True).stdout.split()
    assert out == ["False"]


def test_the_lazy_root_names_resolve_to_the_engine() -> None:
    import aidatasetkit
    import aidatasetkit.optimization as optimization

    for name in ("tune", "nested_cross_validate", "select_then_evaluate", "SearchResult",
                 "SearchSpace", "Budget", "NestedCrossValidationResult",
                 "HoldoutSelectionResult"):
        assert getattr(aidatasetkit, name) is getattr(optimization, name)
        assert name in aidatasetkit.__all__
