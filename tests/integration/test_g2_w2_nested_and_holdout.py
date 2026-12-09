"""G2-VAL-06 nested cross-validation and G2-OPT-05 selection before a holdout.

Both guarantees are proved by instrumentation, not by reading the code: every
call into the training layer (``establish``, ``train``, ``evaluate``) records
the row labels it received, so a single outer-test or holdout row reaching a
fit or a score during the search fails the test.
"""

from __future__ import annotations

import contextvars
import json

import numpy as np
import pandas as pd
import pytest
from aidatasetkit.core.exceptions import CrossValidationError, SchemaError, SearchError
from aidatasetkit.optimization import (
    HOLDOUT_SELECTION_SCHEMA,
    NESTED_CROSS_VALIDATION_SCHEMA,
    nested_cross_validate,
    select_then_evaluate,
)
from aidatasetkit.optimization import holdout as holdout_module
from aidatasetkit.optimization import nested as nested_module
from aidatasetkit.training import ModelTrainer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler


def _churn(n: int = 150, seed: int = 0, start: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"tenure": rng.normal(30, 10, n), "spend": rng.normal(100, 20, n)},
                         index=pd.RangeIndex(start, start + n))
    score = -(frame["tenure"] - 30) / 10 + rng.normal(scale=0.7, size=n)
    frame["churn"] = np.where(score > 0.0, "yes", "no")
    return frame


_PHASE: contextvars.ContextVar[str] = contextvars.ContextVar("phase", default="outside")


@pytest.fixture
def trainer_calls(monkeypatch):
    """Every establish/train/evaluate call: (phase, method, row labels)."""
    calls: list[tuple[str, str, frozenset]] = []
    originals = {name: getattr(ModelTrainer, name) for name in ("establish", "train", "evaluate")}

    def spy(name):
        original = originals[name]

        def wrapper(self, *args, **kwargs):
            frame = args[1] if name == "evaluate" else args[0]
            calls.append((_PHASE.get(), name, frozenset(frame.index)))
            return original(self, *args, **kwargs)

        return wrapper

    for name in originals:
        monkeypatch.setattr(ModelTrainer, name, spy(name))
    return calls


def _phase_wrapped(module, monkeypatch, label_of):
    """Wrap ``module.tune`` so trainer calls inside it are tagged; record its frames."""
    real = module.tune
    frames: list[pd.Index] = []

    def wrapped(frame, **kwargs):
        frames.append(frame.index)
        token = _PHASE.set(label_of(len(frames) - 1))
        try:
            return real(frame, **kwargs)
        finally:
            _PHASE.reset(token)

    monkeypatch.setattr(module, "tune", wrapped)
    return frames


# --------------------------------------------------------------------------- #
# G2-OPT-05: the holdout never reaches the search
# --------------------------------------------------------------------------- #


def test_no_holdout_row_reaches_any_fit_or_score_during_the_search(
    trainer_calls, monkeypatch
) -> None:
    dev, hold = _churn(150, seed=0), _churn(60, seed=1, start=10_000)
    holdout_labels = frozenset(hold.index)
    frames = _phase_wrapped(holdout_module, monkeypatch, lambda _: "search")

    result = select_then_evaluate(dev, hold, target="churn", model="logistic_regression",
                                  space={"C": [0.1, 1.0]}, strategy="stratified")

    assert [set(f) for f in frames] == [set(dev.index)]  # the search got the dev frame only
    search_calls = [c for c in trainer_calls if c[0] == "search"]
    assert len(search_calls) > 20  # 3 runs x 5 folds x (establish, 2 train, 2 evaluate)
    assert all(not (labels & holdout_labels) for _, _, labels in search_calls)
    touching = [(method, labels) for phase, method, labels in trainer_calls
                if labels & holdout_labels]
    # Exactly the model and the baseline are scored once on the holdout, after the search.
    assert touching == [("evaluate", holdout_labels), ("evaluate", holdout_labels)]
    first_touch = next(i for i, c in enumerate(trainer_calls) if c[2] & holdout_labels)
    last_search = max(i for i, c in enumerate(trainer_calls) if c[0] == "search")
    assert first_touch > last_search
    assert all(set(labels) == set(dev.index) for phase, method, labels in trainer_calls
               if phase == "outside" and method in ("establish", "train"))
    assert result.holdout_rows == 60 and result.development_rows == 150


def test_the_holdout_score_equals_an_independent_refit_on_all_development_rows() -> None:
    dev, hold = _churn(150, seed=0), _churn(60, seed=1, start=10_000)
    result = select_then_evaluate(dev, hold, target="churn", model="logistic_regression",
                                  space={"C": [0.01, 1.0]}, strategy="stratified",
                                  positive_label="yes")
    columns = ["tenure", "spend"]
    scaler = StandardScaler().fit(dev[columns])
    model = LogisticRegression(max_iter=1000, random_state=42, **result.search.best_params)
    model.fit(scaler.transform(dev[columns]), dev["churn"])
    expected = f1_score(hold["churn"], model.predict(scaler.transform(hold[columns])),
                        pos_label="yes")
    assert result.holdout_score == pytest.approx(expected, abs=1e-12)
    assert result.metric == "f1"
    assert result.training is not None
    assert result.cv_estimate == result.search.best.mean


def test_holdout_result_contract_and_guidance() -> None:
    dev, hold = _churn(150, seed=0), _churn(60, seed=1, start=10_000)
    leaky = pd.concat([hold, dev.iloc[:4]])
    result = select_then_evaluate(dev, leaky, target="churn", model="logistic_regression",
                                  space={"C": [0.1, 1.0]}, strategy="stratified")
    payload = result.to_dict()
    assert payload["schema"] == HOLDOUT_SELECTION_SCHEMA
    assert json.loads(json.dumps(payload)) == payload
    assert result.rows_also_in_development == 4
    assert any("exact copies" in c for c in result.guidance.caveats)
    assert any("used once" in c for c in result.guidance.caveats)


@pytest.mark.parametrize(
    "change, error, needle",
    [
        (lambda h: h.drop(columns=["spend"]), SchemaError, "missing \\['spend'\\]"),
        (lambda h: h.assign(extra=1), SchemaError, "extra \\['extra'\\]"),
        (lambda h: h.iloc[:0], SchemaError, "no rows"),
    ],
)
def test_holdout_refusals_happen_before_the_search(change, error, needle, monkeypatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("the search ran")

    monkeypatch.setattr(holdout_module, "tune", never)
    with pytest.raises(error, match=needle):
        select_then_evaluate(_churn(), change(_churn(50, seed=1, start=500)), target="churn",
                             model="logistic_regression")


def test_a_holdout_from_the_past_is_refused_for_ordered_data() -> None:
    frame = _churn(200)
    frame["when"] = pd.date_range("2024-01-01", periods=200, freq="D")
    dev, hold = frame.iloc[50:], frame.iloc[:50]
    with pytest.raises(CrossValidationError, match="not after"):
        select_then_evaluate(dev, hold, target="churn", model="logistic_regression",
                             strategy="time_series", time_column="when", n_splits=3)
    result = select_then_evaluate(frame.iloc[:150], frame.iloc[150:], target="churn",
                                  model="logistic_regression", space={"C": [0.1, 1.0]},
                                  strategy="time_series", time_column="when", n_splits=3)
    assert result.search.validation["strategy"] == "time_series"


def test_select_then_evaluate_modifies_neither_frame() -> None:
    dev, hold = _churn(120, seed=0), _churn(40, seed=1, start=900)
    before = dev.copy(deep=True), hold.copy(deep=True)
    select_then_evaluate(dev, hold, target="churn", model="logistic_regression",
                         space={"C": [1.0]}, strategy="stratified")
    pd.testing.assert_frame_equal(dev, before[0])
    pd.testing.assert_frame_equal(hold, before[1])


# --------------------------------------------------------------------------- #
# G2-VAL-06: nested cross-validation
# --------------------------------------------------------------------------- #


def test_inner_searches_never_see_outer_evaluation_rows(trainer_calls, monkeypatch) -> None:
    frame = _churn(150)
    frames = _phase_wrapped(nested_module, monkeypatch, lambda k: f"inner-{k}")
    real_refit = nested_module.fit_and_score

    def tagged_refit(*args, **kwargs):
        token = _PHASE.set(f"refit-{len(frames) - 1}")
        try:
            return real_refit(*args, **kwargs)
        finally:
            _PHASE.reset(token)

    monkeypatch.setattr(nested_module, "fit_and_score", tagged_refit)

    result = nested_cross_validate(frame, target="churn", model="logistic_regression",
                                   space={"C": [0.1, 1.0]}, outer="stratified",
                                   outer_splits=3, inner="stratified", inner_splits=3)

    assert len(result.folds) == 3 and len(frames) == 3
    for k, fold in enumerate(result.folds):
        outer_train = frozenset(frame.index[fold.assignment.train_positions])
        outer_test = frozenset(frame.index[fold.assignment.evaluation_positions])
        assert set(frames[k]) == outer_train
        inner = [labels for phase, _, labels in trainer_calls if phase == f"inner-{k}"]
        assert inner, "the inner search made no trainer call"
        assert all(labels <= outer_train for labels in inner)
        assert all(not (labels & outer_test) for labels in inner)
        # Within fold k, its test rows are touched only after its search, by the
        # refitted model and the baseline: two evaluate calls, nothing else.
        own = (f"inner-{k}", f"refit-{k}")
        touching = [(phase, m) for phase, m, labels in trainer_calls
                    if phase in own and labels & outer_test]
        assert touching == [(f"refit-{k}", "evaluate"), (f"refit-{k}", "evaluate")]
        refit_fits = [labels for phase, m, labels in trainer_calls
                      if phase == f"refit-{k}" and m in ("establish", "train")]
        assert refit_fits and all(labels == outer_train for labels in refit_fits)
    assert {phase for phase, _, _ in trainer_calls} == {
        *(f"inner-{k}" for k in range(3)), *(f"refit-{k}" for k in range(3))
    }


def test_outer_scores_equal_an_independent_refit_with_the_chosen_params() -> None:
    frame = _churn(150)
    result = nested_cross_validate(frame, target="churn", model="logistic_regression",
                                   space={"C": [0.01, 1.0]}, outer="stratified",
                                   outer_splits=3, inner="stratified", positive_label="yes")
    columns = ["tenure", "spend"]
    for fold in result.folds:
        train = frame.iloc[fold.assignment.train_positions]
        test = frame.iloc[fold.assignment.evaluation_positions]
        scaler = StandardScaler().fit(train[columns])
        model = LogisticRegression(max_iter=1000, random_state=42, **fold.search.best_params)
        model.fit(scaler.transform(train[columns]), train["churn"])
        expected = f1_score(test["churn"], model.predict(scaler.transform(test[columns])),
                            pos_label="yes")
        assert fold.outer_score == pytest.approx(expected, abs=1e-12)
    assert result.summary.values == pytest.approx([f.outer_score for f in result.folds])
    assert result.summary.mean == pytest.approx(np.mean([f.outer_score for f in result.folds]))


def test_nested_reports_stability_of_the_chosen_parameters() -> None:
    result = nested_cross_validate(_churn(150), target="churn",
                                   model="decision_tree_classifier",
                                   space={"max_depth": [1, 2, 3], "min_samples_leaf": [1, 20]},
                                   outer="stratified", outer_splits=3, inner_splits=3)
    names = [p.name for p in result.stability]
    assert names == ["max_depth", "min_samples_leaf"]
    for p in result.stability:
        assert len(p.chosen) == 3
        assert p.distinct == len({repr(v) for v in p.chosen})
        assert p.most_common_share == max(p.chosen.count(v) for v in p.chosen) / 3
        assert p.stable is (p.distinct == 1)
    unstable = [p for p in result.stability if not p.stable]
    assert all(any(f"of {p.name!r}" in c for c in result.guidance.caveats) for p in unstable)
    assert result.stable is (not unstable)


def test_nested_result_contract() -> None:
    frame = _churn(150)
    before = frame.copy(deep=True)
    result = nested_cross_validate(frame, target="churn", model="logistic_regression",
                                   space={"C": [0.1, 1.0]}, outer="stratified",
                                   outer_splits=3)
    pd.testing.assert_frame_equal(frame, before)
    payload = result.to_dict()
    assert payload["schema"] == NESTED_CROSS_VALIDATION_SCHEMA
    assert json.loads(json.dumps(payload)) == payload
    assert len(payload["folds"]) == 3
    assert all("chosen_params" in fold and "search" in fold for fold in payload["folds"])
    assert "whole procedure" in result.guidance.summary


def test_nested_time_series_is_forward_chaining_inside_and_outside() -> None:
    frame = _churn(160)
    frame["when"] = pd.date_range("2024-01-01", periods=160, freq="D")
    result = nested_cross_validate(frame, target="churn", model="logistic_regression",
                                   space={"C": [0.1, 1.0]}, outer="time_series",
                                   outer_splits=3, inner="time_series", inner_splits=2,
                                   time_column="when")
    assert result.outer_plan.strategy.value == "time_series"
    for fold in result.folds:
        assert fold.assignment.train_positions.max() < fold.assignment.evaluation_positions.min()
        assert fold.search.validation["strategy"] == "time_series"


def test_a_cancelled_nested_run_raises_instead_of_reporting_part() -> None:
    # Fold 0: one outer check, then three inner checks (two trials, then the
    # exhausted check); the outer check before fold 1 fires.
    calls = iter([False] * 4 + [True] * 50)
    with pytest.raises(SearchError, match="cancelled after 1 of 3 outer folds"):
        nested_cross_validate(_churn(150), target="churn", model="logistic_regression",
                              space={"C": [0.1, 1.0]}, outer="stratified", outer_splits=3,
                              cancel=lambda: next(calls))


def test_the_facade_delegates_return_what_the_engine_returns() -> None:
    from aidatasetkit import AIDataFacade

    session = AIDataFacade.for_analytics()
    dev, hold = _churn(120), _churn(40, seed=1, start=900)
    kwargs = dict(target="churn", model="logistic_regression", space={"C": [1.0]})
    via = session.select_then_evaluate(dev, hold, strategy="stratified", **kwargs)
    direct = select_then_evaluate(dev, hold, strategy="stratified", **kwargs)
    assert via.holdout_score == direct.holdout_score
    nested_via = session.nested_cross_validate(dev, outer_splits=3, **kwargs)
    nested_direct = nested_cross_validate(dev, outer_splits=3, **kwargs)
    assert nested_via.summary.values == nested_direct.summary.values
