"""G2-VAL-01..09, Scenario B steps 1-5 and Scenario H: cross_validate end to end.

The reference for every number is an independent loop that calls the
scikit-learn splitter, estimator and metric directly. The in-fold guarantee
is proved by perturbing an evaluation row and showing the fold's fitted
preprocessor does not move.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import f1_score, mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from aidatasetkit.core.config import KitConfig
from aidatasetkit.core.exceptions import (
    CrossValidationError,
    IncompatibleModelError,
    ValidationTypeError,
)
from aidatasetkit.statistics import bootstrap_mean_interval
from aidatasetkit.validation import CrossValidationResult, cross_validate


def _churn(n: int = 200, seed: int = 0, minority: float | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"tenure": rng.normal(30, 10, n), "spend": rng.normal(100, 20, n)})
    score = -(frame["tenure"] - 30) / 10 + rng.normal(scale=0.7, size=n)
    cut = np.quantile(score, 1 - minority) if minority is not None else 0.0
    frame["churn"] = np.where(score > cut, "yes", "no")
    return frame


def _prices(n: int = 150, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"area": rng.uniform(40, 200, n), "rooms": rng.integers(1, 6, n)})
    frame["price"] = 2.0 * frame["area"] + 15.0 * frame["rooms"] + rng.normal(0, 10, n)
    return frame


# --------------------------------------------------------------------------- #
# Scientific correctness against an independent scikit-learn loop
# --------------------------------------------------------------------------- #


def test_classification_fold_scores_equal_a_manual_sklearn_loop() -> None:
    frame = _churn()
    result = cross_validate(frame, target="churn", model="logistic_regression",
                            strategy="stratified", positive_label="yes")
    X, y = frame[["tenure", "spend"]].to_numpy(), frame["churn"].to_numpy()
    expected = []
    for train, test in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
        scaler = StandardScaler().fit(X[train])
        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(scaler.transform(X[train]), y[train])
        predicted = model.predict(scaler.transform(X[test]))
        expected.append(f1_score(y[test], predicted, pos_label="yes"))
    assert result.summary_for("f1").values == pytest.approx(expected, abs=1e-12)
    assert result.primary.mean == pytest.approx(np.mean(expected), abs=1e-12)
    assert result.primary.std == pytest.approx(np.std(expected, ddof=1), abs=1e-12)


def test_regression_fold_scores_equal_a_manual_sklearn_loop() -> None:
    frame = _prices()
    result = cross_validate(frame, target="price", model="linear_regression", strategy="kfold")
    X, y = frame[["area", "rooms"]].to_numpy(dtype=float), frame["price"].to_numpy()
    expected = []
    for train, test in KFold(5, shuffle=True, random_state=42).split(X):
        model = LinearRegression().fit(X[train], y[train])
        expected.append(np.sqrt(mean_squared_error(y[test], model.predict(X[test]))))
    assert result.primary_metric == "rmse"
    assert result.summary_for("rmse").values == pytest.approx(expected, rel=1e-9)


def test_the_interval_is_scipy_bootstrap_of_the_fold_scores() -> None:
    result = cross_validate(_churn(), target="churn", model="logistic_regression",
                            strategy="stratified", positive_label="yes")
    summary = result.primary
    reference = bootstrap_mean_interval(summary.values, random_state=42)
    assert summary.interval == reference


# --------------------------------------------------------------------------- #
# The in-fold guarantee (G2-VAL-01)
# --------------------------------------------------------------------------- #


def test_an_extreme_evaluation_value_does_not_move_that_folds_preprocessor() -> None:
    frame = _churn(120)
    config = KitConfig(random_state=3)
    before = cross_validate(frame, target="churn", model="logistic_regression",
                            strategy="kfold", config=config)
    fold = before.folds[0].assignment
    held_row = int(fold.evaluation_positions[0])
    poisoned = frame.copy()
    poisoned.iloc[held_row, poisoned.columns.get_loc("tenure")] = 1e9
    after = cross_validate(poisoned, target="churn", model="logistic_regression",
                           strategy="kfold", config=config)
    assert after.folds[0].assignment.fingerprint == fold.fingerprint

    probe = frame.drop(columns=["churn"]).iloc[:10]
    first = before.folds[0].training.preprocessor.transform(probe)
    second = after.folds[0].training.preprocessor.transform(probe)
    np.testing.assert_array_equal(np.asarray(first), np.asarray(second))

    # The check is sensitive: a fold that *trains* on the poisoned row moves.
    trains_on_it = next(
        i for i, f in enumerate(before.folds) if held_row in set(f.assignment.train_positions)
    )
    moved = after.folds[trains_on_it].training.preprocessor.transform(probe)
    kept = before.folds[trains_on_it].training.preprocessor.transform(probe)
    assert not np.allclose(np.asarray(moved), np.asarray(kept))


def test_each_fold_trains_on_its_training_rows_only() -> None:
    result = cross_validate(_churn(), target="churn", model="logistic_regression",
                            strategy="stratified")
    for fold in result.folds:
        assert fold.training.train_row_count == len(fold.assignment.train_positions)


# --------------------------------------------------------------------------- #
# Baseline, determinism, mutation, serialisation
# --------------------------------------------------------------------------- #


def test_every_fold_carries_the_baseline_and_the_gap() -> None:
    result = cross_validate(_churn(), target="churn", model="logistic_regression",
                            strategy="stratified", positive_label="yes")
    assert result.baseline_model == "dummy_classifier"
    for fold in result.folds:
        assert set(fold.baseline_metrics) == set(fold.metrics)
    primary = result.primary
    assert primary.improvement == pytest.approx(primary.mean - primary.baseline_mean)
    rmse = cross_validate(_prices(), target="price", model="linear_regression",
                          strategy="kfold").primary
    # Lower is better for rmse: a positive improvement means a smaller error.
    assert rmse.improvement == pytest.approx(rmse.baseline_mean - rmse.mean)
    assert rmse.improvement > 0


def test_the_same_seed_gives_the_same_result_and_another_seed_does_not() -> None:
    frame = _churn()
    run = lambda seed: cross_validate(  # noqa: E731
        frame, target="churn", model="logistic_regression", strategy="repeated",
        n_repeats=2, config=KitConfig(random_state=seed),
    ).to_dict()
    first = run(5)
    assert first == run(5)
    other = run(6)
    assert first["plan"]["seeds"] == [5, 6] and other["plan"]["seeds"] == [6, 7]
    assert first["plan"]["folds"] != other["plan"]["folds"]


def test_the_input_frame_is_never_modified() -> None:
    frame = _churn()
    frame["when"] = pd.date_range("2024-01-01", periods=len(frame), freq="D")
    before = frame.copy(deep=True)
    cross_validate(frame, target="churn", model="decision_tree", strategy="time_series",
                   time_column="when", n_splits=3)
    pd.testing.assert_frame_equal(frame, before)


def test_to_dict_is_json_safe_versioned_and_holds_no_data_values() -> None:
    frame = _churn()
    frame["churn"] = frame["churn"].map({"yes": "SENTINEL_YES", "no": "SENTINEL_NO"})
    frame = frame.iloc[np.r_[0:200, 0:20]].reset_index(drop=True)  # duplicates
    result = cross_validate(frame, target="churn", model="logistic_regression",
                            strategy="stratified")
    payload = result.to_dict()
    text = json.dumps(payload)
    assert json.loads(text) == payload
    assert payload["schema"] == "aidatasetkit.validation.cross_validation/1"
    assert "SENTINEL" not in text
    assert "guidance" in payload and payload["guidance"]["summary"]
    assert isinstance(result, CrossValidationResult)


# --------------------------------------------------------------------------- #
# Leakage pre-check (G2-VAL-09)
# --------------------------------------------------------------------------- #


def test_exact_duplicates_across_a_fold_boundary_are_counted() -> None:
    frame = _churn(100)
    doubled = pd.concat([frame, frame], ignore_index=True)
    result = cross_validate(doubled, target="churn", model="logistic_regression",
                            strategy="kfold")
    report = result.leakage
    assert report.duplicate_rows_total > 0
    for fold in result.folds:
        held = doubled.iloc[fold.assignment.evaluation_positions]
        trained = doubled.iloc[fold.assignment.train_positions]
        keys = set(map(tuple, trained.to_numpy().tolist()))
        expected = sum(tuple(row) in keys for row in held.to_numpy().tolist())
        assert fold.duplicate_rows_across_boundary == expected
    assert any("exact copy" in warning for warning in result.warnings)
    # D-117: the caveat weighs the copies against what chance would give.
    assert any("look like real copies" in caveat for caveat in result.guidance.caveats)
    clean = cross_validate(frame, target="churn", model="logistic_regression",
                           strategy="kfold")
    assert clean.leakage.duplicate_rows_total == 0


def test_profiling_target_leakage_signals_are_reported_by_column_name() -> None:
    frame = _churn()
    frame["churn_copy"] = frame["churn"]
    result = cross_validate(frame, target="churn", model="logistic_regression",
                            strategy="stratified")
    columns = {column for _, column in result.leakage.target_leakage_signals}
    assert "churn_copy" in columns


# --------------------------------------------------------------------------- #
# Guidance caveats on real runs (G2-GUI-01)
# --------------------------------------------------------------------------- #


def test_small_imbalanced_noise_fires_its_caveats() -> None:
    rng = np.random.default_rng(9)
    frame = pd.DataFrame({"noise": rng.normal(size=90)})
    frame["label"] = ["rare"] * 8 + ["common"] * 82
    result = cross_validate(frame, target="label", model="logistic_regression",
                            strategy="stratified", positive_label="rare")
    caveats = " ".join(result.guidance.caveats)
    assert "fewer than 30" in caveats
    # D-116: imbalance is stated as a share and as a ratio to the largest class.
    assert "rarest class is 8.89%" in caveats
    assert "below 0.2" in caveats
    assert "may be noise" in caveats
    assert any("Do not choose this model" in step for step in result.guidance.next_steps)


def test_temporal_runs_carry_the_temporal_caveat() -> None:
    frame = _churn()
    frame["when"] = pd.date_range("2024-01-01", periods=len(frame), freq="D")
    timed = cross_validate(frame, target="churn", model="logistic_regression",
                           strategy="time_series", time_column="when", n_splits=4)
    assert any("Folds follow time order" in c for c in timed.guidance.caveats)
    assert timed.plan.time_column == "when"
    frame["signup"] = frame.pop("when")
    untimed = cross_validate(frame, target="churn", model="logistic_regression",
                             strategy="stratified")
    assert any("['signup']" in c for c in untimed.guidance.caveats)


# --------------------------------------------------------------------------- #
# Strategy selection and refusals at the entry point
# --------------------------------------------------------------------------- #


def test_auto_follows_the_advisor() -> None:
    frame = _churn(120)
    result = cross_validate(frame, target="churn", model="logistic_regression")
    assert result.plan.strategy.value == "repeated" and result.plan.n_repeats == 3
    frame["when"] = pd.date_range("2024-01-01", periods=120, freq="D")
    timed = cross_validate(frame, target="churn", model="logistic_regression",
                           time_column="when")
    assert timed.plan.strategy.value == "time_series"


def test_group_runs_keep_groups_apart_and_do_not_use_the_group_as_a_feature() -> None:
    frame = _churn()
    frame["customer"] = np.arange(len(frame)) // 4
    result = cross_validate(frame, target="churn", model="logistic_regression",
                            strategy="group", group_column="customer")
    for fold in result.folds:
        assert "customer" not in fold.training.feature_names
        train = set(frame["customer"].iloc[fold.assignment.train_positions])
        held = set(frame["customer"].iloc[fold.assignment.evaluation_positions])
        assert not train & held


@pytest.mark.parametrize(
    ("kwargs", "error", "needle"),
    [
        ({"strategy": "kfold", "time_column": "when"}, CrossValidationError, "time_series"),
        ({"strategy": "stratified", "target": "spend"}, CrossValidationError, "no classes"),
        ({"strategy": "group"}, CrossValidationError, "group_column="),
        ({"strategy": "group", "group_column": "tiny", "n_splits": 5},
         CrossValidationError, "2 distinct groups"),
        ({"strategy": "stratified", "n_splits": 500}, CrossValidationError, "rows"),
        ({"metrics": ["rmse"]}, CrossValidationError, "cannot be summarised"),
        ({"model": LogisticRegression}, ValidationTypeError, "not a class"),
        ({"model": LinearRegression()}, IncompatibleModelError, "regressor"),
    ],
)
def test_entry_point_refusals(kwargs, error, needle) -> None:
    frame = _churn()
    frame["when"] = pd.date_range("2024-01-01", periods=len(frame), freq="D")
    frame["tiny"] = np.arange(len(frame)) % 2
    arguments = {"target": "churn", "model": "logistic_regression", **kwargs}
    with pytest.raises(error, match=needle):
        cross_validate(frame, **arguments)


def test_a_missing_target_value_is_refused() -> None:
    frame = _churn()
    frame.loc[0, "churn"] = None
    with pytest.raises(CrossValidationError, match="missing"):
        cross_validate(frame, target="churn", model="logistic_regression", strategy="kfold")


def test_metrics_choose_the_primary_and_the_summaries() -> None:
    result = cross_validate(_churn(), target="churn", model="logistic_regression",
                            strategy="stratified", metrics=["accuracy", "f1"])
    assert result.primary_metric == "accuracy"
    assert [s.name for s in result.summaries] == ["accuracy", "f1"]


# --------------------------------------------------------------------------- #
# Scenario H: a caller's own estimator
# --------------------------------------------------------------------------- #


def test_an_external_estimator_is_cloned_per_fold_and_left_untouched() -> None:
    from sklearn.exceptions import NotFittedError
    from sklearn.utils.validation import check_is_fitted

    frame = _churn()
    mine = LogisticRegression(C=0.5, max_iter=1000, random_state=42)
    result = cross_validate(frame, target="churn", model=mine, strategy="stratified",
                            positive_label="yes")
    with pytest.raises(NotFittedError):
        check_is_fitted(mine)
    assert result.external_model is True
    assert result.model_name == "external_LogisticRegression"
    estimators = [fold.training.estimator for fold in result.folds]
    assert len({id(e) for e in estimators}) == len(estimators)
    assert all(e is not mine and e.get_params()["C"] == 0.5 for e in estimators)
    # Same model through the registry with the same parameters: same scores,
    # because the external path runs the identical preprocessing and fit.
    named = cross_validate(frame, target="churn", model="logistic_regression",
                           strategy="stratified", positive_label="yes",
                           model_params={"C": 0.5})
    assert result.primary.values == pytest.approx(named.primary.values, abs=1e-12)


def test_external_model_params_reach_the_clone() -> None:
    result = cross_validate(_prices(), target="price", model=LinearRegression(),
                            strategy="kfold", model_params={"fit_intercept": False})
    assert all(not f.training.estimator.fit_intercept for f in result.folds)


# --------------------------------------------------------------------------- #
# Facade and package root
# --------------------------------------------------------------------------- #


def test_the_facade_returns_what_the_engine_returns() -> None:
    from aidatasetkit import AIDataFacade

    frame = _churn()
    session = AIDataFacade.for_analytics()
    via_facade = session.cross_validate(frame, target="churn", model="logistic_regression",
                                        strategy="stratified")
    direct = cross_validate(frame, target="churn", model="logistic_regression",
                            strategy="stratified")
    assert via_facade.to_dict() == direct.to_dict()
    assert session.recommend_validation(frame, "churn").to_dict() == \
        __import__("aidatasetkit").recommend_validation(frame, "churn").to_dict()


def test_importing_the_package_still_loads_neither_sklearn_nor_scipy() -> None:
    script = (
        "import sys, aidatasetkit;"
        "names = aidatasetkit.__all__;"
        "print(any(m.split('.')[0] in ('sklearn', 'scipy') for m in sys.modules));"
        "print('aidatasetkit.validation' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         check=True).stdout.split()
    assert out == ["False", "False"]
    timing = subprocess.run([sys.executable, "-X", "importtime", "-c", "import aidatasetkit"],
                            capture_output=True, text=True, check=True).stderr
    imported = {line.rsplit("|", 1)[-1].strip().split(".")[0] for line in timing.splitlines()}
    assert not imported & {"sklearn", "scipy"}


def test_the_lazy_root_names_resolve_to_the_engine() -> None:
    import aidatasetkit
    import aidatasetkit.validation as validation
    from aidatasetkit.evidence.guidance import Guidance

    for name in ("cross_validate", "recommend_validation", "CrossValidationResult",
                 "ValidationRecommendation"):
        assert getattr(aidatasetkit, name) is getattr(validation, name)
        assert name in aidatasetkit.__all__
    assert aidatasetkit.Guidance is Guidance
