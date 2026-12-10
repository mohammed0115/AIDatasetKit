"""G2-VAL-01..05: fold plans come from scikit-learn and keep their promises.

Every plan is checked against the scikit-learn splitter called directly, and
against the property the strategy exists for (class proportions, disjoint
groups, time order, recorded seeds). Every refusal is exercised.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
)

from aidatasetkit.core.config import KitConfig
from aidatasetkit.core.exceptions import CrossValidationError, TrainingError
from aidatasetkit.core.types import TaskType
from aidatasetkit.validation.strategies import FoldRequest, coerce_strategy, plan_folds
from aidatasetkit.validation.types import Strategy


def _frame(n: int = 100, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "x": rng.normal(size=n),
        "group": rng.integers(0, 12, n),
        "when": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 40, n), unit="D"),
    })
    frame["y"] = np.where(rng.random(n) < 0.3, "a", "b")
    return frame


def _plan(frame, strategy, *, task=TaskType.CLASSIFICATION, config=None, **request):
    request.setdefault("n_splits", 5)
    return plan_folds(
        frame, frame["y"], task, FoldRequest(strategy=Strategy(strategy), **request),
        config or KitConfig(),
    )


def _pairs(plan):
    return [(f.train_positions.tolist(), f.evaluation_positions.tolist()) for f in plan.folds]


def _sorted_pairs(split_iter):
    return [(sorted(t.tolist()), sorted(e.tolist())) for t, e in split_iter]


# --------------------------------------------------------------------------- #
# Equality with scikit-learn and the per-strategy property
# --------------------------------------------------------------------------- #


def test_kfold_is_sklearn_kfold() -> None:
    frame = _frame()
    expected = KFold(5, shuffle=True, random_state=42).split(np.zeros(len(frame)))
    assert _pairs(_plan(frame, "kfold")) == _sorted_pairs(expected)


def test_kfold_without_shuffle_keeps_row_order() -> None:
    frame = _frame()
    plan = _plan(frame, "kfold", config=KitConfig(shuffle=False))
    assert _pairs(plan) == _sorted_pairs(KFold(5).split(np.zeros(len(frame))))
    assert plan.shuffle is False and plan.seeds == ()


def test_stratified_is_sklearn_and_keeps_proportions_within_one_row() -> None:
    frame = _frame(103)
    plan = _plan(frame, "stratified")
    expected = StratifiedKFold(5, shuffle=True, random_state=42).split(
        np.zeros(len(frame)), frame["y"]
    )
    assert _pairs(plan) == _sorted_pairs(expected)
    totals = frame["y"].value_counts()
    for fold in plan.folds:
        held = frame["y"].iloc[fold.evaluation_positions].value_counts()
        share = len(fold.evaluation_positions) / len(frame)
        for label, total in totals.items():
            assert abs(held.get(label, 0) - total * share) <= 1


def test_group_folds_never_split_a_group() -> None:
    frame = _frame()
    plan = _plan(frame, "group", group_column="group")
    codes = pd.factorize(frame["group"], sort=True)[0]
    expected = GroupKFold(5).split(np.zeros(len(frame)), groups=codes)
    assert _pairs(plan) == _sorted_pairs(expected)
    for fold in plan.folds:
        train_groups = set(frame["group"].iloc[fold.train_positions])
        held_groups = set(frame["group"].iloc[fold.evaluation_positions])
        assert not train_groups & held_groups


def test_time_series_folds_are_strictly_forward_even_with_tied_timestamps() -> None:
    frame = _frame(150)
    assert frame["when"].duplicated().any()  # ties exist, the hard case
    plan = _plan(frame, "time_series", time_column="when")
    for fold in plan.folds:
        latest_train = frame["when"].iloc[fold.train_positions].max()
        earliest_held = frame["when"].iloc[fold.evaluation_positions].min()
        assert earliest_held > latest_train
    # The time points per fold are exactly TimeSeriesSplit over distinct times.
    distinct = np.sort(frame["when"].unique()).astype("datetime64[ns]")
    expected = list(TimeSeriesSplit(5).split(distinct))
    for fold, (train, test) in zip(plan.folds, expected, strict=True):
        held = frame["when"].iloc[fold.evaluation_positions].to_numpy("datetime64[ns]")
        trained = frame["when"].iloc[fold.train_positions].to_numpy("datetime64[ns]")
        assert set(held.tolist()) == set(distinct[test].tolist())
        assert set(trained.tolist()) == set(distinct[train].tolist())


def test_time_series_accepts_a_numeric_order_column() -> None:
    frame = _frame(60)
    frame["period"] = np.arange(60) // 3
    plan = _plan(frame, "time_series", time_column="period", n_splits=4)
    assert len(plan.folds) == 4


def test_repeated_records_one_seed_per_repeat_and_matches_sklearn() -> None:
    frame = _frame()
    plan = _plan(frame, "repeated", n_repeats=3)
    assert plan.seeds == (42, 43, 44)
    assert plan.n_repeats == 3 and len(plan.folds) == 15
    for repeat, seed in enumerate(plan.seeds):
        expected = StratifiedKFold(5, shuffle=True, random_state=seed).split(
            np.zeros(len(frame)), frame["y"]
        )
        folds = [f for f in plan.folds if f.repeat == repeat]
        assert all(f.seed == seed for f in folds)
        assert [(f.train_positions.tolist(), f.evaluation_positions.tolist()) for f in folds] \
            == _sorted_pairs(expected)


def test_repeated_on_regression_uses_plain_kfold() -> None:
    frame = _frame()
    frame["y"] = frame["x"] * 2.0
    plan = _plan(frame, "repeated", task=TaskType.REGRESSION, n_repeats=2)
    assert "KFold" in plan.splitter and "Stratified" not in plan.splitter
    expected = KFold(5, shuffle=True, random_state=43).split(np.zeros(len(frame)))
    second = [f for f in plan.folds if f.repeat == 1]
    assert [(f.train_positions.tolist(), f.evaluation_positions.tolist()) for f in second] \
        == _sorted_pairs(expected)


@pytest.mark.parametrize("strategy", ["kfold", "stratified", "repeated"])
def test_same_seed_same_folds_other_seed_other_folds(strategy: str) -> None:
    frame = _frame()
    first = [f.fingerprint for f in _plan(frame, strategy).folds]
    again = [f.fingerprint for f in _plan(frame, strategy).folds]
    other = [f.fingerprint for f in _plan(frame, strategy, config=KitConfig(random_state=7)).folds]
    assert first == again
    assert first != other


@pytest.mark.parametrize("strategy", ["kfold", "stratified", "group", "time_series", "repeated"])
def test_every_row_is_evaluated_and_no_fold_overlaps(strategy: str) -> None:
    frame = _frame()
    extra = {"group_column": "group"} if strategy == "group" else {}
    if strategy == "time_series":
        extra = {"time_column": "when"}
    plan = _plan(frame, strategy, **extra)
    for fold in plan.folds:
        assert not set(fold.train_positions) & set(fold.evaluation_positions)
        assert not fold.train_positions.flags.writeable
    if strategy not in ("time_series", "repeated"):
        held = np.concatenate([f.evaluation_positions for f in plan.folds])
        assert sorted(held.tolist()) == list(range(len(frame)))


def test_fold_to_dict_holds_counts_and_digest_only() -> None:
    fold = _plan(_frame(), "kfold").folds[0]
    payload = fold.to_dict()
    assert set(payload) == {"index", "repeat", "seed", "train_rows", "evaluation_rows",
                            "fingerprint"}
    assert payload["fingerprint"] == fold.as_split().fingerprint


# --------------------------------------------------------------------------- #
# Refusals
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("strategy", "request_args", "task", "needle"),
    [
        ("kfold", {"time_column": "when"}, TaskType.CLASSIFICATION, "time_series"),
        ("stratified", {"time_column": "when"}, TaskType.CLASSIFICATION, "future"),
        ("repeated", {"time_column": "when"}, TaskType.CLASSIFICATION, "time_series"),
        ("time_series", {}, TaskType.CLASSIFICATION, "time_column="),
        ("stratified", {}, TaskType.REGRESSION, "no classes"),
        ("group", {}, TaskType.CLASSIFICATION, "group_column="),
        ("kfold", {"group_column": "group"}, TaskType.CLASSIFICATION, "strategy='group'"),
        ("kfold", {"n_splits": 1}, TaskType.CLASSIFICATION, "at least 2"),
        ("kfold", {"n_splits": 101}, TaskType.CLASSIFICATION, "100 rows"),
        ("kfold", {"n_repeats": 3}, TaskType.CLASSIFICATION, "only applies"),
        ("repeated", {"n_repeats": 1}, TaskType.CLASSIFICATION, "at least 2 repeats"),
        ("group", {"group_column": "group", "n_splits": 13}, TaskType.CLASSIFICATION,
         "12 distinct groups"),
        ("time_series", {"time_column": "when", "n_splits": 40}, TaskType.CLASSIFICATION,
         "distinct time"),
    ],
)
def test_invalid_requests_are_refused_with_the_reason(strategy, request_args, task, needle) -> None:
    frame = _frame()
    if task is TaskType.REGRESSION:
        frame["y"] = frame["x"]
    with pytest.raises(CrossValidationError, match="") as raised:
        _plan(frame, strategy, task=task, **request_args)
    assert needle in str(raised.value)
    assert isinstance(raised.value, TrainingError)


def test_more_folds_than_the_smallest_class_is_refused_and_explained() -> None:
    frame = _frame(40)
    frame["y"] = ["rare"] * 3 + ["common"] * 37
    for strategy in ("stratified", "repeated"):
        with pytest.raises(CrossValidationError, match="smallest class") as raised:
            _plan(frame, strategy)
        assert "3 row(s)" in str(raised.value)


def test_missing_group_and_time_values_are_refused() -> None:
    frame = _frame()
    frame["group"] = frame["group"].astype("float64")
    frame.loc[3, "group"] = np.nan
    with pytest.raises(CrossValidationError, match="missing"):
        _plan(frame, "group", group_column="group")
    frame = _frame()
    frame.loc[3, "when"] = pd.NaT
    with pytest.raises(CrossValidationError, match="missing"):
        _plan(frame, "time_series", time_column="when")


def test_a_text_time_column_is_refused() -> None:
    frame = _frame()
    frame["when"] = frame["when"].dt.strftime("%d/%m/%Y")
    with pytest.raises(CrossValidationError, match="to_datetime"):
        _plan(frame, "time_series", time_column="when")


def test_an_iso_text_time_column_orders_the_folds() -> None:
    """09-Q2 (D-115): ISO 8601 text has one reading, so it orders the folds."""
    frame = _frame()
    as_text = frame.copy()
    as_text["when"] = as_text["when"].dt.strftime("%Y-%m-%d %H:%M:%S")
    native = _plan(frame, "time_series", time_column="when")
    parsed = _plan(as_text, "time_series", time_column="when")
    assert [f.evaluation_positions.tolist() for f in parsed.folds] == [
        f.evaluation_positions.tolist() for f in native.folds
    ]


def test_unknown_strategy_names_are_refused() -> None:
    assert coerce_strategy(" Stratified ") is Strategy.STRATIFIED
    with pytest.raises(CrossValidationError, match="Unknown validation strategy"):
        coerce_strategy("leave_one_out")
