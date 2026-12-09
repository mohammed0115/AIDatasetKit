"""G2-GUI-02 (validation part): the advisor's reasons cite the facts behind them."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.exceptions import CrossValidationError
from aidatasetkit.validation import Strategy, recommend_validation


def _classification(n: int = 400, minority: float = 0.3, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"x": rng.normal(size=n)})
    frame["y"] = np.where(rng.random(n) < minority, "yes", "no")
    return frame


def test_large_classification_gets_stratified_folds_and_the_class_facts() -> None:
    advice = recommend_validation(_classification(), "y")
    assert advice.strategy is Strategy.STRATIFIED
    assert advice.n_splits == 5 and advice.n_repeats == 1
    facts = advice.facts
    assert facts["task_type"] == "classification" and facts["rows"] == 400
    assert str(facts["smallest_class_count"]) in advice.reasons[0]
    assert "2 classes" in advice.reasons[0]


def test_small_data_gets_repeated_folds_and_says_how_small() -> None:
    advice = recommend_validation(_classification(120), "y")
    assert advice.strategy is Strategy.REPEATED
    assert advice.n_repeats == 3
    assert any("120 rows" in reason for reason in advice.reasons)


def test_regression_gets_kfold() -> None:
    frame = _classification()
    frame["y"] = frame["x"] * 3.0 + 1.0
    advice = recommend_validation(frame, "y")
    assert advice.strategy is Strategy.KFOLD
    assert "Regression on 400 rows" in advice.reasons[0]


def test_a_time_column_means_time_series_with_the_point_count() -> None:
    frame = _classification(100)
    frame["when"] = pd.date_range("2024-01-01", periods=100, freq="D")
    advice = recommend_validation(frame, "y", time_column="when")
    assert advice.strategy is Strategy.TIME_SERIES
    assert "100 distinct time points" in advice.reasons[0]
    assert any("Folds follow time order" in c for c in advice.guidance.caveats)


def test_a_group_column_means_group_folds_and_fewer_folds_for_few_groups() -> None:
    frame = _classification(100)
    frame["store"] = np.arange(100) % 4
    advice = recommend_validation(frame, "y", group_column="store")
    assert advice.strategy is Strategy.GROUP
    assert advice.n_splits == 4
    assert "4 groups" in advice.reasons[0]


def test_a_rare_class_lowers_the_fold_count_and_fires_the_imbalance_caveat() -> None:
    frame = _classification(400)
    frame["y"] = ["rare"] * 3 + ["common"] * 397
    advice = recommend_validation(frame, "y")
    assert advice.n_splits == 3
    assert any("lowered to 3" in reason for reason in advice.reasons)
    assert any("rarest class" in caveat for caveat in advice.guidance.caveats)


def test_unused_datetime_columns_are_mentioned() -> None:
    frame = _classification()
    frame["signup"] = pd.date_range("2024-01-01", periods=len(frame), freq="h")
    advice = recommend_validation(frame, "y")
    assert advice.facts["datetime_columns"] == ["signup"]
    assert any("time_column=" in reason for reason in advice.reasons)


@pytest.mark.parametrize(
    ("kwargs", "needle"),
    [({"time_column": "when", "group_column": "store"}, "Both group_column and time_column"),
     ({"time_column": "nope"}, "not a column"),
     ({"group_column": "y"}, "two roles")],
)
def test_impossible_requests_are_refused(kwargs, needle) -> None:
    frame = _classification(50)
    frame["when"] = pd.date_range("2024-01-01", periods=50, freq="D")
    frame["store"] = np.arange(50) % 5
    with pytest.raises(CrossValidationError, match=needle):
        recommend_validation(frame, "y", **kwargs)


def test_a_singleton_class_has_no_valid_strategy() -> None:
    frame = _classification(50)
    frame.loc[0, "y"] = "only_once"
    with pytest.raises(CrossValidationError, match="No valid cross-validation"):
        recommend_validation(frame, "y", task="classification")


def test_recommendation_is_deterministic_and_json_safe() -> None:
    frame = _classification()
    first = recommend_validation(frame, "y").to_dict()
    assert first == recommend_validation(frame, "y").to_dict()
    assert json.loads(json.dumps(first)) == first
    assert first["schema"] == "aidatasetkit.validation.recommendation/1"


def test_the_frame_is_not_modified() -> None:
    frame = _classification()
    before = frame.copy(deep=True)
    recommend_validation(frame, "y")
    pd.testing.assert_frame_equal(frame, before)
