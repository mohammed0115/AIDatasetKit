"""R2-B regression tests: temporal comparisons (G5-01/02/03/12/13).

NUM-005: duplicate (period, group) keys are refused instead of cross-joined.
NUM-008: a side with missing values in its rows is incomplete, never a valid
change computed as if the missing value were zero.
NUM-010 / TD-MYPY-005: non-finite inputs or results are ``undefined_nonfinite``.
NUM-023: text, bytes and booleans are not numbers.

Oracles: hand arithmetic and plain pandas ``groupby().sum()``.
"""

from __future__ import annotations

import math
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.trends import (
    absolute_change,
    actual_vs_target,
    before_after,
    compare_periods,
    percentage_change,
    period_over_period,
)

# --------------------------------------------------------------------------- NUM-005


def test_pop_refuses_duplicate_period_rows():
    f = pd.DataFrame({"period": ["2024-01"] * 3 + ["2024-02"] * 3,
                      "v": [10, 20, 30, 40, 50, 60]})
    with pytest.raises(ValidationError, match="duplicate"):
        period_over_period(f, value_column="v", frequency="month")


def test_pop_refuses_forgotten_group_by():
    f = pd.DataFrame({"period": ["2024-01", "2024-01", "2024-02", "2024-02"],
                      "region": ["N", "S", "N", "S"], "v": [100, 1, 110, 2]})
    with pytest.raises(ValidationError, match="duplicate"):
        period_over_period(f, value_column="v", frequency="month")


def test_pop_refuses_labels_that_name_the_same_period():
    f = pd.DataFrame({"period": ["2024-01", "2024-01-15", "2024-02"], "v": [1.0, 2.0, 3.0]})
    with pytest.raises(ValidationError, match="duplicate"):
        period_over_period(f, value_column="v", frequency="month")


def test_pop_unique_keys_unchanged():
    f = pd.DataFrame({"period": ["2024-01", "2024-01", "2024-02", "2024-02"],
                      "region": ["N", "S", "N", "S"], "v": [100, 1, 110, 2]})
    r = period_over_period(f, value_column="v", frequency="month", group_by=["region"])
    feb = r.frame[r.frame["comparison_period"] == "2024-02"].set_index("region")
    assert feb.loc["N", "percentage_change"] == pytest.approx(10.0)
    assert feb.loc["S", "percentage_change"] == pytest.approx(100.0)
    assert len(r.frame) == 4


# --------------------------------------------------------------------------- NUM-008


def test_compare_periods_missing_comparison_row_is_not_valid():
    f = pd.DataFrame({"period": ["2024-01", "2024-01", "2024-02", "2024-02"],
                      "v": [100, 100, 100, np.nan]})
    r = compare_periods(f, value_column="v", baseline_period="2024-01",
                        comparison_period="2024-02")
    row = r.frame.iloc[0]
    assert row["percentage_status"] != "valid"
    assert row["absolute_status"] != "valid"
    assert "partial_coverage_missing_values:1" in r.warnings
    assert r.metrics["missing_value_rows"] == 1
    assert r.valid_percentage_count == 0


def test_before_after_missing_row_is_not_valid():
    f = pd.DataFrame({"period": ["2024-01", "2024-01", "2024-02", "2024-02"],
                      "v": [100, np.nan, 100, 100]})
    r = before_after(f, value_column="v", before_period="2024-01", after_period="2024-02")
    assert r.frame.iloc[0]["percentage_status"] != "valid"
    assert "partial_coverage_missing_values:1" in r.warnings


def test_compare_periods_grouped_partial_side():
    f = pd.DataFrame({"period": ["2024-01"] * 4 + ["2024-02"] * 4,
                      "g": ["A", "A", "B", "B"] * 2,
                      "v": [1.0, 2.0, 3.0, 4.0, 5.0, np.nan, 7.0, 8.0]})
    r = compare_periods(f, value_column="v", baseline_period="2024-01",
                        comparison_period="2024-02", group_by=["g"])
    out = r.frame.set_index("g")
    oracle = f.groupby(["period", "g"])["v"].sum()
    assert out.loc["B", "percentage_status"] == "valid"
    assert out.loc["B", "percentage_change"] == pytest.approx(
        100 * (oracle[("2024-02", "B")] - oracle[("2024-01", "B")]) / oracle[("2024-01", "B")])
    assert out.loc["A", "percentage_status"] != "valid"
    assert "partial_coverage_missing_values:1" in r.warnings


def test_actual_vs_target_grouped_missing_actual_is_not_valid():
    f = pd.DataFrame({"g": ["A", "A"], "actual": [100, np.nan], "target": [100, 100]})
    r = actual_vs_target(f, actual_column="actual", target_column="target", group_by=["g"])
    assert r.frame.iloc[0]["percentage_status"] != "valid"
    assert "partial_coverage_missing_values:1" in r.warnings


def test_fully_observed_frames_unchanged():
    f = pd.DataFrame({"period": ["2024-01", "2024-01", "2024-02", "2024-02"],
                      "v": [100.0, 100.0, 100.0, 50.0]})
    r = compare_periods(f, value_column="v", baseline_period="2024-01",
                        comparison_period="2024-02")
    assert r.frame.iloc[0]["percentage_change"] == pytest.approx(-25.0)
    assert r.frame.iloc[0]["percentage_status"] == "valid"
    assert not any(w.startswith("partial_coverage") for w in r.warnings)


def test_compare_periods_refuses_text_values():
    f = pd.DataFrame({"period": ["2024-01", "2024-01", "2024-02"], "v": ["100", "200", "300"]})
    with pytest.raises(ValidationError, match="numeric"):
        compare_periods(f, value_column="v", baseline_period="2024-01",
                        comparison_period="2024-02")


# --------------------------------------------------------------------------- NUM-010


@pytest.mark.parametrize("pair", [(math.inf, 5.0), (math.inf, math.inf), (5.0, math.inf),
                                  (-math.inf, 5.0), (1e308, -1e308)])
def test_nonfinite_inputs_or_results_are_undefined(pair):
    for fn in (percentage_change, absolute_change):
        r = fn(*pair)
        assert r.absolute_status == "undefined_nonfinite"
        assert r.percentage_status == "undefined_nonfinite"
        assert r.absolute_change is None and r.percentage_change is None


def test_percentage_overflow_alone_is_undefined():
    r = percentage_change(1e-308, 1e10)
    assert r.absolute_status == "valid"
    assert r.absolute_change == pytest.approx(1e10)
    assert r.percentage_status == "undefined_nonfinite"
    assert r.percentage_change is None


def test_missing_side_never_carries_inf():
    r = percentage_change(None, math.inf)
    assert r.percentage_status == "undefined_missing_baseline"
    assert r.comparison is None


def test_no_valid_row_holds_nonfinite_values_in_frames():
    f = pd.DataFrame({"period": ["2024-01", "2024-02", "2024-03"], "v": [1.0, np.inf, 3.0]})
    r = period_over_period(f, value_column="v", frequency="month")
    valid = r.frame[r.frame["percentage_status"] == "valid"]
    assert np.isfinite(valid["percentage_change"].astype(float)).all()
    assert set(r.frame["percentage_status"]) >= {"undefined_nonfinite"}


# --------------------------------------------------------------------------- NUM-023


@pytest.mark.parametrize("pair", [("100", "110"), (b"100", 110), (True, False),
                                  (np.bool_(True), 1.0), (100, "110")])
def test_non_numbers_are_refused(pair):
    with pytest.raises(ValidationError, match="numeric"):
        percentage_change(*pair)
    with pytest.raises(ValidationError, match="numeric"):
        absolute_change(*pair)


def test_decimal_and_numpy_numbers_are_accepted():
    assert percentage_change(Decimal("100"), Decimal("110")).percentage_change == pytest.approx(10.0)
    assert percentage_change(np.int64(100), np.float32(110)).percentage_change == pytest.approx(10.0)
