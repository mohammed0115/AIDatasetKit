"""R2-B regression tests: forecast cutoff typing and backtest period matching.

NEW-CAP-002: ``train_cutoff`` is compared in the order column's own type; a
cutoff that cannot be compared is refused with ``ValidationError`` instead of
falling back to lexicographic string comparison.

NUM-004: walk-forward backtests match actuals by calendar period when a
frequency is declared (month-end, weekly and intraday stamps).

Oracles are external: hand counts and the plain-numpy MAE of a lag-1 naive
forecast (the same quantity as ``sklearn.metrics.mean_absolute_error``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.trends import backtest_forecast, forecast, naive_forecast


def _int_frame() -> pd.DataFrame:
    return pd.DataFrame({"i": range(1, 21), "v": np.arange(1, 21, dtype=float)})


# --------------------------------------------------------------------------- NEW-CAP-002


@pytest.mark.parametrize("cutoff", [9, 9.0, np.int64(9), np.float64(9.0)])
def test_numeric_cutoff_trains_on_rows_up_to_cutoff(cutoff):
    r = forecast(_int_frame(), value_column="v", order_by="i", method="naive",
                 horizon=2, train_cutoff=cutoff)
    assert r.training_row_count == 9  # hand count: 1..9
    assert r.frame["forecast_value"].tolist() == [9.0, 9.0]


@pytest.mark.parametrize("cutoff", ["9", b"9", True, None, float("nan"), pd.NaT,
                                    pd.Timestamp("2024-01-01")])
def test_incomparable_cutoff_on_integer_order_is_refused(cutoff):
    with pytest.raises(ValidationError, match="train_cutoff"):
        forecast(_int_frame(), value_column="v", order_by="i", method="naive",
                 horizon=2, train_cutoff=cutoff)


def _tz_frame() -> tuple[pd.DatetimeIndex, pd.DataFrame]:
    tt = pd.date_range("2024-03-07", periods=8, freq="D", tz="America/New_York")
    return tt, pd.DataFrame({"t": tt, "v": np.arange(8.0)})


def test_tz_aware_order_with_same_instant_cutoff_is_inclusive():
    tt, d = _tz_frame()
    r = forecast(d, value_column="v", order_by="t", method="naive", horizon=1,
                 train_cutoff=tt[5], frequency="day")
    assert r.training_row_count == 6  # inclusive: stamps 0..5
    assert r.frame["forecast_value"].tolist() == [5.0]


def test_tz_aware_order_with_other_zone_cutoff_compares_instants():
    tt, d = _tz_frame()
    r = forecast(d, value_column="v", order_by="t", method="naive", horizon=1,
                 train_cutoff=tt[5].tz_convert("UTC"), frequency="day")
    assert r.training_row_count == 6


@pytest.mark.parametrize("cutoff", [pd.Timestamp("2024-03-12"), "2024-03-12"])
def test_tz_naive_cutoff_on_tz_aware_order_is_refused(cutoff):
    _, d = _tz_frame()
    with pytest.raises(ValidationError, match="train_cutoff"):
        forecast(d, value_column="v", order_by="t", method="naive", horizon=1,
                 train_cutoff=cutoff, frequency="day")


def test_tz_aware_cutoff_on_naive_order_is_refused():
    d = pd.DataFrame({"t": pd.date_range("2024-03-07", periods=8, freq="D"),
                      "v": np.arange(8.0)})
    with pytest.raises(ValidationError, match="train_cutoff"):
        forecast(d, value_column="v", order_by="t", method="naive", horizon=1,
                 train_cutoff=pd.Timestamp("2024-03-12", tz="UTC"), frequency="day")


def test_naive_datetime_order_accepts_timestamp_and_iso_text():
    d = pd.DataFrame({"t": pd.date_range("2024-03-07", periods=8, freq="D"),
                      "v": np.arange(8.0)})
    for cutoff in (pd.Timestamp("2024-03-12"), "2024-03-12", np.datetime64("2024-03-12")):
        r = forecast(d, value_column="v", order_by="t", method="naive", horizon=1,
                     train_cutoff=cutoff, frequency="day")
        assert r.training_row_count == 6


def test_unparseable_text_cutoff_on_datetime_order_is_refused():
    d = pd.DataFrame({"t": pd.date_range("2024-03-07", periods=8, freq="D"),
                      "v": np.arange(8.0)})
    with pytest.raises(ValidationError, match="train_cutoff"):
        forecast(d, value_column="v", order_by="t", method="naive", horizon=1,
                 train_cutoff="not a date", frequency="day")


def test_string_period_labels_still_accept_string_cutoff():
    f = pd.DataFrame({"period": ["2024-01", "2024-02", "2024-03", "2024-04"],
                      "v": [1.0, 2.0, 3.0, 4.0]})
    r = naive_forecast(f, value_column="v", order_by="period", horizon=1,
                       train_cutoff="2024-03", frequency="month")
    assert r.training_row_count == 3
    with pytest.raises(ValidationError, match="train_cutoff"):
        naive_forecast(f, value_column="v", order_by="period", horizon=1,
                       train_cutoff=3, frequency="month")


# --------------------------------------------------------------------------- NUM-004

_Y = np.array([10, 12, 11, 14, 13, 15, 17, 16, 18, 20, 19, 22.0])
_MAE = float(np.mean(np.abs(_Y[1:] - _Y[:-1])))  # 20/11 = 1.818181...


@pytest.mark.parametrize(
    ("stamps", "frequency"),
    [
        (pd.date_range("2023-01-01", periods=12, freq="MS"), "month"),
        (pd.date_range("2023-01-01", periods=12, freq="MS") + pd.offsets.MonthEnd(0), "month"),
        (pd.date_range("2023-01-02", periods=12, freq="W-MON"), "week"),
        (pd.date_range("2023-01-01", periods=12, freq="W-SUN"), "week"),
        (pd.date_range("2023-01-01 12:00", periods=12, freq="D"), "day"),
        (pd.date_range("2023-01-01", periods=12, freq="D"), "day"),
    ],
    ids=["MS", "ME", "W-MON", "W-SUN", "D@noon", "D"],
)
def test_backtest_matches_actuals_by_period(stamps, frequency):
    assert _MAE == pytest.approx(20 / 11, rel=1e-15)
    r = backtest_forecast(pd.DataFrame({"t": stamps, "v": _Y}), value_column="v",
                          order_by="t", method="naive", horizon=1, frequency=frequency)
    assert r.valid_evaluation_count == 11
    assert r.mae == pytest.approx(_MAE, rel=1e-12, abs=0)
    assert "insufficient_valid_evaluation_points" not in r.warnings


def test_backtest_general_path_matches_by_period_too():
    # String period labels take the general (re-slicing) path.
    labels = [str(p) for p in pd.period_range("2023-01", periods=12, freq="M")]
    r = backtest_forecast(pd.DataFrame({"t": labels, "v": _Y}), value_column="v",
                          order_by="t", method="naive", horizon=1, frequency="month")
    assert r.valid_evaluation_count == 11
    assert r.mae == pytest.approx(_MAE, rel=1e-12, abs=0)


def test_period_dtype_order_accepts_period_or_label_cutoff():
    f = pd.DataFrame({"t": pd.period_range("2024-01", periods=5, freq="M"),
                      "v": [1.0, 2.0, 4.0, 3.0, 5.0]})
    for cutoff in ("2024-03", pd.Period("2024-03", freq="M")):
        r = naive_forecast(f, value_column="v", order_by="t", horizon=1,
                           train_cutoff=cutoff, frequency="month")
        assert r.training_row_count == 3
    with pytest.raises(ValidationError, match="train_cutoff"):
        naive_forecast(f, value_column="v", order_by="t", horizon=1,
                       train_cutoff="not a period", frequency="month")
