"""R2-B regression tests: trend, seasonality and anomaly signals.

NUM-003: the trend slope uses the real time axis (numeric or datetime
``order_by``), so missing values and absent rows keep their true position;
seasonality pairs are dropped pairwise instead of compacting the series.
NUM-002: near-constant series with a large offset or tiny scale are not
labelled ``constant_series``.
NUM-012: a z-score threshold that no point can reach for the group size is
reported, and the group is not ``valid``.

Oracles: ``scipy.stats.linregress``, pandas ``Series.corr`` (pairwise
complete), ``scipy.stats.zscore`` and hand arithmetic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from aidatasetkit.trends import (
    detect_trend,
    seasonality_indicators,
    temporal_anomaly_candidates,
)


def _row(result):
    return result.frame.iloc[0]


# --------------------------------------------------------------------------- NUM-003 trend


def test_trend_nan_rows_keep_their_position():
    v = np.array([0, 1, 2, 3, np.nan, np.nan, np.nan, 7.0])
    t = np.arange(8)
    m = np.isfinite(v)
    r = detect_trend(pd.DataFrame({"t": t, "v": v}), value_column="v", order_by="t")
    oracle = stats.linregress(t[m], v[m]).slope
    assert oracle == pytest.approx(1.0, rel=1e-12)
    assert _row(r)["trend_magnitude"] == pytest.approx(oracle, rel=1e-9)
    assert _row(r)["trend_status"] == "valid"
    assert "missing_observations_in_series:3" in r.warnings


def test_trend_absent_rows_count_on_numeric_axis():
    t = np.array([0, 1, 2, 5, 6, 9, 15])
    v = np.array([1.0, 2.5, 2.0, 7.0, 6.5, 11.0, 14.0])
    r = detect_trend(pd.DataFrame({"t": t, "v": v}), value_column="v", order_by="t")
    assert _row(r)["trend_magnitude"] == pytest.approx(stats.linregress(t, v).slope, rel=1e-9)


def test_trend_unsorted_input_equals_sorted_oracle():
    t = np.array([9, 0, 5, 2, 1, 6])
    v = np.array([11.0, 1.0, 7.0, 2.0, 2.5, 6.5])
    r = detect_trend(pd.DataFrame({"t": t, "v": v}), value_column="v", order_by="t")
    assert _row(r)["trend_magnitude"] == pytest.approx(stats.linregress(t, v).slope, rel=1e-9)


def test_trend_datetime_axis_in_days_with_gaps_and_nan():
    d = pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01", "2024-07-01",
                        "2024-08-01", "2024-09-01", "2024-12-01"])
    v = np.array([1.0, 2.0, np.nan, 7.0, 8.0, 9.0, 12.0])
    r = detect_trend(pd.DataFrame({"t": d, "v": v}), value_column="v", order_by="t")
    days = ((d - d[0]) / pd.Timedelta(days=1)).to_numpy(dtype=float)
    m = np.isfinite(v)
    oracle = stats.linregress(days[m], v[m]).slope
    assert _row(r)["trend_magnitude"] == pytest.approx(oracle, rel=1e-9)
    assert r.parameters["time_unit"] == "day"
    assert "missing_observations_in_series:1" in r.warnings


def test_trend_tz_aware_datetime_axis():
    d = pd.date_range("2024-03-07", periods=6, freq="12h", tz="America/New_York")
    d = d.delete(2)
    v = np.array([1.0, 3.0, 2.0, 6.0, 5.0])
    r = detect_trend(pd.DataFrame({"t": d, "v": v}), value_column="v", order_by="t")
    days = (d - d[0]) / pd.Timedelta(days=1)
    oracle = stats.linregress(np.asarray(days, dtype=float), v).slope
    assert _row(r)["trend_magnitude"] == pytest.approx(oracle, rel=1e-9)


def test_trend_grouped_uses_each_groups_axis():
    f = pd.DataFrame({"g": ["a"] * 4 + ["b"] * 4,
                      "t": [0, 1, 4, 5, 0, 2, 3, 10],
                      "v": [0.0, 1.0, 3.0, 6.0, 5.0, 4.0, 4.5, -2.0]})
    r = detect_trend(f, value_column="v", order_by="t", group_by=["g"])
    for g, part in f.groupby("g"):
        got = r.frame.loc[r.frame["g"] == g, "trend_magnitude"].iloc[0]
        assert got == pytest.approx(stats.linregress(part["t"], part["v"]).slope, rel=1e-9)


def test_trend_non_temporal_order_uses_row_position_and_says_so():
    f = pd.DataFrame({"p": ["2024-01", "2024-02", "2024-03", "2024-04"],
                      "v": [1.0, np.nan, 3.0, 4.0]})
    r = detect_trend(f, value_column="v", order_by="p")
    x = np.array([0, 2, 3])
    assert _row(r)["trend_magnitude"] == pytest.approx(
        stats.linregress(x, [1.0, 3.0, 4.0]).slope, rel=1e-9)
    assert "trend_time_axis_row_position" in r.warnings
    assert r.parameters["time_unit"] == "row_position"


def test_trend_with_inf_is_never_valid():
    f = pd.DataFrame({"t": range(6), "v": [1.0, 2.0, np.inf, 4.0, 5.0, 6.0]})
    r = detect_trend(f, value_column="v", order_by="t")
    assert _row(r)["trend_status"] == "undefined_nonfinite"
    assert _row(r)["trend_magnitude"] is None or pd.isna(_row(r)["trend_magnitude"])
    assert any(w.startswith("nonfinite_values_in_series:") for w in r.warnings)


def test_trend_degenerate_time_axis_is_insufficient():
    f = pd.DataFrame({"t": [3, 3, 3, 3], "v": [1.0, 2.0, 3.0, 4.0]})
    r = detect_trend(f, value_column="v", order_by="t")
    assert _row(r)["trend_status"] == "insufficient_data"
    assert "degenerate_time_axis_zero_variance" in r.warnings


# --------------------------------------------------------------------------- NUM-002


@pytest.mark.parametrize(
    "values",
    [1e9 + 100.0 * np.arange(10), 1e-9 * np.arange(10), 1e4 + 1.0 * np.arange(10)],
    ids=["offset1e9_step100", "scale1e-9", "mild"],
)
def test_near_constant_series_gets_real_slope(values):
    t = np.arange(10)
    r = detect_trend(pd.DataFrame({"t": t, "v": values}), value_column="v", order_by="t")
    assert _row(r)["trend_status"] == "valid"
    assert _row(r)["trend_direction"] == "up"
    assert _row(r)["trend_magnitude"] == pytest.approx(stats.linregress(t, values).slope, rel=1e-9)


def test_exactly_constant_series_stays_constant():
    r = detect_trend(pd.DataFrame({"t": range(10), "v": np.full(10, 5.0)}),
                     value_column="v", order_by="t")
    assert _row(r)["trend_status"] == "constant_series"
    assert _row(r)["trend_magnitude"] == 0.0


# --------------------------------------------------------------------------- NUM-003 seasonality


def test_seasonality_nan_is_dropped_pairwise():
    s = np.tile([10.0, 20, 30, 40], 4)
    s[5] = np.nan
    r = seasonality_indicators(pd.DataFrame({"t": range(16), "v": s}), value_column="v",
                               order_by="t", seasonal_period=4)
    ser = pd.Series(s)
    oracle = ser.corr(ser.shift(4))
    assert _row(r)["seasonality_strength"] == pytest.approx(oracle, rel=1e-12)
    assert _row(r)["seasonality_status"] == "valid"
    assert "missing_observations_in_series:1" in r.warnings


def test_seasonality_with_noise_and_nan_matches_pandas_pairwise():
    rng = np.random.default_rng(7)
    s = np.tile([1.0, 4.0, 2.0, 8.0, 3.0], 5) + rng.normal(0, 0.5, 25)
    s[[3, 11, 17]] = np.nan
    r = seasonality_indicators(pd.DataFrame({"t": range(25), "v": s}), value_column="v",
                               order_by="t", seasonal_period=5)
    ser = pd.Series(s)
    assert _row(r)["seasonality_strength"] == pytest.approx(ser.corr(ser.shift(5)), rel=1e-12)


def test_seasonality_with_inf_is_never_valid():
    s = np.tile([10.0, 20, 30, 40], 3)
    s[2] = np.inf
    r = seasonality_indicators(pd.DataFrame({"t": range(12), "v": s}), value_column="v",
                               order_by="t", seasonal_period=4)
    assert _row(r)["seasonality_status"] == "undefined_nonfinite"
    assert _row(r)["seasonality_strength"] is None or pd.isna(_row(r)["seasonality_strength"])


def test_seasonality_irregular_spacing_is_warned():
    t = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12]
    s = np.tile([1.0, 2.0, 3.0, 4.0], 3)
    r = seasonality_indicators(pd.DataFrame({"t": t, "v": s}), value_column="v",
                               order_by="t", seasonal_period=4)
    assert "irregular_order_spacing_lag_is_positional" in r.warnings


# --------------------------------------------------------------------------- NUM-012


def _spike(n: int) -> pd.DataFrame:
    v = np.full(n, 10.0)
    v[n // 2] = 1000.0
    return pd.DataFrame({"t": range(n), "v": v})


@pytest.mark.parametrize("n", [8, 9, 10])
def test_unreachable_threshold_is_reported_and_not_valid(n):
    bound = (n - 1) / np.sqrt(n)
    assert np.max(np.abs(stats.zscore(_spike(n)["v"], ddof=1))) == pytest.approx(bound, rel=1e-12)
    assert bound < 3.0
    r = temporal_anomaly_candidates(_spike(n), value_column="v", order_by="t")
    assert "threshold_unreachable_for_group_size" in r.warnings
    assert set(r.frame["anomaly_status"]) == {"insufficient_data"}
    assert r.metrics["threshold_unreachable_groups"] == 1


def test_reachable_threshold_unchanged_at_n11():
    r = temporal_anomaly_candidates(_spike(11), value_column="v", order_by="t")
    assert r.candidate_count == 1
    assert set(r.frame["anomaly_status"]) == {"valid"}
    assert "threshold_unreachable_for_group_size" not in r.warnings


def test_anomaly_group_with_inf_is_never_valid():
    v = np.full(12, 10.0)
    v[3] = 11.0
    v[6] = np.inf
    r = temporal_anomaly_candidates(pd.DataFrame({"t": range(12), "v": v}),
                                    value_column="v", order_by="t")
    assert set(r.frame["anomaly_status"]) == {"undefined_nonfinite"}
    assert r.candidate_count == 0
    assert any(w.startswith("nonfinite_values_in_series:") for w in r.warnings)


def test_trend_period_axis_uses_ordinals_with_gaps():
    p = pd.PeriodIndex(["2024-01", "2024-02", "2024-05", "2024-06", "2024-09"], freq="M")
    v = np.array([1.0, 2.0, 4.0, 3.0, 5.0])
    r = detect_trend(pd.DataFrame({"t": p, "v": v}), value_column="v", order_by="t")
    months = np.array([0, 1, 4, 5, 8])
    assert _row(r)["trend_magnitude"] == pytest.approx(stats.linregress(months, v).slope, rel=1e-9)
    assert r.parameters["time_unit"] == "period[M]"
