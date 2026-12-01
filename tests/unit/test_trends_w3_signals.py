"""G5-W3 rolling, trend, anomaly, and seasonality tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.trends import (
    TemporalLimits,
    aggregate_by_period,
    compare_periods,
    detect_trend,
    moving_average,
    rolling_metrics,
    seasonality_indicators,
    temporal_anomaly_candidates,
)


class TestRollingAndMovingAverage:
    def test_scenario_a_rolling_mean(self):
        frame = pd.DataFrame(
            {
                "period": ["2024-01", "2024-02", "2024-03", "2024-04"],
                "revenue": [10.0, 20.0, 30.0, 40.0],
            }
        )
        result = rolling_metrics(
            frame,
            value_column="revenue",
            window=3,
            metrics=("mean", "sum"),
            order_by="period",
        )
        means = result.frame["rolling_mean_3"].tolist()
        assert pd.isna(means[0]) and pd.isna(means[1])
        assert means[2] == pytest.approx(20.0)
        assert means[3] == pytest.approx(30.0)
        assert result.frame["rolling_sum_3"].iloc[3] == pytest.approx(90.0)
        assert "trailing_window_no_future_leakage" in result.assumptions

    def test_moving_average_alias(self):
        frame = pd.DataFrame({"t": [1, 2, 3], "v": [1.0, 2.0, 3.0]})
        result = moving_average(
            frame, value_column="v", window=2, order_by="t"
        )
        assert result.operation_id == "moving_average"
        assert result.frame["rolling_mean_2"].iloc[1] == pytest.approx(1.5)

    def test_scenario_g_no_future_leakage_trailing(self):
        frame = pd.DataFrame(
            {
                "t": [1, 2, 3, 4],
                "v": [1.0, 100.0, 1.0, 1.0],
            }
        )
        result = rolling_metrics(
            frame, value_column="v", window=2, metrics=("mean",), order_by="t"
        )
        # Position 0 cannot see future 100
        assert pd.isna(result.frame["rolling_mean_2"].iloc[0])
        # Position 1 mean of [1,100] — uses current+past only
        assert result.frame["rolling_mean_2"].iloc[1] == pytest.approx(50.5)
        # Centered window is labeled non-causal
        centered = rolling_metrics(
            frame,
            value_column="v",
            window=3,
            metrics=("mean",),
            order_by="t",
            center=True,
        )
        assert "centered_window_non_causal_uses_future_observations" in centered.warnings

    def test_grouped_windows_isolated(self):
        frame = pd.DataFrame(
            {
                "branch": ["A", "A", "A", "B", "B", "B"],
                "t": [1, 2, 3, 1, 2, 3],
                "v": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
            }
        )
        result = rolling_metrics(
            frame,
            value_column="v",
            window=2,
            metrics=("mean",),
            order_by="t",
            group_by=["branch"],
        )
        a = result.frame.loc[result.frame["branch"] == "A", "rolling_mean_2"].tolist()
        b = result.frame.loc[result.frame["branch"] == "B", "rolling_mean_2"].tolist()
        assert a[1] == pytest.approx(1.5)
        assert b[1] == pytest.approx(15.0)


class TestTrend:
    def test_scenario_b_up_and_down(self):
        up = pd.DataFrame({"t": [1, 2, 3, 4], "v": [1.0, 2.0, 3.0, 4.0]})
        down = pd.DataFrame({"t": [1, 2, 3, 4], "v": [4.0, 3.0, 2.0, 1.0]})
        up_t = detect_trend(up, value_column="v", order_by="t")
        down_t = detect_trend(down, value_column="v", order_by="t")
        assert up_t.frame.iloc[0]["trend_direction"] == "up"
        assert up_t.frame.iloc[0]["trend_magnitude"] == pytest.approx(1.0)
        assert down_t.frame.iloc[0]["trend_direction"] == "down"
        assert down_t.frame.iloc[0]["trend_magnitude"] == pytest.approx(-1.0)

    def test_constant_and_insufficient(self):
        flat = pd.DataFrame({"t": [1, 2, 3], "v": [5.0, 5.0, 5.0]})
        short = pd.DataFrame({"t": [1, 2], "v": [1.0, 2.0]})
        assert detect_trend(flat, value_column="v", order_by="t").frame.iloc[0][
            "trend_direction"
        ] == "flat"
        assert (
            detect_trend(
                short, value_column="v", order_by="t", min_observations=3
            ).frame.iloc[0]["trend_status"]
            == "insufficient_data"
        )

    def test_scenario_c_grouped_branch_trends(self):
        frame = pd.DataFrame(
            {
                "branch": ["N"] * 4 + ["S"] * 4,
                "t": [1, 2, 3, 4, 1, 2, 3, 4],
                "v": [1, 2, 3, 4, 8, 6, 4, 2],
            }
        )
        result = detect_trend(
            frame, value_column="v", order_by="t", group_by=["branch"]
        )
        directions = dict(
            zip(result.frame["branch"], result.frame["trend_direction"], strict=True)
        )
        assert directions["N"] == "up"
        assert directions["S"] == "down"


class TestAnomalyAndSeasonality:
    def test_scenario_d_anomaly_flag_not_removed(self):
        values = [10.0] * 10 + [1000.0] + [10.0] * 5
        frame = pd.DataFrame({"t": list(range(len(values))), "v": values})
        original_len = len(frame)
        result = temporal_anomaly_candidates(
            frame,
            value_column="v",
            order_by="t",
            threshold=3.0,
            min_observations=8,
        )
        assert len(result.frame) == original_len
        assert result.candidate_count >= 1
        assert bool(result.frame.loc[10, "is_anomaly_candidate"])
        assert "anomaly_candidate_not_automatic_error" in result.warnings

    def test_scenario_e_seasonality(self):
        # Two full cycles of period 4
        pattern = [1.0, 2.0, 3.0, 2.0]
        values = pattern * 3
        frame = pd.DataFrame({"t": list(range(len(values))), "v": values})
        ok = seasonality_indicators(
            frame,
            value_column="v",
            order_by="t",
            seasonal_period=4,
            min_cycles=2,
        )
        assert ok.frame.iloc[0]["seasonality_status"] == "valid"
        assert ok.frame.iloc[0]["seasonality_strength"] == pytest.approx(1.0)

        short = pd.DataFrame({"t": [1, 2, 3, 4], "v": [1.0, 2.0, 1.0, 2.0]})
        insuf = seasonality_indicators(
            short,
            value_column="v",
            order_by="t",
            seasonal_period=4,
            min_cycles=2,
        )
        assert insuf.frame.iloc[0]["seasonality_status"] == "insufficient_data"

    def test_scenario_h_e2e(self):
        raw = pd.DataFrame(
            {
                "sale_date": pd.to_datetime(
                    [
                        "2024-01-01",
                        "2024-02-01",
                        "2024-03-01",
                        "2024-04-01",
                        "2024-05-01",
                        "2024-06-01",
                    ]
                ),
                "revenue": [10.0, 12.0, 14.0, 16.0, 18.0, 20.0],
            }
        )
        original = raw.copy(deep=True)
        agg = aggregate_by_period(
            raw,
            time_column="sale_date",
            frequency="month",
            aggregations=[{"column": "revenue", "fn": "sum", "name": "revenue_sum"}],
        )
        cmp_ = compare_periods(
            agg.frame,
            value_column="revenue_sum",
            baseline_period="2024-01",
            comparison_period="2024-02",
        )
        roll = rolling_metrics(
            agg.frame,
            value_column="revenue_sum",
            window=3,
            metrics=("mean",),
            order_by="period",
        )
        trend = detect_trend(
            agg.frame, value_column="revenue_sum", order_by="period"
        )
        assert float(cmp_.frame.iloc[0]["absolute_change"]) == pytest.approx(2.0)
        assert roll.frame["rolling_mean_3"].iloc[2] == pytest.approx(12.0)
        assert trend.frame.iloc[0]["trend_direction"] == "up"
        pd.testing.assert_frame_equal(raw, original)

    def test_resource_max_window(self):
        frame = pd.DataFrame({"t": [1, 2, 3], "v": [1.0, 2.0, 3.0]})
        with pytest.raises(Exception) as exc:
            rolling_metrics(
                frame,
                value_column="v",
                window=5,
                order_by="t",
                limits=TemporalLimits(max_window=3),
            )
        assert getattr(exc.value, "limit_name", None) == "max_window"
