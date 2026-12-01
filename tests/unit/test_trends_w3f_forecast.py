"""G5-W3F deterministic forecasting tests (G5-15)."""

from __future__ import annotations

import pandas as pd
import pytest

from aidatasetkit.core.exceptions import TrendsResourceLimitError, ValidationError
from aidatasetkit.trends import (
    TemporalLimits,
    aggregate_by_period,
    backtest_forecast,
    compare_periods,
    detect_trend,
    mean_absolute_error,
    mean_absolute_percentage_error,
    naive_forecast,
    rolling_metrics,
    seasonal_naive_forecast,
)


class TestNaiveAndSeasonal:
    def test_scenario_a_naive_monthly(self):
        frame = pd.DataFrame(
            {
                "period": ["2024-01", "2024-02", "2024-03"],
                "revenue": [100.0, 120.0, 140.0],
            }
        )
        result = naive_forecast(
            frame,
            value_column="revenue",
            order_by="period",
            horizon=3,
            train_cutoff="2024-03",
            frequency="month",
        )
        assert list(result.frame["forecast_value"]) == [140.0, 140.0, 140.0]
        assert list(result.frame["forecast_timestamp"]) == [
            "2024-04",
            "2024-05",
            "2024-06",
        ]
        assert result.method == "naive"
        assert "kind" in result.to_dict()

    def test_scenario_b_seasonal_naive(self):
        frame = pd.DataFrame(
            {
                "t": [1, 2, 3, 4, 5, 6],
                "v": [100.0, 120.0, 80.0, 100.0, 120.0, 80.0],
            }
        )
        result = seasonal_naive_forecast(
            frame,
            value_column="v",
            order_by="t",
            horizon=5,
            train_cutoff=6,
            seasonal_period=3,
            min_cycles=2,
        )
        assert list(result.frame["forecast_value"]) == [
            100.0,
            120.0,
            80.0,
            100.0,
            120.0,
        ]
        assert list(result.frame["forecast_timestamp"]) == [7, 8, 9, 10, 11]

    def test_scenario_c_future_leakage(self):
        base = pd.DataFrame(
            {
                "period": ["2024-01", "2024-02", "2024-03", "2024-04", "2024-05"],
                "revenue": [10.0, 20.0, 30.0, 999.0, 888.0],
            }
        )
        a = naive_forecast(
            base,
            value_column="revenue",
            order_by="period",
            horizon=2,
            train_cutoff="2024-03",
            frequency="month",
        )
        mutated = base.copy()
        mutated.loc[mutated["period"] >= "2024-04", "revenue"] = -1.0
        b = naive_forecast(
            mutated,
            value_column="revenue",
            order_by="period",
            horizon=2,
            train_cutoff="2024-03",
            frequency="month",
        )
        assert list(a.frame["forecast_value"]) == list(b.frame["forecast_value"]) == [
            30.0,
            30.0,
        ]
        assert a.output_fingerprint == b.output_fingerprint

    def test_scenario_d_insufficient_seasonal(self):
        frame = pd.DataFrame({"t": [1, 2, 3], "v": [1.0, 2.0, 3.0]})
        with pytest.raises(ValidationError, match="Seasonal-naive requires"):
            seasonal_naive_forecast(
                frame,
                value_column="v",
                order_by="t",
                horizon=1,
                train_cutoff=3,
                seasonal_period=3,
                min_cycles=2,
            )

    def test_scenario_e_missing_not_zero_filled(self):
        frame = pd.DataFrame({"t": [1, 2, 3], "v": [1.0, None, 3.0]})
        with pytest.raises(ValidationError, match="missing/non-finite"):
            naive_forecast(
                frame,
                value_column="v",
                order_by="t",
                horizon=1,
                train_cutoff=3,
            )
        dropped = naive_forecast(
            frame,
            value_column="v",
            order_by="t",
            horizon=1,
            train_cutoff=3,
            missing_target="drop",
        )
        assert dropped.frame["forecast_value"].iloc[0] == 3.0


class TestBacktestAndMetrics:
    def test_scenario_f_backtesting_mae(self):
        # Linear series: naive one-step from t has error |1|
        frame = pd.DataFrame({"t": list(range(1, 9)), "v": [float(x) for x in range(1, 9)]})
        result = backtest_forecast(
            frame,
            value_column="v",
            order_by="t",
            method="naive",
            horizon=1,
            min_train=3,
            step=1,
        )
        assert result.valid_evaluation_count > 0
        assert result.mae == pytest.approx(1.0)
        assert result.rmse == pytest.approx(1.0)
        # Each prediction uses only history at origin: check first origin
        first = result.frame.iloc[0]
        assert first["origin_timestamp"] == 3
        assert first["predicted"] == 3.0
        assert first["actual"] == 4.0

    def test_scenario_g_mape_undefined_at_zero_actual(self):
        mape, status, excluded = mean_absolute_percentage_error([0.0, 10.0], [1.0, 12.0])
        assert mape is None
        assert status == "undefined"
        assert excluded == 1
        assert mean_absolute_error([0.0, 10.0], [1.0, 12.0]) == pytest.approx(1.5)

    def test_scenario_h_resource_horizon(self):
        frame = pd.DataFrame({"t": [1, 2, 3], "v": [1.0, 2.0, 3.0]})
        with pytest.raises(TrendsResourceLimitError) as exc:
            naive_forecast(
                frame,
                value_column="v",
                order_by="t",
                horizon=100,
                train_cutoff=3,
                limits=TemporalLimits(max_horizon=10),
            )
        assert exc.value.limit_name == "max_horizon"

    def test_baseline_comparison_shared_origins(self):
        pattern = [100.0, 120.0, 80.0]
        values = pattern * 4
        frame = pd.DataFrame({"t": list(range(1, len(values) + 1)), "v": values})
        naive = backtest_forecast(
            frame, value_column="v", order_by="t", method="naive", horizon=1, min_train=6
        )
        seasonal = backtest_forecast(
            frame,
            value_column="v",
            order_by="t",
            method="seasonal_naive",
            horizon=1,
            seasonal_period=3,
            min_cycles=2,
            min_train=6,
        )
        assert naive.valid_evaluation_count > 0
        assert seasonal.valid_evaluation_count > 0
        assert seasonal.mae is not None and naive.mae is not None
        # Seasonal should fit this pattern better (not a universal claim — scenario check)
        assert seasonal.mae <= naive.mae

    def test_scenario_i_e2e(self):
        # Three full seasonal cycles so walk-forward backtest has OOS actuals.
        months = pd.date_range("2024-01-01", periods=9, freq="MS")
        revenue = [100.0, 120.0, 80.0] * 3
        raw = pd.DataFrame({"sale_date": months, "revenue": revenue})
        original = raw.copy(deep=True)
        agg = aggregate_by_period(
            raw,
            time_column="sale_date",
            frequency="month",
            aggregations=[{"column": "revenue", "fn": "sum", "name": "revenue_sum"}],
        )
        _ = compare_periods(
            agg.frame,
            value_column="revenue_sum",
            baseline_period="2024-01",
            comparison_period="2024-02",
        )
        _ = rolling_metrics(
            agg.frame,
            value_column="revenue_sum",
            window=3,
            order_by="period",
        )
        _ = detect_trend(agg.frame, value_column="revenue_sum", order_by="period")
        fc = seasonal_naive_forecast(
            agg.frame,
            value_column="revenue_sum",
            order_by="period",
            horizon=3,
            train_cutoff="2024-06",
            seasonal_period=3,
            min_cycles=2,
            frequency="month",
        )
        assert list(fc.frame["forecast_value"]) == [100.0, 120.0, 80.0]
        bt = backtest_forecast(
            agg.frame,
            value_column="revenue_sum",
            order_by="period",
            method="seasonal_naive",
            horizon=1,
            seasonal_period=3,
            min_cycles=2,
            frequency="month",
            min_train=6,
        )
        assert bt.valid_evaluation_count > 0
        assert bt.mae is not None
        pd.testing.assert_frame_equal(raw, original)

    def test_immutability_and_determinism(self):
        frame = pd.DataFrame(
            {"period": ["2024-01", "2024-02", "2024-03"], "revenue": [1.0, 2.0, 3.0]}
        )
        original = frame.copy(deep=True)
        a = naive_forecast(
            frame,
            value_column="revenue",
            order_by="period",
            horizon=2,
            train_cutoff="2024-03",
            frequency="month",
        )
        b = naive_forecast(
            frame,
            value_column="revenue",
            order_by="period",
            horizon=2,
            train_cutoff="2024-03",
            frequency="month",
        )
        assert a.output_fingerprint == b.output_fingerprint
        pd.testing.assert_frame_equal(frame, original)
