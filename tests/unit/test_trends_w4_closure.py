"""G5-W4 closure: G5-10/11, forecast calendar alignment, facade delegation."""

from __future__ import annotations

import pandas as pd
import pytest

from aidatasetkit.core.exceptions import TrendsResourceLimitError, ValidationError
from aidatasetkit.facade import AIDataFacade
from aidatasetkit.trends import (
    TemporalLimits,
    aggregate_by_period,
    backtest_forecast,
    compare_datasets,
    compare_segments,
    detect_trend,
    rolling_metrics,
    seasonal_naive_forecast,
)


class TestDatasetCompareG510:
    def test_dataset_a_vs_b_numeric_report(self):
        left = pd.DataFrame({"revenue": [100.0, 200.0], "branch": ["N", "S"]})
        right = pd.DataFrame({"revenue": [80.0, 120.0], "branch": ["N", "S"]})
        result = compare_datasets(left, right, value_columns=["revenue"], statistic="mean")
        assert result.operation_id == "compare_datasets"
        assert result.fingerprints_equal is False
        rev = result.frame.loc[result.frame["column"] == "revenue"].iloc[0]
        assert float(rev["A_value"]) == pytest.approx(150.0)
        assert float(rev["B_value"]) == pytest.approx(100.0)
        assert float(rev["absolute_change"]) == pytest.approx(-50.0)
        assert float(rev["percentage_change"]) == pytest.approx(-100.0 / 3.0)
        assert "not_g7_relationship_discovery" in result.assumptions
        evidence = result.to_dict()
        assert evidence["kind"] == "calculated_statistic"


class TestSegmentCompareG511:
    def test_numeric_segment_comparison(self):
        frame = pd.DataFrame(
            {
                "branch": ["N", "N", "S", "S"],
                "revenue": [100.0, 200.0, 50.0, 70.0],
                "weight": [1.0, 1.0, 1.0, 3.0],
            }
        )
        result = compare_segments(
            frame,
            segment_column="branch",
            segment_a="N",
            segment_b="S",
            value_columns=["revenue"],
            statistic="mean",
        )
        row = result.frame.loc[result.frame["metric"] == "revenue"].iloc[0]
        assert float(row["a_value"]) == pytest.approx(150.0)
        assert float(row["b_value"]) == pytest.approx(60.0)
        assert float(row["absolute_change"]) == pytest.approx(-90.0)
        weighted = compare_segments(
            frame,
            segment_column="branch",
            segment_a="N",
            segment_b="S",
            value_columns=["revenue"],
            statistic="mean",
            weighted=True,
            weight_column="weight",
        )
        wrow = weighted.frame.loc[weighted.frame["metric"] == "revenue"].iloc[0]
        assert float(wrow["b_value"]) == pytest.approx((50 + 210) / 4.0)
        assert "numeric_segment_comparison_not_viz_only" in result.assumptions

    def test_missing_segment_warning(self):
        frame = pd.DataFrame({"branch": ["N", "N"], "revenue": [1.0, 2.0]})
        result = compare_segments(
            frame,
            segment_column="branch",
            segment_a="N",
            segment_b="S",
            value_columns=["revenue"],
        )
        assert "segment_b_missing" in result.warnings


class TestForecastCalendarAlignment:
    def test_calendar_gap_refused(self):
        frame = pd.DataFrame(
            {
                "period": ["2024-01", "2024-02", "2024-04", "2024-05", "2024-06", "2024-07"],
                "revenue": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            }
        )
        with pytest.raises(ValidationError, match="calendar gaps"):
            seasonal_naive_forecast(
                frame,
                value_column="revenue",
                order_by="period",
                horizon=1,
                train_cutoff="2024-07",
                seasonal_period=3,
                min_cycles=2,
                frequency="month",
            )

    def test_calendar_lag_not_positional_compression(self):
        # Contiguous history — calendar lag equals positional for this case
        frame = pd.DataFrame(
            {
                "period": [f"2024-{m:02d}" for m in range(1, 7)],
                "revenue": [100.0, 120.0, 80.0, 100.0, 120.0, 80.0],
            }
        )
        result = seasonal_naive_forecast(
            frame,
            value_column="revenue",
            order_by="period",
            horizon=5,
            train_cutoff="2024-06",
            seasonal_period=3,
            min_cycles=2,
            frequency="month",
        )
        assert list(result.frame["forecast_value"]) == [100.0, 120.0, 80.0, 100.0, 120.0]


class TestFacadeDelegation:
    def test_facade_compare_and_forecast(self):
        facade = AIDataFacade(target="revenue")
        frame = pd.DataFrame(
            {
                "period": ["2024-01", "2024-02", "2024-03"],
                "branch": ["N", "S", "N"],
                "revenue": [10.0, 20.0, 30.0],
            }
        )
        left = pd.DataFrame({"revenue": [10.0, 20.0]})
        right = pd.DataFrame({"revenue": [12.0, 18.0]})
        ds = facade.compare_datasets(left, right, value_columns=["revenue"])
        assert ds.left_row_count == 2
        seg = facade.compare_segments(
            frame,
            segment_column="branch",
            segment_a="N",
            segment_b="S",
            value_columns=["revenue"],
        )
        assert seg.operation_id == "compare_segments"
        fc = facade.forecast(
            frame[["period", "revenue"]].drop_duplicates("period"),
            value_column="revenue",
            order_by="period",
            method="naive",
            horizon=1,
            train_cutoff="2024-03",
            frequency="month",
        )
        assert float(fc.frame["forecast_value"].iloc[0]) == 30.0


class TestEndToEndW4:
    def test_scenario_a_complete_sales_analysis(self):
        raw = pd.DataFrame(
            {
                "sale_date": pd.to_datetime(
                    [
                        "2024-01-05",
                        "2024-01-20",
                        "2024-02-10",
                        "2024-03-01",
                        "2024-03-15",
                        "2024-04-01",
                        "2024-05-01",
                        "2024-06-01",
                        "2024-07-01",
                        "2024-08-01",
                        "2024-09-01",
                    ]
                ),
                "branch": ["N", "S", "N", "S", "N", "N", "S", "N", "S", "N", "S"],
                "revenue": [40, 60, 50, 30, 45, 55, 35, 60, 40, 70, 50],
            }
        )
        original = raw.copy(deep=True)
        agg = aggregate_by_period(
            raw,
            time_column="sale_date",
            frequency="month",
            aggregations=[{"column": "revenue", "fn": "sum", "name": "revenue_sum"}],
            group_by=["branch"],
        )
        _ = rolling_metrics(
            agg.frame,
            value_column="revenue_sum",
            window=3,
            order_by="period",
            group_by=["branch"],
        )
        _ = detect_trend(
            agg.frame, value_column="revenue_sum", order_by="period", group_by=["branch"]
        )
        seg = compare_segments(
            raw,
            segment_column="branch",
            segment_a="N",
            segment_b="S",
            value_columns=["revenue"],
            statistic="sum",
        )
        assert seg.frame.loc[seg.frame["metric"] == "revenue", "a_value"].notna().all()
        monthly = aggregate_by_period(
            raw,
            time_column="sale_date",
            frequency="month",
            aggregations=[{"column": "revenue", "fn": "sum", "name": "revenue_sum"}],
        )
        observed = monthly.frame.copy()
        assert len(observed) >= 6
        fc = seasonal_naive_forecast(
            observed,
            value_column="revenue_sum",
            order_by="period",
            horizon=2,
            train_cutoff=str(observed["period"].iloc[-1]),
            seasonal_period=3,
            min_cycles=2,
            frequency="month",
        )
        assert len(fc.frame) == 2
        bt = backtest_forecast(
            observed,
            value_column="revenue_sum",
            order_by="period",
            method="naive",
            horizon=1,
            frequency="month",
            min_train=3,
        )
        assert bt.mae is not None
        a = pd.DataFrame({"revenue": raw.loc[raw["branch"] == "N", "revenue"]})
        b = pd.DataFrame({"revenue": raw.loc[raw["branch"] == "S", "revenue"]})
        ds = compare_datasets(a, b, value_columns=["revenue"])
        assert ds.left_row_count > 0 and ds.right_row_count > 0
        pd.testing.assert_frame_equal(raw, original)


class TestBacktestResourceGate:
    """CTO-019 mandatory backtesting resource protection."""

    @staticmethod
    def _series(n: int) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "t": list(range(n)),
                "v": [float(i) for i in range(n)],
                "pii": [f"secret-{i}@example.com" for i in range(n)],
            }
        )

    def test_supported_backtest_within_limits(self):
        frame = self._series(40)
        result = backtest_forecast(
            frame,
            value_column="v",
            order_by="t",
            method="naive",
            horizon=2,
            min_train=10,
            limits=TemporalLimits(max_backtest_origins=50, max_backtest_evaluations=200),
        )
        assert result.valid_evaluation_count > 0
        assert result.mae is not None

    def test_excessive_origins_rejected_before_loop(self):
        frame = self._series(80)
        original = frame.copy(deep=True)
        with pytest.raises(TrendsResourceLimitError) as exc:
            backtest_forecast(
                frame,
                value_column="v",
                order_by="t",
                method="naive",
                horizon=1,
                min_train=5,
                limits=TemporalLimits(max_backtest_origins=10),
            )
        assert exc.value.limit_name == "max_backtest_origins"
        assert "secret-" not in str(exc.value)
        assert "@example.com" not in str(exc.value)
        pd.testing.assert_frame_equal(frame, original)

    def test_excessive_horizon_rejected_before_loop(self):
        frame = self._series(20)
        original = frame.copy(deep=True)
        with pytest.raises(TrendsResourceLimitError) as exc:
            backtest_forecast(
                frame,
                value_column="v",
                order_by="t",
                method="naive",
                horizon=50,
                min_train=5,
                limits=TemporalLimits(max_horizon=5, max_backtest_origins=100),
            )
        assert exc.value.limit_name == "max_horizon"
        pd.testing.assert_frame_equal(frame, original)

    def test_excessive_projected_evaluations_rejected(self):
        frame = self._series(60)
        original = frame.copy(deep=True)
        with pytest.raises(TrendsResourceLimitError) as exc:
            backtest_forecast(
                frame,
                value_column="v",
                order_by="t",
                method="naive",
                horizon=10,
                min_train=5,
                limits=TemporalLimits(
                    max_backtest_origins=100,
                    max_backtest_evaluations=100,
                ),
            )
        assert exc.value.limit_name == "max_backtest_evaluations"
        # origins = range(min_train-1 .. n-2) inclusive → 55 for n=60, min_train=5
        assert exc.value.observed_value == 55 * 10
        pd.testing.assert_frame_equal(frame, original)

    def test_default_limits_reject_full_history_daily_scale(self):
        # Mirrors CTO-019 hung bench class: ~4k periods under prior 10k origin default.
        frame = self._series(4200)
        with pytest.raises(TrendsResourceLimitError) as exc:
            backtest_forecast(
                frame,
                value_column="v",
                order_by="t",
                method="naive",
                horizon=7,
                min_train=30,
            )
        assert exc.value.limit_name == "max_backtest_origins"
        assert exc.value.configured_limit == 2000
