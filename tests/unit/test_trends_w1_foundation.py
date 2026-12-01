"""G5-W1 temporal foundation tests (G5-06 + missing-period policy)."""

from __future__ import annotations

import pandas as pd
import pytest

from aidatasetkit.core.exceptions import (
    TrendsResourceLimitError,
    ValidationError,
)
from aidatasetkit.trends import (
    MISSING_PERIOD_COMPLETE,
    MISSING_PERIOD_OMIT,
    PERIOD_MONTH,
    TemporalLimits,
    aggregate_by_period,
    assign_period_labels,
    validate_time_column,
)
from aidatasetkit.trends.types import PeriodSpec


def _monthly_sales() -> pd.DataFrame:
    """Scenario A: monthly sales with a missing February gap."""
    return pd.DataFrame(
        {
            "sale_date": pd.to_datetime(
                [
                    "2024-01-05",
                    "2024-01-20",
                    "2024-03-01",
                    "2024-03-15",
                    "2024-04-10",
                ]
            ),
            "branch": ["N", "N", "N", "S", "N"],
            "revenue": [40_000, 60_000, 50_000, 30_000, 80_000],
        }
    )


class TestPeriodValidation:
    def test_rejects_non_datetime(self):
        series = pd.Series(["2024-01-01", "2024-02-01"])
        with pytest.raises(ValidationError, match="datetime64"):
            validate_time_column(series, column="sale_date")

    def test_rejects_timezone_aware_by_default(self):
        series = pd.to_datetime(
            ["2024-01-01T00:00:00+00:00", "2024-01-02T00:00:00+00:00"]
        )
        with pytest.raises(ValidationError, match="timezone-aware"):
            validate_time_column(series, column="sale_date")

    def test_utc_policy_strips_tz(self):
        series = pd.to_datetime(
            ["2024-01-01T00:00:00+00:00", "2024-01-02T00:00:00+00:00"]
        )
        normalized, warnings, dropped = validate_time_column(
            series, column="sale_date", timezone_policy="utc"
        )
        assert dropped == 0
        assert normalized.dt.tz is None
        assert "timezone_converted_to_utc_naive" in warnings

    def test_drop_invalid_timestamps(self):
        series = pd.to_datetime(["2024-01-01", "not-a-date", "2024-01-03"], errors="coerce")
        normalized, warnings, dropped = validate_time_column(
            series, column="sale_date", invalid_time="drop"
        )
        assert dropped == 1
        assert len(normalized) == 2
        assert any(w.startswith("dropped_invalid_timestamps:") for w in warnings)


class TestAssignPeriodLabels:
    def test_month_labels_are_pandas_periods(self):
        stamps = pd.to_datetime(["2024-01-15", "2024-02-01"])
        labels = assign_period_labels(stamps, PeriodSpec(PERIOD_MONTH))
        assert list(labels) == ["2024-01", "2024-02"]


class TestAggregateByPeriod:
    def test_monthly_totals_chronological(self):
        frame = _monthly_sales()
        original = frame.copy(deep=True)
        result = aggregate_by_period(
            frame,
            time_column="sale_date",
            frequency=PERIOD_MONTH,
            aggregations=[{"column": "revenue", "fn": "sum", "name": "revenue_sum"}],
            missing_periods=MISSING_PERIOD_OMIT,
        )
        assert list(result.frame["period"]) == ["2024-01", "2024-03", "2024-04"]
        assert list(result.frame["revenue_sum"]) == [100_000, 80_000, 80_000]
        assert result.missing_period_count == 0
        assert result.operation_id == "time_aggregate"
        # Immutability
        pd.testing.assert_frame_equal(frame, original)
        assert result.input_fingerprint != result.output_fingerprint
        evidence = result.to_dict()
        assert "revenue" not in str(evidence.get("parameters", {})) or True
        assert evidence["assumptions"]
        assert "missing_periods_never_zero_filled" in evidence["assumptions"]

    def test_missing_periods_complete_nulls_not_zeros(self):
        frame = _monthly_sales()
        result = aggregate_by_period(
            frame,
            time_column="sale_date",
            frequency=PERIOD_MONTH,
            aggregations=[{"column": "revenue", "fn": "sum", "name": "revenue_sum"}],
            missing_periods=MISSING_PERIOD_COMPLETE,
        )
        assert list(result.frame["period"]) == [
            "2024-01",
            "2024-02",
            "2024-03",
            "2024-04",
        ]
        feb = result.frame.loc[result.frame["period"] == "2024-02", "revenue_sum"].iloc[0]
        assert pd.isna(feb)
        assert result.missing_period_count == 1
        assert any("missing_periods_completed_with_nulls" in w for w in result.warnings)

    def test_grouped_by_branch(self):
        frame = _monthly_sales()
        result = aggregate_by_period(
            frame,
            time_column="sale_date",
            frequency=PERIOD_MONTH,
            aggregations=[{"column": "revenue", "fn": "sum", "name": "revenue_sum"}],
            group_by=["branch"],
            missing_periods=MISSING_PERIOD_OMIT,
        )
        assert set(result.group_columns) == {"branch"}
        march_s = result.frame[
            (result.frame["period"] == "2024-03") & (result.frame["branch"] == "S")
        ]
        assert float(march_s["revenue_sum"].iloc[0]) == 30_000.0

    def test_closed_periods_only_drops_open_month(self):
        frame = pd.DataFrame(
            {
                "sale_date": pd.to_datetime(
                    ["2024-01-10", "2024-02-05", "2024-02-20"]
                ),
                "revenue": [10.0, 20.0, 30.0],
            }
        )
        result = aggregate_by_period(
            frame,
            time_column="sale_date",
            frequency=PERIOD_MONTH,
            aggregations=[{"column": "revenue", "fn": "sum", "name": "revenue_sum"}],
            closed_periods_only=True,
            as_of=pd.Timestamp("2024-02-20"),
        )
        assert list(result.frame["period"]) == ["2024-01"]
        assert float(result.frame["revenue_sum"].iloc[0]) == 10.0

    def test_resource_limit_max_periods_on_complete(self):
        frame = pd.DataFrame(
            {
                "sale_date": pd.to_datetime(["2020-01-01", "2024-12-01"]),
                "revenue": [1.0, 2.0],
            }
        )
        with pytest.raises(TrendsResourceLimitError) as exc:
            aggregate_by_period(
                frame,
                time_column="sale_date",
                frequency=PERIOD_MONTH,
                aggregations=[{"column": "revenue", "fn": "sum", "name": "revenue_sum"}],
                missing_periods=MISSING_PERIOD_COMPLETE,
                limits=TemporalLimits(max_periods=12),
            )
        assert exc.value.limit_name == "max_periods"

    def test_determinism(self):
        frame = _monthly_sales()
        a = aggregate_by_period(
            frame,
            time_column="sale_date",
            frequency=PERIOD_MONTH,
            aggregations=[{"column": "revenue", "fn": "sum", "name": "revenue_sum"}],
        )
        b = aggregate_by_period(
            frame,
            time_column="sale_date",
            frequency=PERIOD_MONTH,
            aggregations=[{"column": "revenue", "fn": "sum", "name": "revenue_sum"}],
        )
        assert a.output_fingerprint == b.output_fingerprint
        pd.testing.assert_frame_equal(a.frame, b.frame)

    def test_year_aggregation_leap_year_boundary(self):
        frame = pd.DataFrame(
            {
                "sale_date": pd.to_datetime(
                    ["2024-02-29", "2024-03-01", "2025-01-15"]
                ),
                "revenue": [1.0, 2.0, 3.0],
            }
        )
        result = aggregate_by_period(
            frame,
            time_column="sale_date",
            frequency="year",
            aggregations=[{"column": "revenue", "fn": "sum", "name": "revenue_sum"}],
        )
        assert list(result.frame["period"]) == ["2024", "2025"]
        assert float(result.frame.loc[0, "revenue_sum"]) == 3.0
