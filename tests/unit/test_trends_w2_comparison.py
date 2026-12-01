"""G5-W2 temporal comparison tests (G5-01/02/03/12/13/14)."""

from __future__ import annotations

import pandas as pd
import pytest

from aidatasetkit.trends import (
    STATUS_UNDEFINED_MISSING_BASELINE,
    STATUS_UNDEFINED_ZERO_BASELINE,
    STATUS_VALID,
    absolute_change,
    actual_vs_target,
    aggregate_by_period,
    before_after,
    compare_periods,
    percentage_change,
    period_over_period,
)


class TestScalarChanges:
    def test_scenario_a_decline(self):
        result = percentage_change(100_000, 80_000)
        assert result.absolute_change == -20_000
        assert result.percentage_change == -20.0
        assert result.absolute_status == STATUS_VALID
        assert result.percentage_status == STATUS_VALID

    def test_scenario_b_zero_baseline(self):
        result = percentage_change(0, 25_000)
        assert result.absolute_change == 25_000
        assert result.percentage_change is None
        assert result.percentage_status == STATUS_UNDEFINED_ZERO_BASELINE
        assert result.absolute_status == STATUS_VALID

    def test_scenario_e_negative_baseline(self):
        result = percentage_change(-50.0, -40.0)
        assert result.absolute_change == pytest.approx(10.0)
        assert result.percentage_change == pytest.approx(-20.0)
        assert "negative_baseline_signed_relative_change" in result.warnings
        assert result.percentage_status == STATUS_VALID

    def test_missing_baseline(self):
        result = absolute_change(None, 10)
        assert result.absolute_status == STATUS_UNDEFINED_MISSING_BASELINE
        assert result.absolute_change is None


class TestPeriodComparisons:
    def test_period_over_period_and_explicit(self):
        frame = pd.DataFrame(
            {
                "period": ["2024-01", "2024-02"],
                "revenue_sum": [100_000.0, 80_000.0],
            }
        )
        pop = period_over_period(
            frame,
            value_column="revenue_sum",
            frequency="month",
        )
        feb = pop.frame.loc[pop.frame["comparison_period"] == "2024-02"].iloc[0]
        assert float(feb["baseline_value"]) == 100_000.0
        assert float(feb["comparison_value"]) == 80_000.0
        assert float(feb["absolute_change"]) == -20_000.0
        assert float(feb["percentage_change"]) == -20.0

        explicit = compare_periods(
            frame,
            value_column="revenue_sum",
            baseline_period="2024-01",
            comparison_period="2024-02",
        )
        assert len(explicit.frame) == 1
        assert float(explicit.frame.iloc[0]["percentage_change"]) == -20.0

    def test_scenario_c_missing_period_not_zero(self):
        frame = pd.DataFrame(
            {
                "period": ["2024-03"],
                "revenue_sum": [50_000.0],
            }
        )
        result = period_over_period(
            frame, value_column="revenue_sum", frequency="month"
        )
        row = result.frame.iloc[0]
        assert pd.isna(row["baseline_value"])
        assert float(row["comparison_value"]) == 50_000.0
        assert row["percentage_status"] == STATUS_UNDEFINED_MISSING_BASELINE
        assert pd.isna(row["absolute_change"])

    def test_scenario_d_branch_groups(self):
        frame = pd.DataFrame(
            {
                "period": ["2024-01", "2024-01", "2024-02", "2024-02"],
                "branch": ["N", "S", "N", "S"],
                "revenue_sum": [100.0, 50.0, 80.0, 75.0],
            }
        )
        result = period_over_period(
            frame,
            value_column="revenue_sum",
            frequency="month",
            group_by=["branch"],
        )
        feb = result.frame.loc[result.frame["comparison_period"] == "2024-02"]
        north = feb.loc[feb["branch"] == "N"].iloc[0]
        south = feb.loc[feb["branch"] == "S"].iloc[0]
        assert float(north["percentage_change"]) == -20.0
        assert float(south["percentage_change"]) == 50.0

    def test_scenario_f_incomplete_flag(self):
        frame = pd.DataFrame(
            {
                "period": ["2024-01", "2024-02"],
                "revenue_sum": [100.0, 40.0],
            }
        )
        result = compare_periods(
            frame,
            value_column="revenue_sum",
            baseline_period="2024-01",
            comparison_period="2024-02",
            comparison_incomplete=True,
        )
        assert result.frame.iloc[0]["comparison_fairness"] == "incomplete"
        assert "incomplete_period_comparison_not_equivalent" in result.warnings

    def test_before_after_and_actual_vs_target(self):
        frame = pd.DataFrame(
            {
                "period": ["2024-01", "2024-02"],
                "revenue_sum": [100.0, 110.0],
            }
        )
        ba = before_after(
            frame,
            value_column="revenue_sum",
            before_period="2024-01",
            after_period="2024-02",
        )
        assert ba.operation_id == "before_after"
        assert float(ba.frame.iloc[0]["percentage_change"]) == 10.0

        targets = pd.DataFrame(
            {
                "branch": ["N", "S"],
                "actual": [90.0, 120.0],
                "target": [100.0, 100.0],
            }
        )
        avt = actual_vs_target(
            targets, actual_column="actual", target_column="target", group_by=["branch"]
        )
        north = avt.frame.loc[avt.frame["branch"] == "N"].iloc[0]
        assert float(north["absolute_change"]) == -10.0
        assert float(north["percentage_change"]) == -10.0

    def test_scenario_g_end_to_end_g3_g5(self):
        raw = pd.DataFrame(
            {
                "sale_date": pd.to_datetime(
                    ["2024-01-05", "2024-01-20", "2024-02-10", "2024-02-18"]
                ),
                "revenue": [40_000.0, 60_000.0, 50_000.0, 30_000.0],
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
        assert float(cmp_.frame.iloc[0]["baseline_value"]) == 100_000.0
        assert float(cmp_.frame.iloc[0]["comparison_value"]) == 80_000.0
        assert float(cmp_.frame.iloc[0]["absolute_change"]) == -20_000.0
        assert float(cmp_.frame.iloc[0]["percentage_change"]) == -20.0
        pd.testing.assert_frame_equal(raw, original)
        evidence = cmp_.to_dict()
        assert evidence["operation_id"] == "compare_periods"
        assert "zero_baseline_percentage_undefined" in evidence["assumptions"]

    def test_zero_baseline_in_table(self):
        frame = pd.DataFrame(
            {
                "period": ["2024-01", "2024-02"],
                "revenue_sum": [0.0, 25_000.0],
            }
        )
        result = compare_periods(
            frame,
            value_column="revenue_sum",
            baseline_period="2024-01",
            comparison_period="2024-02",
        )
        row = result.frame.iloc[0]
        assert float(row["absolute_change"]) == 25_000.0
        assert pd.isna(row["percentage_change"])
        assert row["percentage_status"] == STATUS_UNDEFINED_ZERO_BASELINE

    def test_determinism_and_immutability(self):
        frame = pd.DataFrame(
            {
                "period": ["2024-01", "2024-02"],
                "revenue_sum": [10.0, 12.0],
            }
        )
        original = frame.copy(deep=True)
        a = period_over_period(frame, value_column="revenue_sum", frequency="month")
        b = period_over_period(frame, value_column="revenue_sum", frequency="month")
        assert a.output_fingerprint == b.output_fingerprint
        pd.testing.assert_frame_equal(frame, original)
