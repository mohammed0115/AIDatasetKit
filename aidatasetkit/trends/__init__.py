"""Temporal analytics foundation (G5).

Calendar period aggregation reuses G3 ``group_aggregate``. Comparison, rolling
windows, and forecasting live in later G5 waves — not here.
"""

from aidatasetkit.trends.aggregate import TIME_AGGREGATE, aggregate_by_period
from aidatasetkit.trends.compare import (
    ACTUAL_VS_TARGET,
    BEFORE_AFTER,
    COMPARE_PERIODS,
    PERIOD_OVER_PERIOD,
    STATUS_UNDEFINED_MISSING_BASELINE,
    STATUS_UNDEFINED_MISSING_COMPARISON,
    STATUS_UNDEFINED_ZERO_BASELINE,
    STATUS_VALID,
    ChangeComputation,
    ComparisonResult,
    absolute_change,
    actual_vs_target,
    before_after,
    compare_periods,
    percentage_change,
    period_over_period,
)
from aidatasetkit.trends.periods import (
    assign_period_labels,
    period_range_labels,
    validate_time_column,
)
from aidatasetkit.trends.types import (
    INVALID_TIME_DROP,
    INVALID_TIME_RAISE,
    MISSING_PERIOD_COMPLETE,
    MISSING_PERIOD_OMIT,
    PERIOD_DAY,
    PERIOD_MONTH,
    PERIOD_QUARTER,
    PERIOD_WEEK,
    PERIOD_YEAR,
    TIMEZONE_REQUIRE_NAIVE,
    TIMEZONE_UTC,
    PeriodSpec,
    TemporalLimits,
    TemporalResult,
)

__all__ = [
    "ACTUAL_VS_TARGET",
    "BEFORE_AFTER",
    "COMPARE_PERIODS",
    "ChangeComputation",
    "ComparisonResult",
    "INVALID_TIME_DROP",
    "INVALID_TIME_RAISE",
    "MISSING_PERIOD_COMPLETE",
    "MISSING_PERIOD_OMIT",
    "PERIOD_DAY",
    "PERIOD_MONTH",
    "PERIOD_OVER_PERIOD",
    "PERIOD_QUARTER",
    "PERIOD_WEEK",
    "PERIOD_YEAR",
    "PeriodSpec",
    "STATUS_UNDEFINED_MISSING_BASELINE",
    "STATUS_UNDEFINED_MISSING_COMPARISON",
    "STATUS_UNDEFINED_ZERO_BASELINE",
    "STATUS_VALID",
    "TIME_AGGREGATE",
    "TIMEZONE_REQUIRE_NAIVE",
    "TIMEZONE_UTC",
    "TemporalLimits",
    "TemporalResult",
    "absolute_change",
    "actual_vs_target",
    "aggregate_by_period",
    "assign_period_labels",
    "before_after",
    "compare_periods",
    "percentage_change",
    "period_over_period",
    "period_range_labels",
    "validate_time_column",
]
