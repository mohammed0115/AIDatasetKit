"""Temporal analytics foundation (G5).

Calendar period aggregation reuses G3 ``group_aggregate``. Comparison, rolling
windows, and forecasting live in later G5 waves — not here.
"""

from aidatasetkit.trends.aggregate import TIME_AGGREGATE, aggregate_by_period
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
    "INVALID_TIME_DROP",
    "INVALID_TIME_RAISE",
    "MISSING_PERIOD_COMPLETE",
    "MISSING_PERIOD_OMIT",
    "PERIOD_DAY",
    "PERIOD_MONTH",
    "PERIOD_QUARTER",
    "PERIOD_WEEK",
    "PERIOD_YEAR",
    "PeriodSpec",
    "TIME_AGGREGATE",
    "TIMEZONE_REQUIRE_NAIVE",
    "TIMEZONE_UTC",
    "TemporalLimits",
    "TemporalResult",
    "aggregate_by_period",
    "assign_period_labels",
    "period_range_labels",
    "validate_time_column",
]
