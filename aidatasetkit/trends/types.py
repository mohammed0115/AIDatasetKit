"""Contracts for temporal analytics (G5 foundation).

Period labels are calendar periods, not rolling windows. Missing periods are
never silently filled with zero. Ambiguous date formats are refused upstream
via explicit ``parse_dates`` (G3); this layer requires datetime64 values.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from aidatasetkit.core.arguments import is_option, require_instance
from aidatasetkit.core.exceptions import ValidationError

__all__ = [
    "PERIOD_DAY",
    "PERIOD_WEEK",
    "PERIOD_MONTH",
    "PERIOD_QUARTER",
    "PERIOD_YEAR",
    "PERIOD_FREQUENCIES",
    "MISSING_PERIOD_OMIT",
    "MISSING_PERIOD_COMPLETE",
    "MISSING_PERIOD_POLICIES",
    "TIMEZONE_REQUIRE_NAIVE",
    "TIMEZONE_UTC",
    "TIMEZONE_POLICIES",
    "INVALID_TIME_RAISE",
    "INVALID_TIME_DROP",
    "INVALID_TIME_POLICIES",
    "TemporalLimits",
    "PeriodSpec",
    "TemporalResult",
]

PERIOD_DAY = "day"
PERIOD_WEEK = "week"
PERIOD_MONTH = "month"
PERIOD_QUARTER = "quarter"
PERIOD_YEAR = "year"
PERIOD_FREQUENCIES = frozenset(
    {PERIOD_DAY, PERIOD_WEEK, PERIOD_MONTH, PERIOD_QUARTER, PERIOD_YEAR}
)

MISSING_PERIOD_OMIT = "omit"
MISSING_PERIOD_COMPLETE = "complete"
MISSING_PERIOD_POLICIES = frozenset(
    {MISSING_PERIOD_OMIT, MISSING_PERIOD_COMPLETE}
)

TIMEZONE_REQUIRE_NAIVE = "require_naive"
TIMEZONE_UTC = "utc"
TIMEZONE_POLICIES = frozenset({TIMEZONE_REQUIRE_NAIVE, TIMEZONE_UTC})

INVALID_TIME_RAISE = "raise"
INVALID_TIME_DROP = "drop"
INVALID_TIME_POLICIES = frozenset({INVALID_TIME_RAISE, INVALID_TIME_DROP})

_DEFAULT_MAX_ROWS = 1_000_000
_DEFAULT_MAX_COLUMNS = 1_000
_DEFAULT_MAX_CELLS = 10_000_000
_DEFAULT_MAX_PERIODS = 100_000
_DEFAULT_MAX_GROUPS = 100_000
_DEFAULT_MAX_WINDOW = 10_000
_DEFAULT_MAX_HORIZON = 10_000
# Daily multi-year walk-forward is intentionally opt-in: defaults reject before
# the forecast loop (see CTO-019 hung full-history bench ≈4k origins).
_DEFAULT_MAX_BACKTEST_ORIGINS = 2_000
_DEFAULT_MAX_BACKTEST_EVALUATIONS = 50_000


@dataclass(frozen=True, slots=True)
class TemporalLimits:
    """Finite resource policy for temporal aggregation, rolling, and forecasts."""

    max_rows: int | None = _DEFAULT_MAX_ROWS
    max_columns: int | None = _DEFAULT_MAX_COLUMNS
    max_cells: int | None = _DEFAULT_MAX_CELLS
    max_periods: int | None = _DEFAULT_MAX_PERIODS
    max_groups: int | None = _DEFAULT_MAX_GROUPS
    max_window: int | None = _DEFAULT_MAX_WINDOW
    max_horizon: int | None = _DEFAULT_MAX_HORIZON
    max_backtest_origins: int | None = _DEFAULT_MAX_BACKTEST_ORIGINS
    max_backtest_evaluations: int | None = _DEFAULT_MAX_BACKTEST_EVALUATIONS

    def __post_init__(self) -> None:
        for name in (
            "max_rows",
            "max_columns",
            "max_cells",
            "max_periods",
            "max_groups",
            "max_window",
            "max_horizon",
            "max_backtest_origins",
            "max_backtest_evaluations",
        ):
            value = getattr(self, name)
            if value is None:
                continue
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValidationError(f"{name} must be a positive integer or None.")


@dataclass(frozen=True, slots=True)
class PeriodSpec:
    """Declared calendar period for temporal grouping.

    ``frequency`` selects a calendar grain. ``week_anchor`` applies only to
    ``week`` and must be a three-letter weekday (MON…SUN); default MON.
    Labels are inclusive of the period start and exclusive of the next period
    start (pandas Period semantics).

    ``week_anchor`` names the **last** day of the week (pandas ``W-<DAY>``),
    not the first (NUM-013). The default ``MON`` therefore gives weeks that run
    Tuesday to Monday: Monday 2024-01-01 falls in ``2023-12-26/2024-01-01`` and
    Sunday 2024-01-07 in ``2024-01-02/2024-01-08``. For ISO weeks (Monday to
    Sunday) pass ``week_anchor="SUN"``. Week labels always show the exact date
    range, so results are self-describing.
    """

    frequency: str
    week_anchor: str = "MON"

    def __post_init__(self) -> None:
        if not is_option(self.frequency, PERIOD_FREQUENCIES, name="frequency"):
            raise ValidationError(
                f"frequency must be one of {sorted(PERIOD_FREQUENCIES)}, "
                f"got {self.frequency!r}."
            )
        anchor = require_instance(self.week_anchor, str, name="week_anchor").upper()
        allowed = {"MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"}
        if anchor not in allowed:
            raise ValidationError(
                f"week_anchor must be one of {sorted(allowed)}, got {self.week_anchor!r}."
            )
        object.__setattr__(self, "week_anchor", anchor)

    def pandas_freq(self) -> str:
        """Return the pandas period frequency code for this spec."""
        if self.frequency == PERIOD_DAY:
            return "D"
        if self.frequency == PERIOD_WEEK:
            return f"W-{self.week_anchor}"
        if self.frequency == PERIOD_MONTH:
            return "M"
        if self.frequency == PERIOD_QUARTER:
            return "Q"
        return "Y"


def _empty_metrics() -> Mapping[str, int]:
    return MappingProxyType({})


@dataclass(frozen=True, slots=True)
class TemporalResult:
    """Typed result of a temporal aggregation with machine-readable evidence."""

    frame: Any  # pandas.DataFrame; typed loosely to avoid import cycle in typing
    operation_id: str
    parameters: Mapping[str, Any]
    input_row_count: int
    output_row_count: int
    input_fingerprint: str
    output_fingerprint: str
    period_column: str
    frequency: str
    missing_periods_policy: str
    observed_period_count: int
    output_period_count: int
    missing_period_count: int
    group_columns: tuple[str, ...]
    warnings: tuple[str, ...] = ()
    metrics: Mapping[str, int] = field(default_factory=_empty_metrics)
    assumptions: tuple[str, ...] = ()
    details: Mapping[str, Any] = field(default_factory=_empty_metrics)

    def to_dict(self) -> dict[str, Any]:
        """Serialize evidence without raw row payloads; ``details`` only when set."""
        return {
            "operation_id": self.operation_id,
            "parameters": dict(self.parameters),
            "input_row_count": self.input_row_count,
            "output_row_count": self.output_row_count,
            "input_fingerprint": self.input_fingerprint,
            "output_fingerprint": self.output_fingerprint,
            "period_column": self.period_column,
            "frequency": self.frequency,
            "missing_periods_policy": self.missing_periods_policy,
            "observed_period_count": self.observed_period_count,
            "output_period_count": self.output_period_count,
            "missing_period_count": self.missing_period_count,
            "group_columns": list(self.group_columns),
            "warnings": list(self.warnings),
            "metrics": dict(self.metrics),
            "assumptions": list(self.assumptions),
            **({"details": dict(self.details)} if self.details else {}),
        }
