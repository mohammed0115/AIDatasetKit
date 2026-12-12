"""Turn a frame into one regular, ordered series, or refuse with the reason and the fix.

Every forecasting function starts here. A positional model (ETS, ARIMA, the
seasonal-naive baseline) silently gives wrong answers on rows that are out of
order, repeated or unevenly spaced, so those are refused rather than repaired:

* **out of order** -- the frame must already be sorted by the time column;
* **repeated** timestamps (or two stamps in one declared period);
* **irregular** spacing -- a gap, or no single frequency pandas can infer;
* **missing or non-finite values** in the series.

The fix is always explicit and the caller's: sort, aggregate to one row per
period (``aidatasetkit.trends.aggregate_by_period``), fill or resample. Nothing
is sorted, filled or resampled here.

Frequencies: with ``frequency=`` in the Gen I vocabulary (``"day"``,
``"week"``, ``"month"``, ``"quarter"``, ``"year"``) every stamp is read as a
calendar period (``pandas.Period``), as ``aidatasetkit.trends`` does, so text
labels such as ``"2025-01"`` work. Without it, a datetime column's frequency is
inferred by :func:`pandas.infer_freq` and an integer column must step evenly.
The seasonal period is never inferred; the frequency only suggests a usual
period for the guidance.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.exceptions import ForecastingError
from aidatasetkit.trends.types import PERIOD_FREQUENCIES, PeriodSpec

__all__ = [
    "MAX_OBSERVATIONS",
    "SUB_DAILY_FREQUENCIES",
    "SUB_DAILY_MAX_OBSERVATIONS",
    "PreparedSeries",
    "prepare_series",
    "usual_period",
]

#: Guard on the series length: longer series are refused (aggregate first).
MAX_OBSERVATIONS = 100_000

#: The guard for a sub-daily series -- ``frequency="hour"`` or ``"minute"``, or
#: datetimes less than a day apart (W13, 05-T2, D-154). A year of minutes is
#: 525,600 rows, so the limit is a year of minutes plus headroom; above it the
#: series is refused with chunked-aggregation advice.
SUB_DAILY_MAX_OBSERVATIONS = 600_000

#: The sub-daily frequencies forecasting accepts beside the Gen I ones (W13).
#: Their usual seasonal period: 24 hours a day (168, a week of hours, is the
#: other usual one), 60 minutes an hour.
SUB_DAILY_FREQUENCIES: dict[str, int] = {"hour": 24, "minute": 60}

#: Usual seasonal period of each Gen I frequency (a suggestion for guidance only).
_USUAL_PERIOD: dict[str, int | None] = {
    "day": 7, "week": 52, "month": 12, "quarter": 4, "year": None,
}

#: Usual period of a pandas offset class, by class-name prefix.
_OFFSET_PERIOD: tuple[tuple[str, int | None], ...] = (
    ("Hour", 24), ("Minute", 60), ("Day", 7), ("BusinessDay", 5), ("Week", 52), ("Month", 12),
    ("BusinessMonth", 12), ("SemiMonth", 24), ("Quarter", 4), ("BQuarter", 4),
    ("Year", None), ("BYear", None),
)


@dataclass(frozen=True, slots=True)
class PreparedSeries:
    """An ordered, regular, finite series and how to name the stamps after it.

    Attributes:
        values: The observations, float, oldest first (read-only).
        stamps: The time column's values, oldest first.
        time_column: Name of the time column.
        value_column: Name of the value column.
        frequency: The frequency as text (a Gen I name, a pandas alias, or
            ``"step <k>"`` for an integer column).
        usual_period: The seasonal period usual at this frequency, or ``None``.
        kind: ``"period"``, ``"datetime"`` or ``"integer"``.
        anchor: The last stamp in the form ``step`` is added to.
        step: One period: ``1`` for periods, a pandas offset, or an integer.
    """

    values: np.ndarray
    stamps: tuple[Any, ...]
    time_column: str
    value_column: str
    frequency: str
    usual_period: int | None
    kind: str
    anchor: Any
    step: Any

    def __len__(self) -> int:
        return int(self.values.shape[0])

    def stamps_after_end(self, count: int) -> list[Any]:
        """The ``count`` stamps that follow the last observation."""
        if self.kind == "period":
            return [str(self.anchor + k) for k in range(1, count + 1)]
        return [self.anchor + k * self.step for k in range(1, count + 1)]


def prepare_series(
    frame: Any,
    *,
    value_column: Hashable,
    time_column: Hashable,
    frequency: str | None = None,
    week_anchor: str = "MON",
) -> PreparedSeries:
    """Check ``frame`` and return its series, or raise :class:`ForecastingError`.

    Raises:
        ForecastingError: Not a frame, a missing column, a non-numeric or
            incomplete value column, timestamps out of order, repeated or
            irregular, an unknown frequency, or more than
            :data:`MAX_OBSERVATIONS` rows.
    """
    if not isinstance(frame, pd.DataFrame):
        raise ForecastingError(f"A pandas DataFrame is required, got {type(frame).__name__}.")
    for role, name in (("value_column", value_column), ("time_column", time_column)):
        if name not in frame.columns:
            raise ForecastingError(f"{role}={name!r} is not a column of the frame.")
    if value_column == time_column:
        raise ForecastingError("value_column and time_column must be different columns.")
    sub_daily = _looks_sub_daily(frame[time_column], frequency)
    limit = SUB_DAILY_MAX_OBSERVATIONS if sub_daily else MAX_OBSERVATIONS
    if len(frame) > limit:
        if sub_daily:
            raise ForecastingError(
                f"The sub-daily series has {len(frame)} rows, more than {limit}. Aggregate "
                "it to a coarser step first, in chunks if it does not fit in memory: "
                f"frame.resample('1h', on={time_column!r})[{value_column!r}].mean() (or "
                ".sum() for counts), or read the file in chunks and aggregate each chunk "
                "before concatenating (aidatasetkit.transform.chunked)."
            )
        raise ForecastingError(
            f"The series has {len(frame)} rows, more than {MAX_OBSERVATIONS}. Aggregate "
            "it to a coarser period first (aidatasetkit.trends.aggregate_by_period)."
        )
    values = _values(frame[value_column], value_column)
    stamps = frame[time_column]
    if bool(stamps.isna().any()):
        raise ForecastingError(
            f"{time_column!r} has {int(stamps.isna().sum())} missing timestamp(s); every "
            "observation needs its time."
        )
    if frequency in SUB_DAILY_FREQUENCIES:
        kind, label, anchor, step, usual = _as_sub_daily(stamps, frequency, time_column)
    elif frequency is not None:
        if frequency not in PERIOD_FREQUENCIES:
            accepted = sorted(PERIOD_FREQUENCIES | set(SUB_DAILY_FREQUENCIES))
            raise ForecastingError(
                f"frequency must be one of {accepted} or None, got {frequency!r}."
            )
        kind, label, anchor, step, usual = _as_periods(stamps, frequency, week_anchor, time_column)
    elif pd.api.types.is_datetime64_any_dtype(stamps.dtype):
        kind, label, anchor, step, usual = _as_datetimes(stamps, time_column)
    elif pd.api.types.is_integer_dtype(stamps.dtype) and not pd.api.types.is_bool_dtype(
        stamps.dtype
    ):
        kind, label, anchor, step, usual = _as_integers(stamps, time_column)
    else:
        raise ForecastingError(
            f"{time_column!r} holds {stamps.dtype} values. Use a datetime or integer column, "
            "or pass frequency= ('day', 'week', 'month', 'quarter' or 'year') to read "
            "the labels as calendar periods."
        )
    values.setflags(write=False)
    return PreparedSeries(
        values=values,
        stamps=tuple(stamps.tolist()),
        time_column=str(time_column),
        value_column=str(value_column),
        frequency=label,
        usual_period=usual,
        kind=kind,
        anchor=anchor,
        step=step,
    )


def usual_period(frequency: str | None) -> int | None:
    """The usual seasonal period of a frequency name (Gen I or sub-daily), or ``None``."""
    if frequency is None:
        return None
    if frequency in SUB_DAILY_FREQUENCIES:
        return SUB_DAILY_FREQUENCIES[frequency]
    return _USUAL_PERIOD.get(frequency)


def _looks_sub_daily(stamps: pd.Series, frequency: str | None) -> bool:
    """A declared sub-daily frequency, or datetimes whose first steps are under a day."""
    if frequency is not None:
        return frequency in SUB_DAILY_FREQUENCIES
    if not pd.api.types.is_datetime64_any_dtype(stamps.dtype) or len(stamps) < 2:
        return False
    head = pd.DatetimeIndex(stamps.iloc[:1000]).as_unit("ns").asi8
    steps = np.diff(head)
    steps = steps[steps > 0]
    return bool(steps.size) and int(np.median(steps)) < 86_400 * 10**9


def _as_sub_daily(
    stamps: pd.Series, frequency: str, time_column: Hashable
) -> tuple[str, str, Any, Any, int | None]:
    """Hourly or minutely datetimes (text is parsed), evenly spaced by one unit."""
    try:
        index = pd.DatetimeIndex(pd.to_datetime(stamps)).as_unit("ns")
    except (TypeError, ValueError) as error:
        raise ForecastingError(
            f"{time_column!r} has a value that is not a timestamp: {error}."
        ) from error
    diffs = np.diff(index.asi8)
    _check_steps(diffs, stamps, time_column)
    unit = pd.Timedelta(hours=1) if frequency == "hour" else pd.Timedelta(minutes=1)
    if len(diffs) and (diffs != unit.value).any():
        row = int(np.flatnonzero(diffs != unit.value)[0])
        raise _irregular(time_column, stamps.iloc[row], f"an {frequency} is missing"
                         if frequency == "hour" else f"a {frequency} is missing")
    return "datetime", frequency, index[-1], unit, SUB_DAILY_FREQUENCIES[frequency]


def _values(column: pd.Series, name: Hashable) -> np.ndarray:
    if pd.api.types.is_bool_dtype(column.dtype) or not pd.api.types.is_numeric_dtype(
        column.dtype
    ):
        raise ForecastingError(
            f"value_column={name!r} must be numeric, got {column.dtype}."
        )
    values = column.to_numpy(dtype="float64", na_value=np.nan).copy()
    bad = ~np.isfinite(values)
    if bad.any():
        raise ForecastingError(
            f"{name!r} has {int(bad.sum())} missing or non-finite value(s). A forecast "
            "model reads the series by position, so a gap would shift every season. "
            "Fill them (or resample) explicitly before forecasting; nothing is filled here."
        )
    return values


def _check_steps(diffs: np.ndarray, stamps: pd.Series, time_column: Hashable) -> None:
    """Refuse out-of-order, then repeated, stamps; ``diffs`` are successive differences."""
    if (diffs < 0).any():
        row = int(np.flatnonzero(diffs < 0)[0]) + 1
        raise ForecastingError(
            f"{time_column!r} is not sorted: row {row} ({stamps.iloc[row]!r}) comes before "
            f"the row above it. Sort the frame first: frame.sort_values({time_column!r})."
        )
    if (diffs == 0).any():
        row = int(np.flatnonzero(diffs == 0)[0]) + 1
        raise ForecastingError(
            f"{time_column!r} repeats {stamps.iloc[row]!r}: a forecast needs one row per "
            "period. Aggregate first, for example with "
            "aidatasetkit.trends.aggregate_by_period."
        )


def _irregular(time_column: Hashable, after: Any, detail: str) -> ForecastingError:
    return ForecastingError(
        f"{time_column!r} is not evenly spaced ({detail}; first break after {after!r}). "
        "Resample explicitly to one row per period -- for example "
        "aidatasetkit.trends.aggregate_by_period(..., missing_periods='complete') and "
        "then fill the empty periods -- before forecasting."
    )


def _as_periods(
    stamps: pd.Series, frequency: str, week_anchor: str, time_column: Hashable
) -> tuple[str, str, Any, Any, int | None]:
    freq = PeriodSpec(frequency=frequency, week_anchor=week_anchor).pandas_freq()
    try:
        periods = [pd.Period(str(stamp), freq=freq) for stamp in stamps.tolist()]
    except (TypeError, ValueError) as error:
        raise ForecastingError(
            f"{time_column!r} has a value that is not a {frequency} period: {error}."
        ) from error
    ordinals = np.asarray([p.ordinal for p in periods], dtype="int64")
    diffs = np.diff(ordinals)
    _check_steps(diffs, stamps, time_column)
    if (diffs != 1).any():
        row = int(np.flatnonzero(diffs != 1)[0])
        raise _irregular(time_column, stamps.iloc[row], f"a {frequency} is missing")
    return "period", frequency, periods[-1], 1, _USUAL_PERIOD[frequency]


def _as_datetimes(
    stamps: pd.Series, time_column: Hashable
) -> tuple[str, str, Any, Any, int | None]:
    index = pd.DatetimeIndex(stamps)
    diffs = np.diff(index.asi8)
    _check_steps(diffs, stamps, time_column)
    alias = pd.infer_freq(index) if len(index) >= 3 else None
    if alias is None:
        raise _irregular(
            time_column, stamps.iloc[0], "pandas.infer_freq finds no single frequency"
        )
    offset = pd.tseries.frequencies.to_offset(alias)
    return "datetime", alias, index[-1], offset, _offset_period(offset)


def _as_integers(
    stamps: pd.Series, time_column: Hashable
) -> tuple[str, str, Any, Any, int | None]:
    numbers = stamps.to_numpy(dtype="int64")
    diffs = np.diff(numbers)
    _check_steps(diffs, stamps, time_column)
    if len(diffs) and (diffs != diffs[0]).any():
        row = int(np.flatnonzero(diffs != diffs[0])[0])
        raise _irregular(time_column, stamps.iloc[row], "the step between rows changes")
    step = int(diffs[0]) if len(diffs) else 1
    return "integer", f"step {step}", int(numbers[-1]), step, None


def _offset_period(offset: Any) -> int | None:
    if getattr(offset, "n", 1) != 1:
        return None
    name = type(offset).__name__
    for prefix, period in sorted(_OFFSET_PERIOD, key=lambda item: -len(item[0])):
        if name.startswith(prefix):
            return period
    return None
