"""Leaks carried by the number of days between two dates (08-B1, D-119).

On the public hotel-bookings data the number of days between
``reservation_status_date`` and the arrival date separates cancelled from
honoured bookings (F1 0.756 -> 0.9995): the status date is written when the
booking is cancelled or checked out, so its distance to the arrival *is* the
outcome. Neither date says it alone, and the arrival date is not even one
column (it is split over ``arrival_date_year``, ``arrival_date_month`` and
``arrival_date_day_of_month``). W10 caught the derived day count once a user
had computed it; this module finds it in the published columns.

What it measures, on the same bounded evenly spaced sample as the other
leakage statistics:

* **Date sources**: datetime columns, text columns whose values are ISO 8601
  dates (``2015-07-01``, with ``T`` or a space before a time), and dates split
  over ``<prefix>year`` + ``<prefix>month`` (a number or an English month name)
  + an optional ``<prefix>day_of_month`` / ``<prefix>day`` column. Ambiguous
  text such as ``04-09-2012`` is never parsed here (D-121).
* **Pairs**: for every pair of sources (at most :data:`MAX_SOURCES`), the day
  difference is tested against the target with the statistics of D-114: the
  folded ROC-AUC for a two-class target, the rank correlation for a numeric
  target. A pair is reported only when the difference passes and neither date
  alone does, so the finding is about the pair.

What it does not do: decide which date is the leak, or compute anything for a
multiclass target. The finding is attached to a real (not split) column of the
pair -- the one that alone says more about the target -- and names the other.
"""

from __future__ import annotations

import re
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from aidatasetkit.profiling.derived_leakage import rank_association, separation_auc

__all__ = ["DateDifference", "MAX_SOURCES", "date_difference_leaks", "date_sources"]

#: Most date sources entering the pairwise test (pairs grow with the square).
MAX_SOURCES = 12

#: Share of the first values that must be ISO dates for a text column to count.
_ISO_SHARE = 0.95

#: Values inspected when deciding whether a text column holds ISO dates.
_ISO_SAMPLE = 1000

_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?$")

_MONTHS = {
    name: number
    for number, names in enumerate(
        (
            ("january", "jan"), ("february", "feb"), ("march", "mar"),
            ("april", "apr"), ("may",), ("june", "jun"), ("july", "jul"),
            ("august", "aug"), ("september", "sep", "sept"), ("october", "oct"),
            ("november", "nov"), ("december", "dec"),
        ),
        start=1,
    )
    for name in names
}

_DAY_SUFFIXES = ("day_of_month", "dayofmonth", "day")


@dataclass(frozen=True, slots=True)
class DateSource:
    """One date in the frame: a column, or a split over year/month/day columns."""

    label: str
    columns: tuple[Hashable, ...]
    days: np.ndarray

    @property
    def split(self) -> bool:
        """Whether the date is assembled from several columns."""
        return len(self.columns) > 1


@dataclass(frozen=True, slots=True)
class DateDifference:
    """A pair of dates whose day difference carries the target."""

    column: Hashable
    other: str
    statistic: str
    value: float


def _iso_text(series: pd.Series) -> bool:
    dtype = series.dtype
    if not (pd.api.types.is_string_dtype(dtype) or dtype == object):
        return False
    present = series.dropna().head(_ISO_SAMPLE)
    if present.empty or not all(isinstance(v, str) for v in present):
        return False
    return float(present.str.strip().str.match(_ISO).mean()) >= _ISO_SHARE


def _as_days(values: pd.Series) -> np.ndarray:
    """Days since 1970-01-01 as floats; missing or unparsed values are NaN."""
    stamps = pd.to_datetime(values, errors="coerce", utc=False)
    if getattr(stamps.dt, "tz", None) is not None:
        stamps = stamps.dt.tz_convert("UTC").dt.tz_localize(None)
    nanos = stamps.to_numpy(dtype="datetime64[ns]").astype("int64").astype("float64")
    nanos[stamps.isna().to_numpy()] = np.nan
    return nanos / 86_400e9


def _parse_iso(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip().astype(object)
    zoned = bool(
        pd.Series(text).astype("string")
        .str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True).fillna(False).any()
    )
    return pd.to_datetime(text, format="ISO8601", errors="coerce", utc=zoned)


def _month_numbers(series: pd.Series) -> pd.Series | None:
    if pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(series.dtype):
        numbers = pd.to_numeric(series, errors="coerce")
    else:
        numbers = series.astype("string").str.strip().str.lower().map(_MONTHS)
        numbers = pd.to_numeric(numbers, errors="coerce")
    present = numbers.dropna()
    if present.empty or float(numbers.notna().mean()) < _ISO_SHARE:
        return None
    if not bool(((present >= 1) & (present <= 12) & (present == present.round())).all()):
        return None
    return numbers


def _whole_in(series: pd.Series, low: int, high: int) -> pd.Series | None:
    if not pd.api.types.is_numeric_dtype(series.dtype) or pd.api.types.is_bool_dtype(series.dtype):
        return None
    numbers = pd.to_numeric(series, errors="coerce")
    present = numbers.dropna()
    if present.empty or not bool(
        ((present >= low) & (present <= high) & (present == present.round())).all()
    ):
        return None
    return numbers


def _split_sources(frame: pd.DataFrame, skip: set[Hashable]) -> list[DateSource]:
    by_lower = {str(c).lower(): c for c in frame.columns if c not in skip}
    found: list[DateSource] = []
    for lowered, year_column in by_lower.items():
        if not lowered.endswith("year"):
            continue
        prefix = lowered[: -len("year")]
        month_column = by_lower.get(prefix + "month")
        if month_column is None:
            continue
        years = _whole_in(frame[year_column], 1000, 3000)
        months = _month_numbers(frame[month_column])
        if years is None or months is None:
            continue
        day_column = next(
            (by_lower[prefix + s] for s in _DAY_SUFFIXES if prefix + s in by_lower), None
        )
        days = _whole_in(frame[day_column], 1, 31) if day_column is not None else None
        parts = pd.DataFrame({
            "year": years,
            "month": months,
            "day": days if days is not None else 1,
        })
        stamps = pd.to_datetime(parts, errors="coerce")
        columns = (year_column, month_column) + (
            (day_column,) if days is not None else ()
        )
        label = prefix.rstrip("_ .-") or "date"
        found.append(DateSource(f"{label} ({' + '.join(map(str, columns))})",
                                columns, _as_days(stamps)))
    return found


def date_sources(frame: pd.DataFrame, exclude: Sequence[Hashable] = ()) -> list[DateSource]:
    """Every date in ``frame``: datetime and ISO-text columns, then year/month splits."""
    skip = {c for c in exclude if c is not None}
    if not frame.columns.is_unique:
        return []
    found: list[DateSource] = []
    for column in frame.columns:
        if column in skip:
            continue
        series = frame[column]
        if pd.api.types.is_datetime64_any_dtype(series.dtype):
            found.append(DateSource(str(column), (column,), _as_days(series)))
        elif _iso_text(series):
            found.append(DateSource(str(column), (column,), _as_days(_parse_iso(series))))
    found.extend(_split_sources(frame, skip))
    return found[:MAX_SOURCES]


def _strength(days: np.ndarray, target: pd.Series, binary: bool) -> tuple[str, float] | None:
    values = pd.Series(days, index=target.index)
    if binary:
        auc = separation_auc(values, target)
        return None if auc is None else ("separation_auc", auc)
    measured = rank_association(values, target)
    return None if measured is None else ("spearman", abs(measured[1]))


def date_difference_leaks(
    frame: pd.DataFrame,
    target: Hashable,
    *,
    binary: bool,
    numeric: bool,
    auc_threshold: float,
    association_threshold: float,
) -> dict[Hashable, DateDifference]:
    """Column -> the date pair whose day difference carries the target.

    ``frame`` is the leakage check's sample. Only two-class (``binary``) and
    numeric targets are tested.
    """
    if not (binary or numeric) or target not in frame.columns:
        return {}
    sources = date_sources(frame, exclude=(target,))
    if len(sources) < 2:
        return {}
    target_series = frame[target]
    threshold = auc_threshold if binary else association_threshold
    alone = {s.label: _strength(s.days, target_series, binary) for s in sources}

    def passes(found: tuple[str, float] | None) -> bool:
        return found is not None and found[1] >= threshold

    leaks: dict[Hashable, DateDifference] = {}
    for first, second in combinations(sources, 2):
        if passes(alone[first.label]) or passes(alone[second.label]):
            continue
        found = _strength(first.days - second.days, target_series, binary)
        if found is None or not passes(found):
            continue
        real = [s for s in (first, second) if not s.split]
        if not real:
            continue
        holder = max(real, key=lambda s: (alone[s.label] or ("", 0.0))[1])
        other = second if holder is first else first
        column = holder.columns[0]
        previous = leaks.get(column)
        if previous is None or found[1] > previous.value:
            leaks[column] = DateDifference(column, other.label, found[0], float(found[1]))
    return leaks
