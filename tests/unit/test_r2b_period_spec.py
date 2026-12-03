"""R2-B NUM-013: ``week_anchor`` is the last day of the week (pandas ``W-<DAY>``).

Oracle: ``datetime.date.isocalendar`` and hand-written date ranges.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

from aidatasetkit.trends import aggregate_by_period
from aidatasetkit.trends.types import PeriodSpec


def _label(day: str, anchor: str) -> str:
    return str(pd.Period(day, freq=PeriodSpec(frequency="week", week_anchor=anchor).pandas_freq()))


def test_default_mon_anchor_means_weeks_ending_monday():
    assert _label("2024-01-01", "MON") == "2023-12-26/2024-01-01"
    assert _label("2024-01-07", "MON") == "2024-01-02/2024-01-08"


def test_sun_anchor_gives_iso_weeks():
    days = pd.date_range("2024-01-01", "2024-01-14", freq="D")
    for day in days:
        iso_monday = day.date() - dt.timedelta(days=day.date().isocalendar()[2] - 1)
        iso_sunday = iso_monday + dt.timedelta(days=6)
        assert _label(str(day.date()), "SUN") == f"{iso_monday}/{iso_sunday}"


def test_docstring_states_the_convention():
    doc = PeriodSpec.__doc__ or ""
    assert "last" in doc and "W-<DAY>" in doc and 'week_anchor="SUN"' in doc


def test_iso_weekly_totals_with_sun_anchor():
    # c1/a1 fixture: ISO W01 = Jan 1, 2, 7 -> 3; W02 = Jan 8, 9, 14 -> 5 (hand count).
    d = pd.DataFrame({"t": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-07",
                                           "2024-01-08", "2024-01-09", "2024-01-14"]),
                      "v": [1, 1, 1, 1, 2, 2]})
    r = aggregate_by_period(d, time_column="t", frequency="week", week_anchor="SUN",
                            aggregations=[{"column": "v", "fn": "sum", "name": "s"}])
    assert dict(zip(r.frame["period"], r.frame["s"], strict=True)) == {
        "2024-01-01/2024-01-07": 3, "2024-01-08/2024-01-14": 5}
