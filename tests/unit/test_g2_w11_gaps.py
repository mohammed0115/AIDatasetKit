"""Gen II W11: the findings still open after the W10 re-run (D-119..).

Every test rebuilds one finding's *mechanism* on synthetic data -- no public
dataset is read. The finding IDs (``08-B1``...) are those of the examples
repository's ``FINDINGS_INDEX.md``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from aidatasetkit.profiling import DataQualityInspector

SEED = 11


def _issues(frame: pd.DataFrame, **kwargs):
    return DataQualityInspector().inspect(frame, **kwargs)


def _leak(report, column):
    found = [i for i in report.by_code("possible_target_leakage") if i.column == column]
    return found[0] if found else None


# --------------------------------------------------------------------------- #
# 1. Leakage through a pair of dates (D-119): 08-B1
# --------------------------------------------------------------------------- #


def _bookings(n: int = 3000) -> pd.DataFrame:
    """Arrival split over year/month-name/day; the status date follows the outcome."""
    rng = np.random.default_rng(SEED)
    arrival = pd.Timestamp("2016-01-01") + pd.to_timedelta(rng.integers(0, 700, n), unit="D")
    cancelled = rng.random(n) < 0.37
    lead = rng.integers(1, 200, n)
    stay = rng.integers(1, 10, n)
    before = pd.to_timedelta(rng.integers(1, lead + 1), unit="D")
    status = np.where(cancelled, arrival - before, arrival + pd.to_timedelta(stay, unit="D"))
    return pd.DataFrame(
        {
            "arrival_date_year": arrival.year,
            "arrival_date_month": arrival.month_name(),
            "arrival_date_day_of_month": arrival.day,
            "lead_time": lead,
            "reservation_status_date": pd.Series(status).dt.strftime("%Y-%m-%d"),
            "is_canceled": cancelled.astype(int),
        }
    )


def test_a_status_date_against_a_split_arrival_date_is_flagged() -> None:
    issue = _leak(_issues(_bookings(), target="is_canceled"), "reservation_status_date")
    assert issue is not None and issue.severity.value == "error"
    assert issue.details["signals"] == ["date_difference"]
    assert issue.details["date_difference_with"].startswith("arrival_date (")
    assert issue.details["date_difference_separation_auc"] >= 0.9999
    # The arrival parts are not leaks on their own and are not flagged.
    assert _leak(_issues(_bookings(), target="is_canceled"), "arrival_date_year") is None


def test_unrelated_dates_are_not_flagged() -> None:
    frame = _bookings()
    rng = np.random.default_rng(SEED + 1)
    frame["reservation_status_date"] = (
        pd.Timestamp("2016-01-01") + pd.to_timedelta(rng.integers(0, 900, len(frame)), unit="D")
    ).strftime("%Y-%m-%d")
    report = _issues(frame, target="is_canceled")
    assert not [i for i in report.by_code("possible_target_leakage")
                if "date_difference" in i.details["signals"]]
