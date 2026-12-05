"""ADK-5: temporal grouping by a named time zone. Generated data only."""

from __future__ import annotations

import pandas as pd
import pytest

from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.trends import aggregate_by_period
from aidatasetkit.trends.periods import resolve_timezone, validate_time_column


def _aware_frame() -> pd.DataFrame:
    # 22:30 UTC on 31 Jan is 01:30 on 1 Feb in Riyadh (UTC+3).
    stamps = pd.to_datetime(
        ["2026-01-15T10:00:00Z", "2026-01-31T22:30:00Z", "2026-02-10T09:00:00Z"]
    )
    return pd.DataFrame({"at": stamps, "amount": [1.0, 10.0, 100.0]})


def _totals(result) -> dict[str, float]:
    frame = result.frame
    return dict(zip(frame["period"], frame["amount_sum"], strict=True))


def _aggregate(frame, **kwargs):
    return aggregate_by_period(
        frame,
        time_column="at",
        frequency="month",
        aggregations=[{"column": "amount", "fn": "sum", "name": "amount_sum"}],
        **kwargs,
    )


def test_aware_values_are_bucketed_by_the_named_zone():
    result = _aggregate(_aware_frame(), timezone="Asia/Riyadh")
    assert _totals(result) == {"2026-01": 1.0, "2026-02": 110.0}
    assert "timezone_converted:Asia/Riyadh" in result.warnings
    assert result.parameters["timezone"] == "Asia/Riyadh"
    assert result.parameters["naive_timezone"] is None


def test_the_same_data_in_utc_puts_the_late_row_in_january():
    result = _aggregate(_aware_frame(), timezone_policy="utc")
    assert _totals(result) == {"2026-01": 11.0, "2026-02": 100.0}


def test_naive_values_are_refused_without_naive_timezone():
    frame = _aware_frame()
    frame["at"] = frame["at"].dt.tz_localize(None)
    with pytest.raises(ValidationError, match="never guessed"):
        _aggregate(frame, timezone="Asia/Riyadh")


def test_naive_values_with_a_declared_zone_are_converted():
    frame = _aware_frame()
    frame["at"] = frame["at"].dt.tz_localize(None)
    result = _aggregate(frame, timezone="Asia/Riyadh", naive_timezone="UTC")
    assert _totals(result) == {"2026-01": 1.0, "2026-02": 110.0}
    assert "timezone_naive_localized:UTC" in result.warnings
    assert result.parameters["naive_timezone"] == "UTC"


@pytest.mark.parametrize("bad", ["Mars/Olympus", "", " UTC", 3, None])
def test_unknown_zones_are_refused(bad):
    with pytest.raises(ValidationError):
        resolve_timezone(bad)


def test_unknown_zone_in_grouping_is_a_validation_error():
    with pytest.raises(ValidationError, match="IANA"):
        _aggregate(_aware_frame(), timezone="Asia/Nowhere")


def test_timezone_and_utc_policy_conflict():
    with pytest.raises(ValidationError, match="cannot be combined"):
        _aggregate(_aware_frame(), timezone="Asia/Riyadh", timezone_policy="utc")


def test_naive_timezone_alone_is_refused():
    with pytest.raises(ValidationError, match="requires timezone"):
        _aggregate(_aware_frame(), naive_timezone="UTC")


def test_nonexistent_local_times_are_refused():
    # 02:30 on 8 March 2026 does not exist in New York (clocks jump forward).
    series = pd.Series(pd.to_datetime(["2026-03-08 02:30:00"]))
    with pytest.raises(ValidationError, match="daylight-saving"):
        validate_time_column(
            series, column="at", timezone="UTC", naive_timezone="America/New_York"
        )


def test_default_behaviour_is_unchanged():
    frame = _aware_frame()
    with pytest.raises(ValidationError, match="require_naive"):
        _aggregate(frame)
