"""PERF-G5-001: the walk-forward reuses one prepared series, with identical results.

* The prefix walk (all origins share one prepared series) must return exactly
  what the general path (``forecast`` per origin) returns, and raise exactly
  the same errors, across frequencies, dtypes, gaps and missing values.
* The vectorised calendar check must agree with the per-stamp check.
* G11-21 guard: the Python work per origin must not grow with the history
  length. It is counted (function calls), not timed, so CI speed cannot make
  it flaky -- and it is shown to catch the old per-origin behaviour.
"""

from __future__ import annotations

import importlib
import itertools
import sys

import numpy as np
import pandas as pd
import pytest
from aidatasetkit.trends import backtest_forecast, forecast

forecast_module = importlib.import_module("aidatasetkit.trends.forecast")


def _outcome(call):
    try:
        result = call()
    except Exception as error:  # noqa: BLE001 -- compared, not swallowed
        return ("error", type(error).__name__, str(error))
    return ("ok", result.to_dict(), result.frame)


def _assert_same(a, b) -> None:
    assert a[0] == b[0], (a[:2], b[:2])
    if a[0] == "error":
        assert a == b
        return
    assert a[1] == b[1]
    pd.testing.assert_frame_equal(a[2], b[2], check_exact=True)


def _frames() -> dict[str, tuple[pd.DataFrame, str | None]]:
    rng = np.random.default_rng(11)
    n = 60
    v = rng.normal(100, 5, n)
    day = pd.DataFrame({"t": pd.date_range("2020-01-01", periods=n, freq="D"), "v": v})
    out: dict[str, tuple[pd.DataFrame, str | None]] = {
        "day": (day, "day"),
        "week": (pd.DataFrame({"t": pd.date_range("2020-01-06", periods=n, freq="W-MON"), "v": v}), "week"),
        "month": (pd.DataFrame({"t": pd.date_range("2001-01-01", periods=n, freq="MS"), "v": v}), "month"),
        "quarter": (pd.DataFrame({"t": pd.date_range("1990-01-01", periods=n, freq="QS"), "v": v}), "quarter"),
        "year": (pd.DataFrame({"t": pd.date_range("1900-01-01", periods=n, freq="YS"), "v": v}), "year"),
        "int": (pd.DataFrame({"t": np.arange(n) * 3 + 7, "v": v}), None),
        "int_day": (pd.DataFrame({"t": np.arange(n), "v": v}), "day"),
        "float": (pd.DataFrame({"t": np.arange(n) * 1.5, "v": v}), None),
        "shuffled": (day.sample(frac=1.0, random_state=1).reset_index(drop=True), "day"),
        "gap": (day.drop(index=[n // 2]).reset_index(drop=True), "day"),
        "datetime_without_frequency": (day, None),
    }
    missing = day.copy()
    missing.loc[[1, n // 3], "v"] = np.nan
    out["missing"] = (missing, "day")
    tz = day.copy()
    tz["t"] = tz["t"].dt.tz_localize("UTC")
    out["tz"] = (tz, "day")
    noon = day.copy()
    noon["t"] = noon["t"] + pd.Timedelta(hours=13, minutes=5)
    out["noon"] = (noon, "day")
    strings = out["month"][0].copy()
    strings["t"] = strings["t"].dt.strftime("%Y-%m")
    out["month_strings"] = (strings, "month")
    nat = day.copy()
    nat.loc[n - 1, "t"] = pd.NaT
    out["nat"] = (nat, "day")
    return out


FRAMES = _frames()
GRID = list(
    itertools.product(
        sorted(FRAMES), ("naive", "seasonal_naive", "bogus"), (1, 5), (1, 4), ("raise", "drop")
    )
)


@pytest.mark.parametrize(("name", "method", "horizon", "step", "missing"), GRID)
def test_prefix_walk_equals_general_path(monkeypatch, name, method, horizon, step, missing) -> None:
    frame, frequency = FRAMES[name]
    kwargs = dict(
        value_column="v", order_by="t", method=method, horizon=horizon, step=step,
        missing_target=missing, frequency=frequency,
    )
    if method != "naive":
        kwargs["seasonal_period"] = 4
    fast = _outcome(lambda: backtest_forecast(frame, **kwargs))
    monkeypatch.setattr(forecast_module, "_prefix_walk_supported", lambda stamps: False)
    general = _outcome(lambda: backtest_forecast(frame, **kwargs))
    _assert_same(fast, general)


@pytest.mark.parametrize("frequency", ["day", "week", "month", "quarter", "year"])
@pytest.mark.parametrize("anchor", ["MON", "SUN", "WED"])
def test_vectorised_calendar_check_equals_per_stamp(frequency: str, anchor: str) -> None:
    rng = np.random.default_rng(len(frequency) + len(anchor))
    for _ in range(25):
        base = pd.Timestamp("1999-12-20") + pd.Timedelta(minutes=int(rng.integers(0, 10**6)))
        unit = {"day": "D", "week": "W", "month": "MS", "quarter": "QS", "year": "YS"}[frequency]
        stamps = pd.Series(pd.date_range(base.normalize(), periods=40, freq=unit))
        stamps = stamps + pd.to_timedelta(rng.integers(0, 3600, 40), "s")  # not midnight
        if rng.random() < 0.6:
            stamps = stamps.drop(index=int(rng.integers(1, 39))).reset_index(drop=True)
        vectorised = forecast_module._first_calendar_gap(stamps, frequency=frequency, week_anchor=anchor)
        per_stamp = forecast_module._first_calendar_gap(
            stamps.tolist(), frequency=frequency, week_anchor=anchor
        )
        assert vectorised == per_stamp


def test_single_forecast_unchanged_for_long_history() -> None:
    history = pd.DataFrame(
        {"t": pd.date_range("1990-01-01", periods=3000, freq="D"), "v": np.arange(3000.0)}
    )
    result = forecast(
        history, value_column="v", order_by="t", method="seasonal_naive", horizon=3,
        train_cutoff=history["t"].iloc[2000], seasonal_period=7, frequency="day",
    )
    assert list(result.frame["forecast_value"]) == [1994.0, 1995.0, 1996.0]
    assert list(result.frame["forecast_timestamp"]) == ["1995-06-25", "1995-06-26", "1995-06-27"]


# ------------------------------------------------------------- G11-21 guard


def _python_calls(function) -> int:
    calls = 0

    def tracer(frame, event, arg):  # noqa: ANN001
        nonlocal calls
        if event == "call":
            calls += 1

    previous = sys.getprofile()
    sys.setprofile(tracer)
    try:
        function()
    finally:
        sys.setprofile(previous)
    return calls


def _walk(rows: int) -> int:
    history = pd.DataFrame(
        {
            "t": pd.date_range("1990-01-01", periods=rows, freq="D"),
            "v": np.linspace(0.0, 1.0, rows),
        }
    )
    origins = 40
    min_train = rows - origins * 5 - 1
    return _python_calls(
        lambda: backtest_forecast(
            history, value_column="v", order_by="t", method="seasonal_naive",
            seasonal_period=7, horizon=3, frequency="day", min_train=min_train, step=5,
        )
    )


def _growth() -> float:
    """Extra Python calls when the history is 4x longer, same number of origins."""
    small, large = _walk(500), _walk(2000)
    return (large - small) / small


def test_per_origin_python_work_does_not_grow_with_history() -> None:
    assert _growth() < 0.25


def test_guard_detects_the_old_per_origin_behaviour(monkeypatch) -> None:
    """Scenario L: reintroduce per-origin preparation and per-stamp calendar checks."""
    monkeypatch.setattr(forecast_module, "_prefix_walk_supported", lambda stamps: False)
    original = forecast_module._first_calendar_gap

    def per_stamp(stamps, **kwargs):
        values = stamps.tolist() if isinstance(stamps, pd.Series) else list(stamps)
        return original(values, **kwargs)

    monkeypatch.setattr(forecast_module, "_first_calendar_gap", per_stamp)
    assert _growth() > 1.0
