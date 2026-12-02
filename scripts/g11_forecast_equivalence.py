"""PERF-G5-001 equivalence: certified forecast.py vs the candidate, old vs new.

Loads the certified module from a file and the candidate from the installed
package, then runs both over the same grid (15 frame shapes x 3 lengths, 5/30/120 rows:
day/week/month/quarter/year calendars, integer and float order columns,
shuffled rows, gaps, missing targets, time zones, non-midnight stamps,
string periods, NaT; naive / seasonal_naive / an invalid method; horizons
1/3/8; steps 1/4; missing_target raise/drop; min_train default/20) for
``backtest_forecast``, plus ``forecast`` at a mid cutoff. Results must be
identical (``to_dict`` and the frame, dtypes included) and errors must have
the same type and message. Any warning is an error, so a new warning is a
difference too. Exit status 1 on any mismatch.

    git show 922cb648:aidatasetkit/trends/forecast.py > old_forecast.py
    PYTHONPATH=. python scripts/g11_forecast_equivalence.py old_forecast.py
"""

import importlib
import importlib.util
import itertools
import sys
import warnings

import numpy as np
import pandas as pd

warnings.simplefilter("error")  # any new warning is a difference too

old_path = sys.argv[1]
spec = importlib.util.spec_from_file_location("old_forecast", old_path)
old = importlib.util.module_from_spec(spec)
sys.modules["old_forecast"] = old
spec.loader.exec_module(old)
new = importlib.import_module("aidatasetkit.trends.forecast")


def outcome(module, frame, kwargs, fn="backtest_forecast"):
    try:
        result = getattr(module, fn)(frame, **kwargs)
    except Exception as error:  # noqa: BLE001
        return ("error", type(error).__name__, str(error))
    d = result.to_dict()
    return ("ok", d, result.frame)


def same(a, b):
    if a[0] != b[0]:
        return False
    if a[0] == "error":
        return a == b
    if a[1] != b[1]:
        return False
    fa, fb = a[2], b[2]
    return fa.equals(fb) and list(fa.dtypes) == list(fb.dtypes) and list(fa.columns) == list(fb.columns)


rng = np.random.default_rng(3)
frames = {}
for n in (5, 30, 120):
    v = rng.normal(100, 5, n)
    frames[f"day{n}"] = (pd.DataFrame({"t": pd.date_range("2020-01-01", periods=n, freq="D"), "v": v}), "day")
    frames[f"week{n}"] = (pd.DataFrame({"t": pd.date_range("2020-01-06", periods=n, freq="W-MON"), "v": v}), "week")
    frames[f"month{n}"] = (pd.DataFrame({"t": pd.date_range("2001-01-01", periods=n, freq="MS"), "v": v}), "month")
    frames[f"quarter{n}"] = (pd.DataFrame({"t": pd.date_range("1990-01-01", periods=n, freq="QS"), "v": v}), "quarter")
    frames[f"year{n}"] = (pd.DataFrame({"t": pd.date_range("1900-01-01", periods=n, freq="YS"), "v": v}), "year")
    frames[f"int{n}"] = (pd.DataFrame({"t": np.arange(n) * 3 + 7, "v": v}), None)
    frames[f"float{n}"] = (pd.DataFrame({"t": np.arange(n) * 1.5, "v": v}), None)
    frames[f"intday{n}"] = (pd.DataFrame({"t": np.arange(n), "v": v}), "day")
    shuffled = frames[f"day{n}"][0].sample(frac=1.0, random_state=1).reset_index(drop=True)
    frames[f"dayshuffled{n}"] = (shuffled, "day")
    gappy = frames[f"day{n}"][0].drop(index=[n // 2]).reset_index(drop=True)
    frames[f"daygap{n}"] = (gappy, "day")
    missing = frames[f"day{n}"][0].copy()
    missing.loc[[1, n // 3], "v"] = np.nan
    frames[f"daymissing{n}"] = (missing, "day")
    tz = frames[f"day{n}"][0].copy()
    tz["t"] = tz["t"].dt.tz_localize("UTC")
    frames[f"daytz{n}"] = (tz, "day")
    noon = frames[f"day{n}"][0].copy()
    noon["t"] = noon["t"] + pd.Timedelta(hours=13, minutes=5)
    frames[f"daynoon{n}"] = (noon, "day")
    strings = frames[f"month{n}"][0].copy()
    strings["t"] = strings["t"].dt.strftime("%Y-%m")
    frames[f"monthstr{n}"] = (strings, "month")
    nat = frames[f"day{n}"][0].copy()
    nat.loc[n - 1, "t"] = pd.NaT
    frames[f"daynat{n}"] = (nat, "day")

checked = mismatched = 0
failures = []
for (name, (frame, freq)), method, horizon, step, missing, min_train in itertools.product(
    frames.items(), ("naive", "seasonal_naive", "bogus"), (1, 3, 8), (1, 4), ("raise", "drop"), (None, 20)
):
    kwargs = dict(value_column="v", order_by="t", method=method, horizon=horizon, step=step,
                  missing_target=missing, min_train=min_train, frequency=freq)
    if method != "naive":
        kwargs["seasonal_period"] = 4
    for fn in ("backtest_forecast",):
        a = outcome(old, frame, kwargs, fn)
        b = outcome(new, frame, kwargs, fn)
        checked += 1
        if not same(a, b):
            mismatched += 1
            failures.append((name, kwargs, a[:2] if a[0] == "error" else "ok", b[:2] if b[0] == "error" else "ok"))
    # single forecast at a mid cutoff
    if method != "bogus" and len(frame) > 10:
        fk = {k: v for k, v in kwargs.items() if k not in ("step", "min_train")}
        fk["train_cutoff"] = frame["t"].dropna().sort_values().iloc[len(frame) // 2]
        a = outcome(old, frame, fk, "forecast")
        b = outcome(new, frame, fk, "forecast")
        checked += 1
        if not same(a, b):
            mismatched += 1
            failures.append(("forecast:" + name, fk, a[:2] if a[0] == "error" else "ok", b[:2] if b[0] == "error" else "ok"))

outcomes = {}
for name, (frame, freq) in frames.items():
    o = outcome(new, frame, dict(value_column="v", order_by="t", method="naive", horizon=3, frequency=freq, missing_target="drop"))
    outcomes[o[0] if o[0] == "ok" else o[1]] = outcomes.get(o[0] if o[0] == "ok" else o[1], 0) + 1
print(f"checked={checked} mismatched={mismatched} outcome_mix={outcomes}")
for f in failures[:10]:
    print(f)
sys.exit(1 if mismatched else 0)
