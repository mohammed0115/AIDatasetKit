"""Companion probe: every case of v06_num005 and nc002 (which stop at the first
refusal because the frozen scripts do not catch exceptions), plus the v04
date-gap case against its real-time-axis oracle. External oracles only."""
import numpy as np
import pandas as pd
from scipy.stats import linregress

from aidatasetkit.trends import detect_trend, forecast, period_over_period


def run(label, fn):
    try:
        print(label, "->", fn())
    except Exception as exc:  # noqa: BLE001
        print(label, "->", type(exc).__name__, str(exc)[:160])


print("== v06 NUM-005")
f1 = pd.DataFrame({"period": ["2024-01"] * 3 + ["2024-02"] * 3, "v": [10, 20, 30, 40, 50, 60]})
run("frame1 no group_by", lambda: len(period_over_period(f1, value_column="v", frequency="month").frame))
f2 = pd.DataFrame({"period": ["2024-01", "2024-01", "2024-02", "2024-02"], "region": ["N", "S", "N", "S"], "v": [100, 1, 110, 2]})
run("frame2 no group_by", lambda: len(period_over_period(f2, value_column="v", frequency="month").frame))
run("frame2 group_by region (oracle N +10%, S +100%)", lambda: period_over_period(
    f2, value_column="v", frequency="month", group_by=["region"]).frame[["comparison_period", "region", "percentage_change", "percentage_status"]].to_dict("records"))

print("== nc002 NEW-CAP-002 (oracle: 9 rows, forecast 9.0, or refusal)")
df = pd.DataFrame({"i": range(1, 21), "v": np.arange(1, 21, dtype=float)})
for cutoff in (9, 9.0, "9", np.int64(9)):
    run(f"int order cutoff={cutoff!r}", lambda c=cutoff: (lambda r: (r.status, r.training_row_count, r.frame["forecast_value"].tolist()))(
        forecast(df, value_column="v", order_by="i", method="naive", horizon=2, train_cutoff=c)))
tt = pd.date_range("2024-03-07", periods=8, freq="D", tz="America/New_York")
d = pd.DataFrame({"t": tt, "v": np.arange(8.0)})
for cutoff in (tt[5], pd.Timestamp("2024-03-12"), "2024-03-12"):
    run(f"tz-aware order cutoff={cutoff!r} (inclusive oracle 6 or refusal)", lambda c=cutoff: (lambda r: (r.status, r.training_row_count))(
        forecast(d, value_column="v", order_by="t", method="naive", horizon=1, train_cutoff=c, frequency="day")))

print("== v04 NUM-003 date-gap case on the real time axis")
dd = pd.date_range("2024-01-01", periods=8, freq="MS")
vv = np.arange(8.0)
vv[3:6] = np.nan
r = detect_trend(pd.DataFrame({"t": dd, "v": vv}), value_column="v", order_by="t")
days = np.asarray((dd - dd[0]) / pd.Timedelta(days=1), dtype=float)
m = np.isfinite(vv)
print("lib slope/day", r.frame.iloc[0]["trend_magnitude"], "linregress(days) ", linregress(days[m], vv[m]).slope,
      "warnings", r.warnings, "time_unit", r.parameters["time_unit"])
