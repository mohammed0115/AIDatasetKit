"""NEW-R7-001 evidence: rolling_metrics / moving_average with +-inf, text and boolean values.
Oracle: plain-Python trailing windows (window 2, min_periods 1) over the raw values, no pandas:
a window that holds +-inf has no finite mean/sum/min/max (numpy gives inf/nan); text and
booleans are not numbers under the library's own policy (NUM-006, NEW-NUMOTHER-002)."""
import math
import numpy as np, pandas as pd
from aidatasetkit.trends import rolling_metrics, moving_average

vals = [1.0, math.inf, 3.0, 5.0, -math.inf]
oracle = {"mean": [], "max": [], "count": []}
for i in range(len(vals)):
    w = vals[max(0, i - 1): i + 1]
    oracle["mean"].append(float(np.mean(w))); oracle["max"].append(max(w)); oracle["count"].append(len(w))
d = pd.DataFrame({"t": range(5), "v": vals})
try:
    r = rolling_metrics(d, value_column="v", window=2, metrics=("mean", "max", "count"), order_by="t", min_periods=1)
    print("lib mean ", r.frame["rolling_mean_2"].tolist(), "| oracle", oracle["mean"])
    print("lib max  ", r.frame["rolling_max_2"].tolist(), "| oracle", oracle["max"])
    print("lib count", r.frame["rolling_count_2"].tolist(), "| oracle", oracle["count"])
    print("warnings", r.warnings)
except Exception as e:
    print("inf refused:", type(e).__name__, str(e)[:120])
for label, col in (("text", ["1", "2", "3"]), ("text '1,000'", ["1,000", "2", "3"]), ("bool", [True, False, True])):
    try:
        r = moving_average(pd.DataFrame({"t": range(3), "v": col}), value_column="v", window=2, order_by="t", min_periods=1)
        print(label, "-> accepted", r.frame["rolling_mean_2"].tolist(), r.warnings, "(oracle: refusal)")
    except Exception as e:
        print(label, "-> refused", type(e).__name__, str(e)[:100])
