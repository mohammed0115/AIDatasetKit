"""Integrator's own oracle checks for the R2 P1 findings on the merged candidate.

Written by the integrator, independently of the R2 agents' tests. Oracles are
scipy/numpy or hand counts. Prints one PASS/FAIL line per check; exit 1 on any FAIL.
"""
import numpy as np, pandas as pd, scipy.stats as ss
from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.statistics.association import cramers_v
from aidatasetkit.trends.signals import detect_trend
from aidatasetkit.trends.compare import compare_periods, period_over_period
from aidatasetkit.trends.forecast import naive_forecast
from aidatasetkit.transform.reshape import group_aggregate_operation
fails = 0
def check(name, ok, detail=""):
    global fails; fails += not ok; print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
def refuses(fn):
    try: fn(); return False
    except ValidationError: return True

# NUM-001: Cramér's V equals scipy (uncorrected) on 2x2 / 3x4.
for t in ([[5, 0], [0, 5]], [[10, 3], [4, 9]], [[3, 7, 2, 9], [8, 1, 6, 2], [4, 4, 5, 1]]):
    a = np.array(t); ref = ss.contingency.association(a, method="cramer", correction=False)
    got = cramers_v(a); check(f"NUM-001 cramers_v {a.shape}", abs(got - ref) < 1e-12, f"{got} vs scipy {ref}")

# NUM-003: slope on the real (gapped) time axis equals linregress.
x = np.array([1, 2, 3, 7, 8, 15], dtype=float); y = np.array([2.0, 3.9, 6.1, 13.8, 16.2, 30.5])
res = detect_trend(pd.DataFrame({"t": x, "v": y}), value_column="v", order_by="t")
mag = float(res.frame["trend_magnitude"].iloc[0])
ref = ss.linregress(x, y).slope
check("NUM-003 slope vs linregress (gapped axis)", mag is not None and np.isclose(mag, ref, rtol=1e-9), f"{mag} vs {ref}")

# NUM-005: duplicate (period) keys are refused, not cross-joined.
dup = pd.DataFrame({"period": ["2024-01", "2024-01", "2024-02", "2024-02"], "v": [1.0, 2.0, 3.0, 4.0]})
check("NUM-005 period_over_period duplicate keys refused", refuses(lambda: period_over_period(dup, value_column="v", frequency="month")))

# NUM-006: text sums are refused.
txt = pd.DataFrame({"g": ["a", "a"], "amt": ["10", "20"]})
from aidatasetkit.transform import apply_transform
check("NUM-006 sum over text refused", refuses(lambda: apply_transform(txt, group_aggregate_operation(["g"], [{"column": "amt", "fn": "sum", "name": "s"}]))))
# DEF-G12-002: an all-missing group sums to missing, not 0 (hand oracle).
allna = pd.DataFrame({"g": ["a", "a", "b"], "v": [np.nan, np.nan, 4.0]})
out = apply_transform(allna, group_aggregate_operation(["g"], [{"column": "v", "fn": "sum", "name": "s"}]))
res_frame = out.frame if hasattr(out, "frame") else out[0]
sums = dict(zip(res_frame["g"], res_frame["s"]))
check("DEF-G12-002 all-missing sum is missing", pd.isna(sums["a"]) and sums["b"] == 4.0, f"{sums}")

# NUM-008: a side with a missing value is unknown, never valid.
fr = pd.DataFrame({"period": ["P1", "P1", "P2", "P2"], "v": [10.0, np.nan, 12.0, 5.0]})
r = compare_periods(fr, value_column="v", baseline_period="P1", comparison_period="P2")
st = list(r.frame["absolute_status"]) + list(r.frame["percentage_status"])
check("NUM-008 partial side not valid (baseline 10+NaN is unknown, not 10)", all(s != "valid" for s in st) and pd.isna(r.frame["baseline_value"].iloc[0]), f"{st}")

# NEW-CAP-002: '9' on an int order is refused; 9 trains on exactly 9 rows (hand count).
f = pd.DataFrame({"t": range(1, 21), "v": np.arange(20, dtype=float)})
check("NEW-CAP-002 string cutoff on int order refused", refuses(lambda: naive_forecast(f, value_column="v", order_by="t", horizon=1, train_cutoff="9")))
fc = naive_forecast(f, value_column="v", order_by="t", horizon=1, train_cutoff=9)
n = fc.training_row_count
check("NEW-CAP-002 int cutoff trains on 9 rows", n == 9, f"training_rows={n}")
tz = pd.DataFrame({"t": pd.date_range("2024-01-01", periods=10, freq="D", tz="UTC"), "v": np.arange(10.0)})
check("NEW-CAP-002 naive cutoff on tz-aware refused", refuses(lambda: naive_forecast(tz, value_column="v", order_by="t", horizon=1, train_cutoff=pd.Timestamp("2024-01-06"))))
raise SystemExit(1 if fails else 0)
