"""NEW-CAP-003: on the supported minimum stack (pandas 2.1.4, constraints/minimum.txt) group_aggregate,
and aggregate_by_period / financial_trend through it, call groupby(..., dropna=False, sort=False) without
observed=True (transform/reshape.py:group_aggregate:193). A categorical key with an unused category then
produces a fabricated group with sum 0.0. pandas >= 3 defaults observed=True, so the result depends on the
installed pandas. Oracle: hand arithmetic over observed rows only.
Run with the pandas-2.1.4 env:  <min-python> -B nc003_categorical_phantom_groups.py  (sys.path -> review tree)."""
import sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[5]))
import pandas as pd
from aidatasetkit.transform import apply_transform, group_aggregate_operation
from aidatasetkit.trends import aggregate_by_period
print("pandas", pd.__version__)
warnings.simplefilter("always")
f = pd.DataFrame({"region": pd.Categorical(["N", "N", "S"], categories=["N", "S", "W"]), "v": [1.0, 2.0, 5.0]})
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    r = apply_transform(f, group_aggregate_operation(("region",), [{"column": "v", "fn": "sum", "name": "s"}, {"column": "v", "fn": "count", "name": "n"}]))
print("group_aggregate:", r.frame.astype(str).to_dict("list"), "| oracle {N: s=3 n=2, S: s=5 n=1}; no W row", "| warnings:", [type(x.message).__name__ for x in w])
t = pd.DataFrame({"t": pd.to_datetime(["2024-01-05", "2024-01-06", "2024-01-07"]), "region": f["region"], "revenue": [1.0, 2.0, 5.0]})
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    r = aggregate_by_period(t, time_column="t", frequency="month", aggregations=[{"column": "revenue", "fn": "sum", "name": "rev"}], group_by=["region"])
print("aggregate_by_period:", r.frame.astype(str).to_dict("list"), "| oracle Jan N=3 S=5; no W row", "| warnings:", [type(x.message).__name__ for x in w])
try:
    from aidatasetkit.trends import financial_trend
    import inspect
    print("financial_trend signature:", inspect.signature(financial_trend))
except Exception as e:
    print("financial_trend import", type(e).__name__, e)
ft = pd.DataFrame({"t": t["t"], "region": t["region"], "revenue": [1.0, 2.0, 5.0], "cost": [0.5, 0.5, 1.0]})
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    try:
        r = financial_trend(ft, time_column="t", frequency="month", revenue_column="revenue", cost_column="cost", group_by=["region"])
        print("financial_trend:", r.table.astype(str).to_dict("list"), "| oracle N rev=3 cost=1, S rev=5 cost=1; no W row", "| warnings:", [type(x.message).__name__ for x in w])
    except Exception as e:
        print("financial_trend", type(e).__name__, str(e)[:150])
