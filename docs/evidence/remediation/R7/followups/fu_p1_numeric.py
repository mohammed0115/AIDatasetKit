"""R7 follow-up for p1_numeric probes that aborted at the first case (rc=1) or whose
units changed. Each case runs on its own; oracles are numpy/pandas, not the library."""
import numpy as np, pandas as pd

def case(label, fn):
    try:
        print(label, "->", fn())
    except Exception as e:
        print(label, "-> raises", type(e).__name__ + ":", str(e)[:160])

# v01 / DEF-G12-001
from aidatasetkit.segmentation import deterministic_score
df = pd.DataFrame({"a": [1.0, np.nan, 3.0, None], "b": [2.0, 2.0, "x", 2.0]})
case("v01 default (oracle: refuse or NaN for rows 1-3)", lambda: deterministic_score(df, {"a": 1.0, "b": 1.0})["score"].tolist())
d2 = pd.DataFrame({"tenure": [5.0, np.nan], "spend": [1.0, 1.0]})
case("v01 negative weight, missing tenure (oracle: refuse, never outrank)", lambda: deterministic_score(d2, {"tenure": -1.0, "spend": 0.0})["score"].tolist())
case("v01 non-numeric 'x' with missing='zero' (oracle: refuse text)", lambda: deterministic_score(df, {"a": 1.0, "b": 1.0}, missing="zero")["score"].tolist())
case("v01 explicit missing='zero' on numeric (oracle 0 fill: [-5,0])", lambda: deterministic_score(d2, {"tenure": -1.0, "spend": 0.0}, missing="zero")["score"].tolist())

# v06 / NUM-005
from aidatasetkit.trends import period_over_period
f = pd.DataFrame({"period": ["2024-01"]*3 + ["2024-02"]*3, "v": [10, 20, 30, 40, 50, 60]})
case("v06 dup keys (oracle: refusal or one row)", lambda: period_over_period(f, value_column="v", frequency="month").frame.to_dict("records"))
f2 = pd.DataFrame({"period": ["2024-01", "2024-01", "2024-02", "2024-02"], "region": ["N", "S", "N", "S"], "v": [100, 1, 110, 2]})
case("v06 forgotten group_by (oracle: refusal)", lambda: period_over_period(f2, value_column="v", frequency="month").frame.to_dict("records"))
case("v06 control group_by=region (oracle N +10%, S +100%)", lambda: period_over_period(f2, value_column="v", frequency="month", group_by=["region"]).frame.to_dict("records"))

# v07 / NUM-006
from aidatasetkit.transform import apply_transform, group_aggregate_operation
from aidatasetkit.trends import aggregate_by_period
for dt in ("object", "string"):
    fr = pd.DataFrame({"k": ["a", "a", "b"], "amt": pd.Series(["100", "200", "5"], dtype=dt)})
    case(f"v07 sum over {dt} text (oracle: refusal or 300.0)", lambda fr=fr: apply_transform(fr, group_aggregate_operation(["k"], [{"column": "amt", "fn": "sum", "name": "s"}])).frame.to_dict("records"))
for fn in ("mean", "median", "std"):
    case(f"v07 {fn} over text (oracle: library ValidationError, not builtin TypeError)", lambda fn=fn: apply_transform(pd.DataFrame({"k": ["a", "a"], "amt": ["1", "2"]}), group_aggregate_operation(["k"], [{"column": "amt", "fn": fn, "name": "s"}])).frame.to_dict("records"))
case("v07 aggregate_by_period sum over text (oracle: refusal or 300.0)", lambda: aggregate_by_period(pd.DataFrame({"t": pd.to_datetime(["2024-01-05", "2024-01-06"]), "amt": ["100", "200"]}), time_column="t", frequency="month", aggregations=[{"column": "amt", "fn": "sum", "name": "s"}]).frame.to_dict("records"))
num = pd.DataFrame({"k": ["a", "a", "b"], "amt": [100.0, 200.0, 5.0]})
case("v07 control numeric sum (oracle a=300,b=5)", lambda: apply_transform(num, group_aggregate_operation(["k"], [{"column": "amt", "fn": "sum", "name": "s"}])).frame.to_dict("records"))

# v08 / NUM-007
from aidatasetkit.transform import cross_dataset_aggregate
from aidatasetkit.contracts import RelationshipContract, Cardinality
cust = pd.DataFrame({"cid": [1, 2], "region": ["N", "S"], "credit_limit": [1000., 500.]})
orders = pd.DataFrame({"cid": [1, 1, 1, 2], "amount": [10., 20, 30, 40]})
c = RelationshipContract(left_on=("cid",), right_on=("cid",), cardinality=Cardinality.ONE_TO_MANY, duplicate_keys="allow")
case("v08 sum over dimension measure (oracle: refusal or N=1000 S=500)", lambda: cross_dataset_aggregate(cust, orders, c, group_by=["region"], aggregations=[{"column": "credit_limit", "fn": "sum", "name": "credit"}], fact_side="right").frame.to_dict("records"))
case("v08 fact measure only (oracle rev N=60 S=40)", lambda: cross_dataset_aggregate(cust, orders, c, group_by=["region"], aggregations=[{"column": "amount", "fn": "sum", "name": "rev"}], fact_side="right").frame.to_dict("records"))
case("v08 max on dimension (oracle N=1000 S=500)", lambda: cross_dataset_aggregate(cust, orders, c, group_by=["region"], aggregations=[{"column": "credit_limit", "fn": "max", "name": "m"}], fact_side="right").frame.to_dict("records"))
print("oracle rev:", cust.merge(orders, on="cid").groupby("region").amount.sum().to_dict())

# v04 / NUM-003 third line: datetime order_by slope is per day (CHANGELOG R2 'Time series')
from aidatasetkit.trends import detect_trend
d = pd.date_range("2024-01-01", periods=8, freq="MS"); vv = np.arange(8.); vv[3:6] = np.nan
m = np.isfinite(vv); days = ((d - d[0]) / pd.Timedelta(days=1)).to_numpy(float)
print("v04 oracle np.polyfit per-day slope:", np.polyfit(days[m], vv[m], 1)[0])
print("v04 library:", detect_trend(pd.DataFrame({"t": d, "v": vv}), value_column="v", order_by="t").frame.trend_magnitude[0])
