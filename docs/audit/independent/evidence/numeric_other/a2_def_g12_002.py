"""DEF-G12-002: sum over an all-missing group, every path. Reference: pandas min_count=1 semantic / hand (NaN, not 0)."""
import sys
sys.path.insert(0, "/home/mohammed/AIDatasetKit-review")
import numpy as np, pandas as pd, math
from aidatasetkit.transform.reshape import group_aggregate_operation, pivot_operation
from aidatasetkit.transform.executor import apply_transform
from aidatasetkit.trends.aggregate import aggregate_by_period
from aidatasetkit.trends.financial import financial_trend
from aidatasetkit.trends.rolling import *  # noqa
from aidatasetkit.transform.cross_dataset import cross_dataset_aggregate
from aidatasetkit.contracts.relationship import RelationshipContract, Cardinality
nan = np.nan
print("reference: sum of [nan] with min_count=0 ->", pd.Series([nan]).sum(), "; min_count=1 ->", pd.Series([nan]).sum(min_count=1), "; fsum([])->", math.fsum([]))
print("-- P1 group_aggregate (apply_transform)")
df = pd.DataFrame({"g": ["a","a","b","b","c"], "v": [1.0, nan, nan, nan, 3.0]})
op = group_aggregate_operation(["g"], [{"column":"v","fn":"sum","name":"s"},{"column":"v","fn":"mean","name":"m"},{"column":"v","fn":"count","name":"n"}])
r = apply_transform(df, op); print(r.frame.to_dict("records"))
print("-- P1b via facade transform?")
from aidatasetkit.facade.facade import AIDataFacade
print([m for m in dir(AIDataFacade) if "transform" in m or "aggregate" in m or "pivot" in m or "financial" in m or "score" in m])
print("-- P2 aggregate_by_period")
d = pd.DataFrame({"t": pd.to_datetime(["2024-01-05","2024-01-20","2024-02-03","2024-03-04"]), "v":[nan,nan,5.0,nan]})
r = aggregate_by_period(d,time_column="t",frequency="month",aggregations=[{"column":"v","fn":"sum","name":"s"},{"column":"v","fn":"mean","name":"m"},{"column":"v","fn":"count","name":"n"}])
print(r.frame[["period","s","m","n"]].to_dict("records"), r.warnings)
r = aggregate_by_period(d.iloc[[0,1,2]],time_column="t",frequency="month",missing_periods="complete",aggregations=[{"column":"v","fn":"sum","name":"s"}])
print("complete:", r.frame.to_dict("records"))
print("-- P3 pivot sum")
pv = pd.DataFrame({"i":["r1","r1","r2"],"x":["x","x","y"],"v":[nan,nan,2.0]})
r = apply_transform(pv, pivot_operation(index=["i"],columns="x",values="v",aggfunc="sum")); print(r.frame.to_dict("records"))
for fn in ["mean","min","max","count"]:
    r = apply_transform(pv, pivot_operation(index=["i"],columns="x",values="v",aggfunc=fn)); print(fn, r.frame.to_dict("records"))
print("-- P4 cross_dataset_aggregate left join, orphan + all-NaN fact")
cust = pd.DataFrame({"cid":["A","B","E"],"seg":["s1","s1","s2"]})
fact = pd.DataFrame({"cid":["A","A","B"],"rev":[10.0,5.0,nan]})
for card, dk in [(Cardinality.ONE_TO_MANY, "allow")]:
    c = RelationshipContract(left_on=("cid",),right_on=("cid",),cardinality=card,how="left",duplicate_keys=dk)
    r = cross_dataset_aggregate(cust, fact, c, group_by=["cid"], aggregations=[{"column":"rev","fn":"sum","name":"rev"},{"column":"rev","fn":"count","name":"n"}], fact_side="right")
    print(r.frame.to_dict("records"), r.warnings)
    r = cross_dataset_aggregate(cust, fact, c, group_by=["seg"], aggregations=[{"column":"rev","fn":"sum","name":"rev"}], fact_side="right")
    print("by seg", r.frame.to_dict("records"))
print("-- P5 financial_trend (claimed not affected)")
f = pd.DataFrame({"t": pd.to_datetime(["2024-01-05","2024-02-03","2024-02-10"]), "rev":[nan,100.0,nan], "cost":[nan,40.0,30.0]})
r = financial_trend(f,time_column="t",frequency="month",revenue_column="rev",cost_column="cost")
print(r.table.to_dict("records"), "incomplete_periods", getattr(r,"incomplete_periods",None))
print("-- P6 rolling sum no observed")
import aidatasetkit.trends.rolling as R
dfr = pd.DataFrame({"t": pd.date_range("2024-01-01", periods=4, freq="MS"), "v": [nan, nan, 1.0, 3.0]})
r = R.rolling_metrics(dfr, value_column="v", window=2, metrics=("sum","mean","count"), order_by="t", min_periods=1)
print({c: r.frame[c].tolist() for c in r.frame.columns if c.startswith("rolling")}, "pandas ref min_count-like:", dfr.v.rolling(2, min_periods=1).sum().tolist())
print("-- P7 groupby sum min_count oracle for P1 fixture:", df.groupby("g").v.sum(min_count=1).to_dict())
