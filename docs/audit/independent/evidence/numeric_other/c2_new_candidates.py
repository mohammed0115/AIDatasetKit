"""Part C2: candidate new findings. Oracles: pandas groupby/merge, numpy, hand arithmetic."""
import sys, warnings
sys.path.insert(0, "/home/mohammed/AIDatasetKit-review")
warnings.simplefilter("ignore")
import numpy as np, pandas as pd
from aidatasetkit.transform.cross_dataset import cross_dataset_aggregate
from aidatasetkit.contracts.relationship import RelationshipContract, Cardinality, validate_relationship
from aidatasetkit.trends.segment_compare import compare_segments
from aidatasetkit.trends.rolling import rolling_metrics
from aidatasetkit.evidence.agent_context import result_payload
nan, inf = np.nan, np.inf
print("== X1 cross_dataset_aggregate: fact rows with no dimension row vanish from totals (default how=inner)")
cust = pd.DataFrame({"cid": [1, 2], "region": ["N", "S"]})
orders = pd.DataFrame({"cid": [1, 1, 2, 3, 3], "amount": [10.0, 20, 40, 500, 500]})
c = RelationshipContract(left_on=("cid",), right_on=("cid",), cardinality=Cardinality.ONE_TO_MANY, duplicate_keys="allow")
rep = validate_relationship(cust, orders, c)
print("validate_relationship:", rep.status, "right_orphan_rows", rep.right_orphan_rows, "violations", [v.code.value for v in rep.violations])
r = cross_dataset_aggregate(cust, orders, c, group_by=["region"], aggregations=[{"column": "amount", "fn": "sum", "name": "rev"}], fact_side="right")
print("lib", r.frame.to_dict("records"), "warnings", r.warnings, "metrics", dict(r.metrics), "limitations", r.limitations)
print("oracle input fact total", orders.amount.sum(), "| lib output total", r.frame.rev.sum(), "| orphan total", orders[~orders.cid.isin(cust.cid)].amount.sum())
print("oracle pandas left-from-fact groupby(dropna=False):", orders.merge(cust, on="cid", how="left").groupby("region", dropna=False).amount.sum().to_dict())
c2 = RelationshipContract(left_on=("cid",), right_on=("cid",), cardinality=Cardinality.ONE_TO_MANY, duplicate_keys="allow", require_referential_integrity=True)
try:
    cross_dataset_aggregate(cust, orders, c2, group_by=["region"], aggregations=[{"column": "amount", "fn": "sum", "name": "rev"}], fact_side="right"); print("opt-in integrity: accepted")
except Exception as e: print("opt-in require_referential_integrity=True ->", type(e).__name__, str(e)[:90])
c3 = RelationshipContract(left_on=("cid",), right_on=("cid",), cardinality=Cardinality.ONE_TO_MANY, duplicate_keys="allow", how="right")
r3 = cross_dataset_aggregate(cust, orders, c3, group_by=["region"], aggregations=[{"column": "amount", "fn": "sum", "name": "rev"}], fact_side="right")
print("how=right:", r3.frame.to_dict("records"), "(null region group dropped too?)", r3.frame.rev.sum())
print("== X2 compare_segments: inf and text in values")
df = pd.DataFrame({"s": ["a", "a", "b", "b"], "v": [1.0, inf, 2.0, 4.0], "w": [1.0, 1, 1, 1]})
for wtd in (False, True):
    r = compare_segments(df, segment_column="s", segment_a="a", segment_b="b", value_columns=["v"], weighted=wtd, weight_column="w" if wtd else None)
    row = [x for x in r.frame.to_dict("records") if x["metric"] == "v"][0]
    print("weighted" if wtd else "unweighted", "a_value", row["a_value"], row["absolute_status"], row["percentage_status"], "warnings", r.warnings)
dt = pd.DataFrame({"s": ["a", "a", "b", "b"], "v": ["1,000", "2", "3", "5"]})
r = compare_segments(dt, segment_column="s", segment_a="a", segment_b="b", value_columns=["v"])
row = [x for x in r.frame.to_dict("records") if x["metric"] == "v"][0]
print("text '1,000' a_value", row["a_value"], row["absolute_status"], "warnings", r.warnings, "| oracle: 1000 and 2 -> mean 501, or refuse")
print("== X3 rolling_metrics: inf input silently treated as missing")
d2 = pd.DataFrame({"t": range(4), "v": [1.0, inf, 3.0, 5.0]})
r = rolling_metrics(d2, value_column="v", window=2, metrics=("mean",), order_by="t", min_periods=1)
print("lib", r.frame["rolling_mean_2"].tolist(), "warnings", r.warnings, "| pandas rolling(2,min_periods=1).mean()", d2.v.rolling(2, min_periods=1).mean().tolist())
print("== X4 result_payload non_finite_cells counts inf only")
r = compare_segments(pd.DataFrame({"s": ["a", "b"], "v": [nan, 1.0]}), segment_column="s", segment_a="a", segment_b="b", value_columns=["v"])
p = result_payload(r); print("NaN cells -> None; non_finite_cells", p["non_finite_cells"])
