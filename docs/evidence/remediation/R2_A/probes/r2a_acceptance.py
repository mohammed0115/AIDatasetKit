"""R2-A acceptance: every call of v07_num006 / v08_num007 (those probes stop at
their first, now refused, call), plus the NEW-CAP-003 cross-dataset path.
Oracles: float arithmetic and plain pandas merge + groupby."""
import pandas as pd
from aidatasetkit.contracts import Cardinality, RelationshipContract
from aidatasetkit.transform import apply_transform, cross_dataset_aggregate, group_aggregate_operation
from aidatasetkit.trends import aggregate_by_period


def attempt(label, fn):
    try:
        out = fn()
        print(label, "->", out)
    except Exception as exc:  # noqa: BLE001 - probe prints the outcome
        print(label, "-> raises", type(exc).__name__, str(exc)[:110])


for dt in ("object", "string"):
    f = pd.DataFrame({"k": ["a", "a", "b"], "amt": pd.Series(["100", "200", "5"], dtype=dt)})
    attempt(f"v07 group_aggregate sum {dt}", lambda f=f: apply_transform(
        f, group_aggregate_operation(["k"], [{"column": "amt", "fn": "sum", "name": "s"}])).frame.to_dict("records"))
for fn in ("mean", "median", "std"):
    attempt(f"v07 {fn} on text", lambda fn=fn: apply_transform(
        pd.DataFrame({"k": ["a", "a"], "amt": ["1", "2"]}),
        group_aggregate_operation(["k"], [{"column": "amt", "fn": fn, "name": "s"}])).frame.to_dict("records"))
attempt("v07 aggregate_by_period sum text", lambda: aggregate_by_period(
    pd.DataFrame({"t": pd.to_datetime(["2024-01-05", "2024-01-06"]), "amt": ["100", "200"]}),
    time_column="t", frequency="month",
    aggregations=[{"column": "amt", "fn": "sum", "name": "s"}]).frame.to_dict("records"))
num = pd.DataFrame({"k": ["a", "a"], "amt": pd.Series(["100", "200"]).astype("float64")})
attempt("v07 numeric control (oracle 300.0)", lambda: apply_transform(
    num, group_aggregate_operation(["k"], [{"column": "amt", "fn": "sum", "name": "s"}])).frame.to_dict("records"))

cust = pd.DataFrame({"cid": [1, 2], "region": ["N", "S"], "credit_limit": [1000., 500.]})
orders = pd.DataFrame({"cid": [1, 1, 1, 2], "amount": [10., 20, 30, 40]})
c = RelationshipContract(left_on=("cid",), right_on=("cid",), cardinality=Cardinality.ONE_TO_MANY,
                         duplicate_keys="allow")
attempt("v08 credit_limit sum (dimension measure)", lambda: cross_dataset_aggregate(
    cust, orders, c, group_by=["region"], aggregations=[
        {"column": "amount", "fn": "sum", "name": "rev"},
        {"column": "credit_limit", "fn": "sum", "name": "credit"}], fact_side="right").frame.to_dict("records"))
attempt("v08 fact-side only", lambda: cross_dataset_aggregate(
    cust, orders, c, group_by=["region"], aggregations=[
        {"column": "amount", "fn": "sum", "name": "rev"}], fact_side="right").frame.to_dict("records"))
print("oracle rev by region:", cust.merge(orders, on="cid").groupby("region").amount.sum().to_dict())
c_default = RelationshipContract(left_on=("cid",), right_on=("cid",), cardinality=Cardinality.ONE_TO_MANY)
attempt("NUM-024 default contract on the v08 data", lambda: cross_dataset_aggregate(
    cust, orders, c_default, group_by=["region"], aggregations=[
        {"column": "amount", "fn": "sum", "name": "rev"}]).status)
cat = cust.assign(region=pd.Categorical(["N", "S"], categories=["N", "S", "W"]))
attempt("NEW-CAP-003 cross_dataset categorical", lambda: cross_dataset_aggregate(
    cat, orders, c, group_by=["region"], aggregations=[
        {"column": "amount", "fn": "sum", "name": "rev"}]).frame.astype(str).to_dict("list"))
