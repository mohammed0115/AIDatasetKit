"""Part C: §9 topics not settled by P1.
Weekly / intraday / month-end / missing periods outside backtest; revenue/cost/margin with
exact Fraction; fact-table grain; DEF-G12-003; degenerate tests.
Oracles: pandas Period/groupby primitives, fractions.Fraction, scipy, hand arithmetic."""
import sys, math, json, warnings
sys.path.insert(0, "/home/mohammed/AIDatasetKit-review")
import numpy as np, pandas as pd
from fractions import Fraction
from scipy import stats
from aidatasetkit.trends.aggregate import aggregate_by_period
from aidatasetkit.trends.financial import financial_trend
from aidatasetkit.trends.rolling import rolling_metrics
from aidatasetkit import trends as T
from aidatasetkit.transform.cross_dataset import cross_dataset_aggregate
from aidatasetkit.contracts.relationship import RelationshipContract, Cardinality, validate_relationship
from aidatasetkit.statistics.association import categorical_association
from aidatasetkit.statistics.bivariate import correlation
from aidatasetkit.statistics import comparison as C
from aidatasetkit.statistics.multivariate import multivariate_summary
from aidatasetkit.trends.segment_compare import compare_segments
from aidatasetkit.evidence.agent_context import result_payload
nan, inf = np.nan, np.inf

def tryit(label, f):
    try:
        r = f(); print(label, "->", r)
    except Exception as e:
        print(label, "-> RAISES", type(e).__name__, str(e)[:110])

AGG = [{"column": "v", "fn": "sum", "name": "s"}, {"column": "v", "fn": "count", "name": "n"}]
print("== C1 intraday timestamps into day/month periods (oracle: pandas to_period groupby)")
d = pd.DataFrame({"t": pd.to_datetime(["2024-01-31 23:59:59", "2024-02-01 00:00:00", "2024-02-01 12:30:00",
                                        "2024-02-29 18:00:00", "2024-03-01 00:00:01"]), "v": [1.0, 2, 4, 8, 16]})
for freq, pf in [("day", "D"), ("month", "M")]:
    r = aggregate_by_period(d, time_column="t", frequency=freq, aggregations=AGG)
    ref = d.groupby(d.t.dt.to_period(pf)).v.sum()
    lib = dict(zip(r.frame["period"], r.frame["s"]))
    print(freq, "lib", lib, "ref", {str(k): v for k, v in ref.items()}, "MATCH" if lib == {str(k): v for k, v in ref.items()} else "MISMATCH")
print("== C2 month-end dates into month periods (leap Feb)")
me = pd.DataFrame({"t": pd.date_range("2024-01-31", periods=4, freq="ME"), "v": [1.0, 2, 3, 4]})
r = aggregate_by_period(me, time_column="t", frequency="month", aggregations=AGG)
print(r.frame[["period", "s"]].to_dict("records"), "ref", [str(p) for p in me.t.dt.to_period("M")])
r = aggregate_by_period(me, time_column="t", frequency="quarter", aggregations=AGG)
print("quarter", r.frame[["period", "s"]].to_dict("records"), "ref", me.groupby(me.t.dt.to_period("Q")).v.sum().to_dict())
print("== C3 weekly, default anchor vs ISO (NUM-013 context) and year boundary")
w = pd.DataFrame({"t": pd.to_datetime(["2024-12-29", "2024-12-30", "2025-01-05", "2025-01-06"]), "v": [1.0, 2, 4, 8]})
r = aggregate_by_period(w, time_column="t", frequency="week", aggregations=AGG)
iso = w.groupby(w.t.dt.isocalendar().week.astype(int)).v.sum().to_dict()
print("lib default", r.frame[["period", "s"]].to_dict("records"), "| ISO", iso, "| W-SUN pandas", w.groupby(w.t.dt.to_period("W-SUN")).v.sum().to_dict())
print("== C4 timezone policy")
tz = pd.DataFrame({"t": pd.to_datetime(["2024-01-31 23:30"]).tz_localize("UTC"), "v": [1.0]})
tryit("tz-aware default require_naive", lambda: aggregate_by_period(tz, time_column="t", frequency="day", aggregations=AGG).frame.to_dict("records"))
print("== C5 missing periods: omit vs complete; PoP across gap; rolling across gap")
g = pd.DataFrame({"t": pd.to_datetime(["2024-01-15", "2024-03-15", "2024-04-15"]), "v": [10.0, 30, 40]})
r = aggregate_by_period(g, time_column="t", frequency="month", aggregations=[{"column": "v", "fn": "sum", "name": "v"}])
print("omit", r.frame.to_dict("records"), r.warnings)
pop = T.period_over_period(r.frame, value_column="v", frequency="month")
print("PoP omit-frame", [(x["comparison_period"], x["baseline_period"], x["percentage_change"], x["percentage_status"]) for x in pop.frame.to_dict("records")])
rc = aggregate_by_period(g, time_column="t", frequency="month", missing_periods="complete", aggregations=[{"column": "v", "fn": "sum", "name": "v"}])
print("complete", rc.frame.to_dict("records"), rc.warnings)
rl = rolling_metrics(g, value_column="v", window=2, metrics=("sum",), order_by="t", min_periods=2)
print("rolling window=2 obs across Feb gap", rl.frame["rolling_sum_2"].tolist(), "warnings", rl.warnings,
      "| calendar ref (2 months: Feb missing)", g.set_index("t").v.rolling("62D", min_periods=1).sum().tolist())
print("== C6 revenue/cost/margin totals vs exact Fraction (decimal-like cents)")
rng = np.random.default_rng(11)
cents_r = rng.integers(1, 10_000_000, size=500); cents_c = rng.integers(1, 9_000_000, size=500)
rev = cents_r / 100.0; cost = cents_c / 100.0
t = pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 90, size=500), unit="D")
f = pd.DataFrame({"t": t, "rev": rev, "cost": cost})
fr = financial_trend(f, time_column="t", frequency="month", revenue_column="rev", cost_column="cost")
worst = 0.0
for row in fr.table.to_dict("records"):
    m = f.t.dt.to_period("M").astype(str) == row["period"]
    R = sum(Fraction(int(c), 100) for c in cents_r[m.to_numpy()]); Cc = sum(Fraction(int(c), 100) for c in cents_c[m.to_numpy()])
    M = R - Cc; ratio = M / R
    errs = [abs(Fraction(row["revenue"]) - R) / R, abs(Fraction(row["cost"]) - Cc) / Cc, abs(Fraction(row["margin"]) - M) / abs(M), abs(Fraction(row["margin_ratio"]) - ratio) / abs(ratio)]
    worst = max(worst, float(max(errs)))
    print(row["period"], "rev", row["revenue"], "exact", float(R), "margin", row["margin"], "exact", float(M), "ratio", row["margin_ratio"], "exact", float(ratio))
print("max relative error vs Fraction:", worst, "OK(<1e-14)" if worst < 1e-14 else "LARGE")
tot = fr.table.revenue.sum(); print("grand total lib", tot, "exact", float(sum(Fraction(int(c), 100) for c in cents_r)))
print("conservation: rows per period sum", int(fr.table.rows.sum()), "== input", len(f))
print("-- cancellation: revenue 1e15+0.01 vs cost 1e15")
f2 = pd.DataFrame({"t": pd.to_datetime(["2024-01-01"] * 2), "rev": [1e15, 0.01], "cost": [1e15, 0.0]})
fr2 = financial_trend(f2, time_column="t", frequency="month", revenue_column="rev", cost_column="cost")
print("margin lib", fr2.table.margin.iloc[0], "exact", float(Fraction(1e15) + Fraction(0.01) - Fraction(1e15)), "Decimal 0.01")
print("== C7 fact-table grain")
cust = pd.DataFrame({"cid": [1, 2, 2], "region": ["N", "S", "S2"]})  # duplicate 'one'-side key
orders = pd.DataFrame({"cid": [1, 1, 2], "amount": [10.0, 20, 40]})
c = RelationshipContract(left_on=("cid",), right_on=("cid",), cardinality=Cardinality.ONE_TO_MANY, duplicate_keys="allow")
rep = validate_relationship(cust, orders, c); print("declared 1:m, left dup: status", rep.status, rep.observed_cardinality, [v.code for v in rep.violations])
tryit("cross_dataset_aggregate on it", lambda: cross_dataset_aggregate(cust, orders, c, group_by=["region"], aggregations=[{"column": "amount", "fn": "sum", "name": "rev"}], fact_side="right").frame.to_dict("records"))
print(" oracle fact total", orders.amount.sum())
cust_ok = pd.DataFrame({"cid": [1, 2], "region": ["N", "S"]})
r = cross_dataset_aggregate(cust_ok, orders, c, group_by=["region"], aggregations=[{"column": "amount", "fn": "sum", "name": "rev"}], fact_side="right")
ref = orders.merge(cust_ok, on="cid").groupby("region").amount.sum().to_dict()
print("1:m clean lib", r.frame.to_dict("records"), "ref", ref, "conservation", r.frame.rev.sum() == orders.amount.sum())
tryit("1:m fact_side=left", lambda: cross_dataset_aggregate(cust_ok, orders, c, group_by=["region"], aggregations=[{"column": "amount", "fn": "sum", "name": "rev"}], fact_side="left"))
cm = RelationshipContract(left_on=("cid",), right_on=("cid",), cardinality=Cardinality.MANY_TO_MANY, duplicate_keys="allow")
tryit("m:m refused", lambda: cross_dataset_aggregate(cust, orders, cm, group_by=["region"], aggregations=[{"column": "amount", "fn": "sum", "name": "rev"}]))
orph = pd.DataFrame({"cid": [1, 1, 3], "amount": [10.0, 20, 99]})  # fact with no dimension row
ci = RelationshipContract(left_on=("cid",), right_on=("cid",), cardinality=Cardinality.ONE_TO_MANY, duplicate_keys="allow")
tryit("inner join orphan fact (cid 3) total", lambda: (lambda r: (r.frame.to_dict("records"), r.warnings, dict(r.metrics)))(cross_dataset_aggregate(cust_ok, orph, ci, group_by=["region"], aggregations=[{"column": "amount", "fn": "sum", "name": "rev"}], fact_side="right")))
print(" oracle fact total incl orphan", orph.amount.sum())
print("== C8 DEF-G12-003 to_dict carries no values; result_payload does")
df = pd.DataFrame({"s": ["a", "a", "b", "b"], "v": [1.0, 3, 10, 30]})
res = compare_segments(df, segment_column="s", segment_a="a", segment_b="b", value_columns=["v"])
dd = json.dumps(res.to_dict(), default=str)
print("to_dict has a_value?", "a_value" in dd, "| has 2.0 (mean a)?", "2.0" in dd)
pl = result_payload(res); row = [x for x in pl["results"] if x["metric"] == "v"][0]
print("result_payload a_value", row["a_value"], "ref", np.mean([1, 3]), "b_value", row["b_value"], "ref", np.mean([10, 30]))
res2 = compare_segments(pd.DataFrame({"s": ["a", "b"], "v": [inf, 1.0]}), segment_column="s", segment_a="a", segment_b="b", value_columns=["v"])
print("payload non_finite_cells", result_payload(res2)["non_finite_cells"])
print("== C9 degenerate tests")
tryit("chi2 single row category", lambda: (lambda r: (r.status, r.chi2, r.p_value, r.cramers_v, r.limitations))(categorical_association(pd.DataFrame({"r": ["a"] * 6, "c": ["x", "y"] * 3}), "r", "c")))
tryit("chi2 n=2 diagonal", lambda: (lambda r: (r.status, r.chi2, r.p_value, r.cramers_v, r.limitations))(categorical_association(pd.DataFrame({"r": ["a", "b"], "c": ["x", "y"]}), "r", "c")))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    print(" scipy chi2 [[1,0],[0,1]] corrected", stats.chi2_contingency([[1, 0], [0, 1]])[:2], "uncorrected", stats.chi2_contingency([[1, 0], [0, 1]], correction=False)[:2])
tryit("pearson n=2", lambda: correlation([1, 2], [3, 5]))
tryit("spearman all ties in y", lambda: correlation([1, 2, 3], [4, 4, 4], method="spearman"))
tryit("kendall n=2", lambda: correlation([1, 2], [2, 1], method="kendall"))
tryit("ttest n=2 each", lambda: (lambda r: (r.status, r.statistic, r.p_value))(C.ttest_independent([1, 2], [3, 5])))
print(" scipy welch n=2", stats.ttest_ind([1, 2], [3, 5], equal_var=False))
tryit("mwu n=1 each", lambda: (lambda r: (r.status, r.statistic, r.p_value, r.limitations))(C.mann_whitney_u([1], [2])))
print(" scipy mwu n=1", stats.mannwhitneyu([1], [2]))
tryit("ttest one sample constant other varying", lambda: (lambda r: (r.status, r.statistic, r.p_value))(C.ttest_independent([5, 5, 5], [1, 2, 3])))
print(" scipy", stats.ttest_ind([5, 5, 5], [1, 2, 3], equal_var=False))
tryit("multivariate single column", lambda: (lambda r: (r.status, r.vif, r.limitations))(multivariate_summary(pd.DataFrame({"a": [1.0, 2, 3]}))))
tryit("multivariate 2 rows 2 cols", lambda: (lambda r: (r.status, r.correlation_matrix, r.vif, r.limitations))(multivariate_summary(pd.DataFrame({"a": [1.0, 2], "b": [3.0, 1]}))))
tryit("detect_trend n=2", lambda: T.detect_trend(pd.DataFrame({"t": [0, 1], "v": [1.0, 3]}), value_column="v", order_by="t").frame.to_dict("records"))
