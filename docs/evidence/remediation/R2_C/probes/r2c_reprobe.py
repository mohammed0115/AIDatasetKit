"""R2-C after-fix re-probe: every CTO-036 fixture of the R2-C findings, one call
per line, each in its own try/except, so that a refusal (the intended new
behaviour) does not hide the later fixtures as it does in the frozen probes.
Oracles: scipy, numpy, math.fsum, Fraction, pandas primitives, hand counts.
Usage: PYTHONPATH=<worktree> python r2c_reprobe.py
"""
import json, math, os, tempfile, warnings
from fractions import Fraction
import numpy as np, pandas as pd
from scipy import stats
import aidatasetkit
from aidatasetkit.statistics.association import categorical_association, cramers_v
from aidatasetkit.statistics import comparison as C
from aidatasetkit.statistics.multivariate import multivariate_summary
from aidatasetkit.statistics.engine import StatisticsEngine
from aidatasetkit.transform.scaling import fit_table_scaler
from aidatasetkit.segmentation import api as S
from aidatasetkit.trends.segment_compare import compare_segments
from aidatasetkit.profiling.chunked import profile_delimited_chunks

print("# aidatasetkit:", aidatasetkit.__file__)
nan = float("nan"); inf = float("inf")


def run(label, fn):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = fn()
        print(f"{label}: {out}")
    except Exception as e:  # noqa: BLE001
        print(f"{label}: RAISES {type(e).__name__}: {e}")


def tab(m):
    rows = []
    for i, r_ in enumerate(m):
        for j, c in enumerate(r_):
            rows += [(f"r{i}", f"c{j}")] * c
    return pd.DataFrame(rows, columns=["r", "c"])


print("== NUM-001 (oracle scipy association correction=False)")
for m in ([[5, 0], [0, 5]], [[20, 10], [12, 18]], [[10, 20, 30], [30, 20, 10]]):
    ref = stats.contingency.association(np.array(m), method="cramer", correction=False)
    run(f"  V {m} oracle={ref!r}", lambda m=m: (cramers_v(np.array(m, float)), abs(cramers_v(np.array(m, float)) - ref) <= 1e-12))
r = categorical_association(tab([[5, 0], [0, 5]]), "r", "c")
print("  categorical_association perfect 2x2:", r.status, "V", r.cramers_v, "chi2", r.chi2, "p", r.p_value)
print("  assumptions:", [a.split(":")[0] for a in r.assumptions if ":" in a])
print("  scipy corrected chi2/p:", stats.chi2_contingency(np.array([[5, 0], [0, 5]]))[:2])
r = categorical_association(tab([[5, 0], [0, 5]]), "r", "c", correction=False)
print("  correction=False chi2/p:", r.chi2, r.p_value, "scipy:", stats.chi2_contingency(np.array([[5, 0], [0, 5]]), correction=False)[:2])

print("== NUM-019")
for m in ([[5, 5], [5, 100]], [[50, 50], [50, 50]]):
    r = categorical_association(tab(m), "r", "c")
    print(" ", m, "min expected (scipy)", round(stats.contingency.expected_freq(np.array(m)).min(), 3), "warnings", r.warnings)
df = tab([[5, 5], [5, 5]]); df.loc[0, "c"] = None; df.loc[1, "r"] = None
r = categorical_association(df, "r", "c")
print("  missing categories: n_used", r.n_used, "n_excluded_missing", r.n_excluded_missing, "of", len(df), r.warnings)

print("== NUM-011")
run("  t const diff", lambda: (lambda r: (r.status, r.statistic, r.p_value, r.warnings))(C.ttest_independent([1, 1, 1], [2, 2, 2])))
run("  t const same", lambda: (lambda r: (r.status, r.statistic, r.p_value, r.warnings))(C.ttest_independent([1, 1, 1], [1, 1, 1])))
run("  mwu all tied", lambda: (lambda r: (r.status, r.statistic, r.p_value, r.warnings))(C.mann_whitney_u([5, 5, 5], [5, 5, 5])))
a = [1.1, 2.3, 3.1, 4.8, 5.2, 6.9]; b = [2.2, 3.9, 4.1, 7.7, 8.1, 9.3, 10.2]
r = C.ttest_independent(a, b); s = stats.ttest_ind(a, b, equal_var=False)
print("  welch lib", r.status, r.statistic, r.p_value, "scipy", s.statistic, s.pvalue)

print("== NUM-014")
rng = np.random.default_rng(0); x = rng.normal(size=50)
df = pd.DataFrame({"a": x, "b": x * 0.5 + rng.normal(size=50) * 0.3, "k": 5.0})
r = multivariate_summary(df)
rr = float(np.corrcoef(df.a, df.b)[0, 1])
print("  vif", r.vif, "oracle 1/(1-r^2)", 1 / (1 - rr * rr), "limitations", r.limitations, "warnings", r.warnings)

print("== NUM-015")
col = np.array([0.3, 0.1 + 0.2, 0.3, 0.1 + 0.2])
run("  z_scores(ddof=1)", lambda: StatisticsEngine(col).z_scores(ddof=1))
run("  fit_table_scaler standard", lambda: fit_table_scaler(pd.DataFrame({"x": col}), ["x"], method="standard"))
run("  fit_table_scaler zeros policy", lambda: fit_table_scaler(pd.DataFrame({"x": col}), ["x"], method="standard", constant="zeros").transform(pd.DataFrame({"x": col}))["x"].tolist())

print("== NUM-016 (oracle np.average; Fraction)")
for args, kw, desc in [(([1, 2, 100], [1, 1, 1]), {"metric": "median"}, "metric=median"), (([1, inf], [1, 1]), {}, "inf value"), (([1, 2, inf], [1, 1, 1]), {"metric": "sum"}, "inf sum"), (([1, 2], [1, inf]), {}, "inf weight"), (([1, 2, 3], [1, -1, 1e-4]), {}, "signed w"), ((["1,000", "2"], [1, 1]), {}, "text"), (([1, 2, 3], [1, 1, 2]), {}, "control")]:
    run(f"  {desc}", lambda args=args, kw=kw: (lambda r: (r.status, r.metric, r.value, r.n, r.warnings))(S.weighted_metric(*args, **kw)))
print("  control oracle np.average", np.average([1, 2, 3], weights=[1, 1, 2]))

print("== NUM-017")
run("  nan comp", lambda: (lambda r: (r.status, r.value, r.warnings))(S.composite_metric({"a": nan, "b": 2.0}, {"a": 1, "b": 1})))
run("  bogus reduce", lambda: S.composite_metric({"a": 1.0, "b": 2.0}, {"a": 1, "b": 1}, reduce="bogus"))
run("  inf comp", lambda: (lambda r: (r.status, r.value, r.warnings))(S.composite_metric({"a": inf, "b": 2.0}, {"a": 1, "b": 1})))
run("  nan weight", lambda: (lambda r: (r.status, r.value, r.warnings))(S.composite_metric({"a": 1.0, "b": 2.0}, {"a": nan, "b": 1})))
run("  strict JSON of nan-comp result", lambda: json.dumps(S.composite_metric({"a": nan}, {"a": 1}).to_dict(), allow_nan=False)[:80])

print("== NUM-018 / NEW-CAP-001")
r = S.assign_numeric_bins(pd.DataFrame({"x": [1, 5, 15, "bad", nan]}), "x", bins=[0, 10])
print("  sizes", r.segment_sizes, "warnings", r.warnings)
for desc, vals, kw in [("decreasing edges", [1.0], {"bins": [10, 0]}), ("dup edges", [1.0], {"bins": [0, 5, 5]}), ("label count", [1.0], {"bins": [0, 5, 10], "labels": ["x"]}), ("all-NaN int bins", [nan], {"bins": 3}), ("inf with int bins", [1.0, 2.0, inf], {"bins": 2})]:
    run(f"  {desc}", lambda vals=vals, kw=kw: S.assign_numeric_bins(pd.DataFrame({"x": vals}), "x", **kw).segment_sizes)

print("== NUM-029 / TD-MYPY-006")
v = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0]
print("  ranks", S.percentile_ranks(v).tolist(), "oracle", [stats.percentileofscore(v, q, kind="rank") for q in v])
run("  method=ordinal", lambda: S.percentile_ranks(v, method="ordinal").tolist())
run("  method=bogus", lambda: S.percentile_ranks(v, method="bogus"))
print("  doc:", S.percentile_ranks.__doc__.splitlines()[0])

print("== DEF-G12-001 (oracle NaN-propagating sum: [3, nan, nan, nan])")
df = pd.DataFrame({"a": [1.0, nan, "x", None], "b": [2.0, 2.0, 3.0, 2.0]})
run("  default", lambda: S.deterministic_score(df, {"a": 1.0, "b": 1.0})["score"].tolist())
df2 = pd.DataFrame({"a": [1.0, nan]})
run("  a=[1,nan] default", lambda: S.deterministic_score(df2, {"a": 1})["score"].tolist())
run("  a=[1,nan] missing=zero", lambda: (lambda o: (o["score"].tolist(), o.attrs))(S.deterministic_score(df2, {"a": 1}, missing="zero")))

print("== NEW-NUMOTHER-002 / NUM-021")
df = pd.DataFrame({"s": ["a", "a", "b", "b"], "v": [1.0, inf, 2.0, 4.0], "w": [1.0, 1, 1, 1]})
for wtd in (False, True):
    def f(wtd=wtd):
        r = compare_segments(df, segment_column="s", segment_a="a", segment_b="b", value_columns=["v"], weighted=wtd, weight_column="w" if wtd else None)
        row = [x for x in r.frame.to_dict("records") if x["metric"] == "v"][0]
        return row["a_value"], row["absolute_status"], row["percentage_status"], r.warnings
    run(f"  inf {'weighted' if wtd else 'unweighted'}", f)
dt = pd.DataFrame({"s": ["a", "a", "b", "b"], "v": ["1,000", "2", "3", "5"]})
run("  text '1,000'", lambda: compare_segments(dt, segment_column="s", segment_a="a", segment_b="b", value_columns=["v"]))
df = pd.DataFrame({"s": ["a", "a", "b", "b"], "v": [10., 100, 10, 100], "w": [1, -1, 1, 0]})
r = compare_segments(df, segment_column="s", segment_a="a", segment_b="b", value_columns=["v"], weighted=True, weight_column="w")
row = [x for x in r.frame.to_dict("records") if x["metric"] == "v"][0]
print("  NUM-021 a", row["a_value"], "b", row["b_value"], "warnings", r.warnings, "oracle np.average([10],[1])", np.average([10.0], weights=[1.0]))

print("== NUM-020 (oracle math.fsum, Fraction)")
d = tempfile.mkdtemp()
for name, vals in [("p1", [0.1] * 10), ("p2", [1e16, 1, -1e16]), ("p3", [0.1 * k for k in range(1, 11)] * 3)]:
    path = os.path.join(d, name + ".csv"); pd.DataFrame({"v": vals}).to_csv(path, index=False)
    col = [c for c in profile_delimited_chunks(path, chunk_rows=1).columns if c.name == "v"][0]
    print(f"  {name} sum {col.sum!r} mean {col.mean!r} | fsum {math.fsum(vals)!r} Fraction {float(sum(map(Fraction, vals)))!r} fsum/n {math.fsum(vals) / len(vals)!r}")
