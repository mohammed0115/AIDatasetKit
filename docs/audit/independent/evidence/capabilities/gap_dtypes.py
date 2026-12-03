"""§14 unexpected dtypes: bool, category, Int64/Float64 nullable, uint64, tz-aware datetime, Decimal, mixed object.
Oracles: numpy / plain Python on the non-missing values (never the library's own output).
Run under the review venv (pandas 3.x) and, read-only, under the pandas-2.1.4 minimum env:
  python -B gap_dtypes.py   (sys.path points at the review worktree; no bytecode written)
"""
import sys, pathlib, warnings, decimal, math
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[5]))
import numpy as np, pandas as pd
import aidatasetkit
from aidatasetkit.profiling import DataProfiler
from aidatasetkit.transform import apply_transform, group_aggregate_operation
from aidatasetkit.trends import aggregate_by_period, compare_segments
from aidatasetkit.segmentation import profile_segments, assign_categorical_segments
print("python", sys.version.split()[0], "pandas", pd.__version__, "numpy", np.__version__, "aidatasetkit from", pathlib.Path(aidatasetkit.__file__).parent)
warnings.simplefilter("always")

def close(a, b):
    return (a is None and b is None) or (a is not None and b is not None and math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12))

# 1. numeric summaries on nullable / unusual dtypes vs numpy on present values
cols = {
    "Int64": pd.array([1, None, 3, 4, 10], dtype="Int64"),
    "Float64": pd.array([1.5, None, 3.25, 4.0, 10.0], dtype="Float64"),
    "uint64_big": np.array([2**63 + 1, 2**63 + 3, 2**63 + 5, 2**63 + 7, 2**63 + 9], dtype="uint64"),
    "bool": np.array([True, False, True, True, False]),
    "boolean_na": pd.array([True, None, False, True, True], dtype="boolean"),
}
for name, arr in cols.items():
    df = pd.DataFrame({name: arr})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        c = DataProfiler().profile(df).column(name)
    present = [v for v in list(arr) if v is not None and not (isinstance(v, float) and math.isnan(v)) and v is not pd.NA]
    num = c.numeric
    if num is None:
        print(f"[1] {name:11s} kind={c.detected_kind.value:11s} numeric=None warnings={[str(x.message)[:60] for x in w]}")
        continue
    xs = [float(int(v)) if isinstance(v, (bool, np.bool_)) else float(v) for v in present]
    if name == "uint64_big":
        exact_mean = sum(int(v) for v in present) / len(present)  # Fraction-free exact int sum
        xs_exact = [int(v) for v in present]
        oracle = dict(min=min(xs_exact), max=max(xs_exact), mean=exact_mean)
    else:
        oracle = dict(min=min(xs), max=max(xs), mean=float(np.mean(xs)))
    got = dict(min=num.minimum, max=num.maximum, mean=num.mean)
    ok = all(close(got[k], oracle[k]) for k in oracle)
    exact = (name != "uint64_big") or (int(got["min"]) == oracle["min"] and int(got["max"]) == oracle["max"])
    print(f"[1] {name:11s} kind={c.detected_kind.value:11s} got={got} oracle={oracle} match={ok} exact_int_extremes={exact} warnings={[str(x.message)[:60] for x in w]}")

# 2. group_aggregate / profile_segments / compare_segments with a categorical key that has an UNUSED category
frame = pd.DataFrame({"region": pd.Categorical(["N", "N", "S"], categories=["N", "S", "W"]), "v": [1.0, 2.0, 5.0]})
oracle_groups = {"N": 3.0, "S": 5.0}  # hand arithmetic over observed rows only
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    r = apply_transform(frame, group_aggregate_operation(("region",), [{"column": "v", "fn": "sum", "name": "s"}]))
got = {str(k): float(v) for k, v in zip(r.frame["region"], r.frame["s"])}
print(f"[2] group_aggregate categorical key: got={got} oracle={oracle_groups} phantom_groups={sorted(set(got) - set(oracle_groups))} warnings={[type(x.message).__name__ + ':' + str(x.message)[:70] for x in w]}")
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    try:
        p = profile_segments(assign_categorical_segments(frame, "region"), value_columns=["v"])
        print("[2] profile_segments:", [(s.to_dict() if hasattr(s, "to_dict") else s) for s in p])
    except Exception as e:
        print("[2] profile_segments", type(e).__name__, str(e)[:120])
print("    warnings:", [type(x.message).__name__ + ':' + str(x.message)[:70] for x in w])

# 3. aggregate_by_period with Int64 values containing NA (sum must not invent values)
t = pd.to_datetime(["2024-01-05", "2024-01-20", "2024-02-03", "2024-02-10"])
df = pd.DataFrame({"t": t, "v": pd.array([1, None, 4, 5], dtype="Int64")})
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    try:
        r = aggregate_by_period(df, time_column="t", frequency="month", aggregations=[{"column": "v", "fn": "sum", "name": "s"}, {"column": "v", "fn": "count", "name": "n"}])
        print("[3] aggregate_by_period Int64:", r.frame.to_dict("list"), "| oracle: s Jan=1 (1 of 2 observed) Feb=9; n Jan=1 Feb=2", r.warnings if hasattr(r, "warnings") else "")
    except Exception as e:
        print("[3] aggregate_by_period Int64", type(e).__name__, str(e)[:150])
print("    warnings:", [type(x.message).__name__ + ':' + str(x.message)[:70] for x in w])

# 4. Decimal and mixed-object values through group_aggregate sum (NUM-006 class) and profile kind
for label, vals in {"Decimal": [decimal.Decimal("1.10"), decimal.Decimal("2.20"), decimal.Decimal("3.30")],
                    "mixed_obj": [1, "2", 3.0]}.items():
    df = pd.DataFrame({"k": ["a", "a", "a"], "v": pd.Series(vals, dtype=object)})
    kind = DataProfiler().profile(df).column("v").detected_kind.value
    try:
        r = apply_transform(df, group_aggregate_operation(("k",), [{"column": "v", "fn": "sum", "name": "s"}]))
        print(f"[4] {label:9s} profile kind={kind} group sum={r.frame['s'].tolist()!r} warnings={getattr(r, 'warnings', ())}")
    except Exception as e:
        print(f"[4] {label:9s} profile kind={kind} group sum -> {type(e).__module__}.{type(e).__name__}: {str(e)[:100]}")

# 5. compare_segments on boolean segment column and nullable Int64 measure
df = pd.DataFrame({"seg": [True, True, False, False], "v": pd.array([1, 3, None, 6], dtype="Int64")})
try:
    r = compare_segments(df, value_columns=["v"], segment_column="seg", segment_a=True, segment_b=False)
    print("[5] compare_segments bool/Int64:", r.frame.to_dict("list") if hasattr(r, "frame") else r.to_dict(), "| oracle mean A=2.0 B=6.0 (NA excluded)")
except Exception as e:
    print("[5] compare_segments bool/Int64", type(e).__module__, type(e).__name__, str(e)[:150])
