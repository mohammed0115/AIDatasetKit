"""NEW-TYPE-001 (resource impact): the pre-merge projected-size guard is bypassed for bool-vs-int keys.
_estimate_join_rows (transform/join.py:258-280) intersects groupby indexes; Index([1]) ∩ Index([True]) is empty,
so projected=0, while pd.merge matches True==1. The merge is materialised, then the post-merge guard
(join.py:217-225) fires. Control: identical sizes with int-vs-int keys are refused BEFORE materialisation.
Oracle: hand arithmetic n*n rows, and pandas.Index.intersection / pd.merge primitives."""
import time, tracemalloc
import pandas as pd
from aidatasetkit.transform.join import apply_join, join_tables_operation
from aidatasetkit.transform.types import TransformLimits
n = 1500
left = pd.DataFrame({"k": [1] * n + [2], "a": range(n + 1)})  # one extra key value 2 empties the bool/int index intersection
print("oracle: Index([1,2]).intersection(Index([True])) =", list(pd.Index([1, 2]).intersection(pd.Index([True]))), "vs Index([1]) ->", list(pd.Index([1]).intersection(pd.Index([True]))),
      "| pd.merge rows for 3x3 =", len(pd.merge(pd.DataFrame({"k": [1]*3}), pd.DataFrame({"k": [True]*3}), on="k")))
op = join_tables_operation(left_on=["k"], right_on=["k"], how="inner")
for label, rkey in (("control int-int", 1), ("bool-int", True)):
    right = pd.DataFrame({"k": [rkey] * n, "b": range(n)})
    tracemalloc.start(); t = time.perf_counter()
    try:
        r = apply_join(left, right, op, limits=TransformLimits(max_rows=1000)); out = f"OK rows={len(r.frame)}"
    except Exception as e:
        out = f"{type(e).__name__} limit_name={getattr(e,'limit_name',None)} configured={getattr(e,'configured_limit',None)} observed={getattr(e,'observed_value',None)} | {str(e)[:70]}"
    peak = tracemalloc.get_traced_memory()[1] / 1e6; tracemalloc.stop()
    print(f"{label}: expected rows n*n={n*n}, max_rows=1000 -> {out}; peak_traced_MB={peak:.1f} secs={time.perf_counter()-t:.2f}")
