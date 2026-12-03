import sys, time, resource
sys.path.insert(0, sys.argv[1])
import numpy as np, pandas as pd
from aidatasetkit.transform import apply_join, join_tables_operation, apply_transform
from aidatasetkit.transform.reshape import pivot_operation
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024
def run(name, fn):
    t=time.time()
    try:
        r = fn(); print(name, "OK rows=", len(r.frame), "cols=", r.frame.shape[1])
    except Exception as e: print(name, type(e).__name__, str(e)[:200])
    print("   elapsed %.2fs peak_rss_MB=%d" % (time.time()-t, rss()))
L = pd.DataFrame({"k": [1]*5000, "a": range(5000)}); R = pd.DataFrame({"k": [1]*5000, "b": range(5000)})
run("join_cartesian_25M", lambda: apply_join(L, R, join_tables_operation(left_on=["k"], right_on=["k"])))
# estimator vs merge disagreement: int key vs float key, NaN keys under drop, object mixed
L2 = pd.DataFrame({"k": ["1"]*3000 + [1]*0, "a": range(3000)}); R2 = pd.DataFrame({"k": ["1"]*3000, "b": range(3000)})
run("join_obj_9M", lambda: apply_join(L2, R2, join_tables_operation(left_on=["k"], right_on=["k"])))
# mixed object types: groupby treats 1 and 1.0 and True equal?  merge too?
L3 = pd.DataFrame({"k": pd.Series([1, 1.0, True]*1000, dtype=object), "a": range(3000)})
R3 = pd.DataFrame({"k": pd.Series([1, 1.0, True]*1000, dtype=object), "b": range(3000)})
run("join_mixed_obj_types", lambda: apply_join(L3, R3, join_tables_operation(left_on=["k"], right_on=["k"])))
# pivot cartesian via dropna=False with multi-index
n = 3000
P = pd.DataFrame({"a": np.arange(n), "b": np.arange(n), "c": ["x"]*n, "v": np.ones(n)})
op = pivot_operation(index=("a","b"), columns="c", values="v")
run("pivot_multiindex_paired_3000", lambda: apply_transform(P, op))
