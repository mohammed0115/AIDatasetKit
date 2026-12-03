"""R1-C extra acceptance checks not covered by the frozen audit probes.

1. SEC-003 acceptance: n=15000 paired pivot completes with 15,000 rows, peak RSS < 300 MB.
2. NEW-TYPE-001: bool vs int 1500x1500 refused with ~0 traced allocation (no merge).
3. pandas Series.unstack(sort=False) mislabels categorical rows (why pivot uses sorted unstack).
Oracles: hand counts; pandas groupby on the raw rows.
Run: ulimit -v 1500000; PYTHONPATH=<worktree> timeout 120 python r1c_extra_acceptance.py
"""
import resource, time, tracemalloc
import numpy as np, pandas as pd
from aidatasetkit.transform import apply_transform, pivot_operation
from aidatasetkit.transform.join import apply_join, join_tables_operation
from aidatasetkit.transform.types import TransformLimits

def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

n = 15000
P = pd.DataFrame({"a": np.arange(n), "b": np.arange(n), "c": ["x"] * n, "v": np.ones(n)})
t = time.time()
out = apply_transform(P, pivot_operation(index=("a", "b"), columns="c", values="v")).frame
print(f"pivot n={n}: shape={out.shape} expected=({n}, 3) nan_cells={int(out['x'].isna().sum())} "
      f"secs={time.time()-t:.2f} peakRSS={rss_mb():.0f}MB (<300 required)")

m = 1500
L = pd.DataFrame({"k": [1] * m + [2], "a": range(m + 1)})
R = pd.DataFrame({"k": [True] * m, "b": range(m)})
tracemalloc.start()
try:
    apply_join(L, R, join_tables_operation(left_on=["k"], right_on=["k"]), limits=TransformLimits(max_rows=1000))
    res = "OK (unexpected)"
except Exception as e:
    res = f"{type(e).__name__}: {str(e)[:90]}"
peak = tracemalloc.get_traced_memory()[1] / 1e6
tracemalloc.stop()
print(f"join bool-int {m}x{m}: {res} | peak_traced_MB={peak:.2f}")

f = pd.DataFrame({"a": pd.Categorical(["p", "q", "p"], categories=["p", "q", "r"]),
                  "b": pd.Categorical([1, 2, 2], categories=[1, 2, 3]),
                  "c": ["x", "y", "y"], "v": [1.0, 2.0, 3.0]})
cells = f.groupby(["a", "b", "c"], sort=False, observed=True)["v"].sum()
oracle = {(r.a, r.b): r.v for r in f.itertuples()}
for sort in (False, True):
    t2 = cells.unstack("c", sort=sort)
    got = {k: float(t2.loc[k, "y"]) for k in [("q", 2), ("p", 2)]}
    print(f"pandas unstack(sort={sort}): (q,2)->{got[('q', 2)]} (p,2)->{got[('p', 2)]} | oracle (q,2)->{oracle[('q', 2)]} (p,2)->{oracle[('p', 2)]}")
out = apply_transform(f, pivot_operation(index=("a", "b"), columns="c", values="v")).frame
print("library pivot:", out.to_dict("records"))
