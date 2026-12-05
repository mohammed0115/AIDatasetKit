"""NEW-R7-002 timing: load_table on a 600k-row CSV of full-precision floats (the t12 probe file),
3 runs, against pandas.read_csv. usage: fu_load_timing.py CSV_PATH (created if missing). Indicative only:
shared 4-core laptop; compare trees on the same machine in the same minute."""
import sys, time, numpy as np, pandas as pd, pathlib
p = pathlib.Path(sys.argv[1])
if not p.exists():
    rng = np.random.default_rng(0)
    pd.DataFrame({'a': rng.random(600_000), 'b': rng.random(600_000).astype(str)}).to_csv(p, index=False)
from aidatasetkit.ingestion.loader import load_table
import aidatasetkit
ts = []
for _ in range(3):
    t = time.perf_counter(); r = load_table(p); ts.append(time.perf_counter() - t)
t = time.perf_counter(); pd.read_csv(p); tp = time.perf_counter() - t
print(aidatasetkit.__file__, "load_table runs", [round(x, 2) for x in ts], "pandas.read_csv", round(tp, 2), r.frame.shape)
