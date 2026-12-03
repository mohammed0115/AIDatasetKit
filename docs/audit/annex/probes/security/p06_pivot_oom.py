import sys, time, resource
sys.path.insert(0, sys.argv[1])
import numpy as np, pandas as pd
from aidatasetkit.transform import apply_transform
from aidatasetkit.transform.reshape import pivot_operation
n = int(sys.argv[2])
P = pd.DataFrame({"a": np.arange(n), "b": np.arange(n), "c": ["x"]*n, "v": np.ones(n)})
t=time.time()
try:
    r = apply_transform(P, pivot_operation(index=("a","b"), columns="c", values="v"), timeout_seconds=1.0)
    print("OK", r.frame.shape)
except BaseException as e: print(type(e).__name__, str(e)[:200])
print("input rows", n, "elapsed %.1fs peak_rss_MB=%d" % (time.time()-t, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024))
