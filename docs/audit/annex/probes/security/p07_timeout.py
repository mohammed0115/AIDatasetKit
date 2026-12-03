import sys, time, os, glob, tempfile
sys.path.insert(0, sys.argv[1]); FX = sys.argv[2]
import numpy as np, pandas as pd
from aidatasetkit.core.timeout import operation_deadline, check_deadline, OperationTimeoutError
from aidatasetkit.transform import apply_transform, sort_rows_operation
from aidatasetkit.profiling.chunked import profile_delimited_chunks
from aidatasetkit.ingestion import load_table
from pathlib import Path
def timed(name, fn, budget):
    t=time.monotonic()
    try: fn(); out="COMPLETED"
    except OperationTimeoutError as e: out="OperationTimeoutError observed=%.3fs" % (e.observed_value or -1)
    except Exception as e: out=type(e).__name__+": "+str(e)[:120]
    el=time.monotonic()-t
    print(f"{name}: budget={budget}s wall={el:.3f}s overrun={el-budget:.3f}s -> {out}")
rng = np.random.default_rng(0)
big = pd.DataFrame({"a": rng.random(999_000), "b": rng.random(999_000).astype(str)})
# 1 single native step: sort of ~1M rows of strings; deadline 0.01 s
timed("apply_transform(sort 1M str rows)", lambda: apply_transform(big, sort_rows_operation(("b",)), timeout_seconds=0.01), 0.01)
# 2 a library call with no safe points inside deadline context: load_table
p = Path(FX)/"big.csv"
if not p.exists(): big.to_csv(p, index=False)
def load_in_deadline():
    with operation_deadline(0.01):
        load_table(p)
timed("load_table inside operation_deadline(0.01)", load_in_deadline, 0.01)
# 3 chunked profiling: expires between chunks; temp dir removed?
before = set(glob.glob(os.path.join(tempfile.gettempdir(), "aidatasetkit-chunked-*")))
def chunked():
    with operation_deadline(0.05):
        profile_delimited_chunks(p, chunk_rows=50_000)
timed("profile_delimited_chunks deadline 0.05", chunked, 0.05)
after = set(glob.glob(os.path.join(tempfile.gettempdir(), "aidatasetkit-chunked-*")))
print("leftover chunked temp dirs after timeout:", sorted(after - before))
# 4 thread: deadline not propagated into ThreadPoolExecutor
from concurrent.futures import ThreadPoolExecutor
def threaded():
    with operation_deadline(0.01):
        time.sleep(0.05)
        with ThreadPoolExecutor(1) as ex:
            ex.submit(check_deadline).result()
timed("check_deadline in worker thread after expiry", threaded, 0.01)
from aidatasetkit.profiling.profiler import DataProfiler
wide = pd.DataFrame({"only": rng.random(999_000).astype(str)})
timed("DataProfiler.profile one 1M-row text column, deadline 0.01", lambda: (lambda: [None for _ in [0]])() or _prof(), 0.01) if False else None
def _prof():
    with operation_deadline(0.01):
        DataProfiler().profile(wide)
timed("DataProfiler.profile single 1M-row text column, deadline 0.01", _prof, 0.01)
