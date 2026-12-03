# SEC-015 / PERF-004: cooperative deadlines; C26 chunked temp dir mode + cleanup on timeout and on error.
import sys, os, time, glob, tempfile, stat, threading
sys.path.insert(0, os.getcwd())
from common import *
from pathlib import Path
import numpy as np, pandas as pd
from aidatasetkit.core.timeout import operation_deadline, check_deadline
from aidatasetkit.core.timeout import OperationTimeoutError
from aidatasetkit.transform import apply_transform, sort_rows_operation
from aidatasetkit.profiling.chunked import profile_delimited_chunks
from aidatasetkit.ingestion.loader import load_table
F=Path(os.getcwd())/'_fixtures'
def timed(name, fn, budget):
    t=time.monotonic()
    try: fn(); out='COMPLETED'
    except OperationTimeoutError as e: out='OperationTimeoutError'
    except Exception as e: out=type(e).__name__+': '+str(e)[:100]
    el=time.monotonic()-t
    print(f'{name}: budget={budget}s wall={el:.3f}s overrun={el-budget:.3f}s -> {out}', flush=True)
rng=np.random.default_rng(0)
big=pd.DataFrame({'a':rng.random(600_000),'b':rng.random(600_000).astype(str)})
timed('apply_transform(sort 600k str rows), timeout_seconds=0.01', lambda: apply_transform(big, sort_rows_operation(('b',)), timeout_seconds=0.01), 0.01)
p=F/'big.csv'; big.to_csv(p, index=False)
def ld():
    with operation_deadline(0.01): load_table(p)
timed('load_table inside operation_deadline(0.01)', ld, 0.01)
tmp=tempfile.gettempdir()
before=set(glob.glob(os.path.join(tmp,'aidatasetkit-chunked-*')))
seen_modes=[]
stop=False
def watch():
    while not stop:
        for d in glob.glob(os.path.join(tmp,'aidatasetkit-chunked-*')):
            if d not in before:
                try: seen_modes.append(oct(stat.S_IMODE(os.stat(d).st_mode)))
                except FileNotFoundError: pass
w=threading.Thread(target=watch); w.start()
def ch():
    with operation_deadline(0.05): profile_delimited_chunks(p, chunk_rows=50_000)
timed('profile_delimited_chunks deadline 0.05', ch, 0.05)
stop=True; w.join()
after=set(glob.glob(os.path.join(tmp,'aidatasetkit-chunked-*')))
print('chunked temp dir modes observed while running:', sorted(set(seen_modes)), '| leftover after timeout:', sorted(after-before))
# completed run cleans up too
profile_delimited_chunks(p, chunk_rows=200_000)
print('leftover after a completed run:', sorted(set(glob.glob(os.path.join(tmp,'aidatasetkit-chunked-*')))-before))
from concurrent.futures import ThreadPoolExecutor
def threaded():
    with operation_deadline(0.01):
        time.sleep(0.05)
        with ThreadPoolExecutor(1) as ex: ex.submit(check_deadline).result()
timed('check_deadline in a pool thread after expiry', threaded, 0.01)
p.unlink()
