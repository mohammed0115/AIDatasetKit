# SEC-006: process-global csv.field_size_limit mutated by load_table; concurrent loads.
import sys, os, threading, time, csv
sys.path.insert(0, os.getcwd())
from common import *
from pathlib import Path
from aidatasetkit.ingestion.loader import load_table
from aidatasetkit.ingestion.types import IngestionLimits
from aidatasetkit.core.exceptions import FieldLengthLimitError
F=Path(os.getcwd())/'_fixtures'
big=F/'bigfield.csv'; big.write_text('a,b\n'+''.join(f'r{i},{i}\n' for i in range(20000))+'Z'*200_000+',1\n')
small=F/'small.csv'; small.write_text('a,b\n'+''.join(f'{i},{i}\n' for i in range(3000)))
lim=IngestionLimits(max_field_length=1000)
print('csv.field_size_limit() before any load:', csv.field_size_limit())
attempt('single-thread big field (200000 > 1000)', lambda: load_table(big, limits=lim).frame.shape)
print('csv.field_size_limit() after load:', csv.field_size_limit())
# (a) observe the global from another thread while a load runs
seen=set(); stop=False
def watch():
    while not stop: seen.add(csv.field_size_limit())
w=threading.Thread(target=watch); w.start()
for _ in range(20): load_table(small)
stop=True; w.join()
print('values of the process-global limit observed by another thread during loads:', sorted(seen))
# (b) concurrent: two noise threads loading a small file with default limits, main loads the oversize file
stop=False; errs=[]
def noise():
    while not stop:
        try: load_table(small)
        except Exception as e: errs.append(type(e).__name__)
ts=[threading.Thread(target=noise) for _ in range(2)]; [t.start() for t in ts]
ok=refused=other=0; end=time.time()+15
while time.time()<end:
    try: load_table(big, limits=lim); ok+=1
    except FieldLengthLimitError: refused+=1
    except Exception as e: other+=1
stop=True; [t.join() for t in ts]
print(f'concurrent 15s: oversize field ACCEPTED {ok}, refused {refused}, other {other}; noise-thread errors {len(errs)} {sorted(set(errs))}')
# (c) reverse interleaving: a valid 5000-char field (limit default 1M) while another thread validates with max_field_length=10
mid=F/'mid.csv'; mid.write_text('a,b\n'+''.join(f'r{i},{i}\n' for i in range(20000))+'Y'*5000+',1\n')
tiny=F/'tiny.csv'; tiny.write_text('a,b\n'+''.join(f'{i},{i}\n' for i in range(3000)))
stop=False
def strict():
    while not stop:
        try: load_table(tiny, limits=IngestionLimits(max_field_length=10))
        except Exception: pass
ts=[threading.Thread(target=strict) for _ in range(2)]; [t.start() for t in ts]
ok=wrong=0; end=time.time()+10
while time.time()<end:
    try: load_table(mid); ok+=1
    except FieldLengthLimitError: wrong+=1
    except Exception as e: print('other', type(e).__name__, str(e)[:80]); break
stop=True; [t.join() for t in ts]
print(f'reverse: valid 5000-char field under default limit: loaded {ok}, WRONGLY refused {wrong}')
print('csv.field_size_limit() at end:', csv.field_size_limit())
for p in (big,small,mid,tiny): p.unlink()
