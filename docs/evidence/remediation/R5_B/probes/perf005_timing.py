# PERF-005 timing: old (7fdb45f multivalue.py copy, argv[1]) vs new, 5+5 runs each, t13 workload; plus pandas explode/groupby oracle. Indicative (shared machine).
import sys, time, statistics, importlib.util, numpy as np, pandas as pd
sp=importlib.util.spec_from_file_location("mv_old", sys.argv[1]); old=importlib.util.module_from_spec(sp); sys.modules["mv_old"]=old; sp.loader.exec_module(old)
from aidatasetkit.transform import multivalue as new
rng=np.random.default_rng(1); skills=np.array(['py','sql','ml','bi','r','go'])
for n in (20_000, 200_000):
    cells=[','.join(rng.choice(skills, size=3, replace=False)) for _ in range(n)]
    d=pd.DataFrame({'s':cells,'g':rng.choice(['a','b','c'],size=n)})
    out={}
    for name,mod in (('old',old),('new',new),('old2',old),('new2',new)):
        ts=[]
        for _ in range(5):
            t0=time.perf_counter(); r=mod.multi_value_frequencies(d,'s',by='g'); ts.append(time.perf_counter()-t0)
        out.setdefault(name[:3],[]).extend(ts)
    ts=[]
    for _ in range(5):
        t0=time.perf_counter(); e=d.assign(v=d['s'].str.split(',')).explode('v'); o=e.groupby(['g','v']).size(); ts.append(time.perf_counter()-t0)
    mo,mn,mp=statistics.median(out['old']),statistics.median(out['new']),statistics.median(ts)
    print(f"pandas {pd.__version__} n={n}: old median {mo:.3f}s new median {mn:.3f}s speedup {mo/mn:.2f}x; oracle {mp:.3f}s; new/oracle {mn/mp:.1f}x (old/oracle {mo/mp:.1f}x)")
