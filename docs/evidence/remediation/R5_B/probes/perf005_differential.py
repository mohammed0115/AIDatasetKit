# PERF-005 differential: old (7fdb45f multivalue.py copy, argv[1]) vs new on N random frames x 7 policies; compares to_dict, table values/types/dtypes, records, split frame, summary, errors.
import sys, importlib.util, random, math
import numpy as np, pandas as pd
sp=importlib.util.spec_from_file_location("mv_old", sys.argv[1]); old=importlib.util.module_from_spec(sp); sys.modules["mv_old"]=old; sp.loader.exec_module(old)
from aidatasetkit.transform import multivalue as new
class S(str): pass
rng=random.Random(7)
atoms=['a','A','b',' b ','é','é','ﬁ','', ' ', 'Py','py','x;y', S('a'), S(' z')]
groups=['g1','g2',1,1.0,True,None,float('nan'),pd.NA,'1',0,False]
def cell():
    r=rng.random()
    if r<0.01: return 5
    if r<0.015: return [1]
    if r<0.08: return None
    if r<0.12: return float('nan')
    if r<0.2: return [rng.choice(atoms+[None]) for _ in range(rng.randint(0,4))]
    return rng.choice([',',';',', ']).join(rng.choice(atoms) for _ in range(rng.randint(0,5)))
def res(mod, f, kw):
    try:
        r=mod.multi_value_frequencies(f,'s',**kw)
    except Exception as e:
        return ('ERR', type(e).__name__, str(e))
    t=r.table
    return (r.to_dict(), [(c,str(t[c].dtype)) for c in t.columns], [[(type(v).__name__, repr(v)) for v in row] for row in t.itertuples(index=False)], r.to_records().__repr__(),
            [(c,str(r.split.values[c].dtype)) for c in r.split.values.columns],
            [[(type(v).__name__, repr(v)) for v in row] for row in r.split.values.itertuples(index=False)], r.split.summary())
n_cases=0
for trial in range(int(sys.argv[2])):
    n=rng.randint(0,40)
    cells=[cell() for _ in range(n)]
    f=pd.DataFrame({'s':pd.Series(cells,dtype=object),'g':pd.Series([rng.choice(groups) for _ in range(n)],dtype=object)})
    if trial%5==0 and n: f['s']=f['s'].map(lambda c: c if isinstance(c,str) else None).astype('str' if pd.__version__>='3' else object)
    for kw in ({}, {'by':'g'}, {'by':'g','top':2},
               {'by':'g','policy':old.MultiValuePolicy(delimiters=(',',';'),casefold=True,unicode_form='NFKC')},
               {'policy':old.MultiValuePolicy(delimiters=(',',),strip=False,drop_empty=False,dedupe_within_row=False,unicode_form='none')},
               {'by':'g','policy':old.MultiValuePolicy(dedupe_within_row=False)}, {'by':'g','limits':'L'}):
        kw_new=dict(kw)
        if kw.get('limits')=='L': kw={**kw,'limits':old.MultiValueLimits(max_values_per_cell=3,max_total_values=30,max_cell_length=12)}; kw_new['limits']=new.MultiValueLimits(max_values_per_cell=3,max_total_values=30,max_cell_length=12)
        if 'policy' in kw:
            p=kw['policy']; kw_new['policy']=new.MultiValuePolicy(**p.to_dict()|{'delimiters':tuple(p.delimiters)})
        a=res(old,f,kw); b=res(new,f,kw_new)
        if repr(a)!=repr(b):
            print('MISMATCH', trial, kw); print(a); print(b); sys.exit(1)
        n_cases+=1
print('identical cases:', n_cases, 'pandas', pd.__version__)
