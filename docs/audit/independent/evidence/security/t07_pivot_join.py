# SEC-003 (pivot multi-index Cartesian), C13 join explosion guard (positive check), C15 multivalue limits.
import sys, os
sys.path.insert(0, os.getcwd())
from common import *
import numpy as np, pandas as pd
from aidatasetkit.transform import apply_transform, apply_join, join_tables_operation, pivot_operation
print('pandas', pd.__version__)
# oracle: what pandas pivot_table does with dropna=False on two index levels (independent of the library)
small=pd.DataFrame({'a':[0,1,2],'b':[0,1,2],'c':['x']*3,'v':[1.0]*3})
o=pd.pivot_table(small,index=['a','b'],columns='c',values='v',aggfunc='sum',dropna=False)
o2=pd.pivot_table(small,index=['a','b'],columns='c',values='v',aggfunc='sum',dropna=True)
print('oracle n=3: observed (a,b) combos =', len(small.drop_duplicates(['a','b'])), '| pandas dropna=False rows =', len(o), '| dropna=True rows =', len(o2))
def piv(n, **kw):
    P=pd.DataFrame({'a':np.arange(n),'b':np.arange(n),'c':['x']*n,'v':np.ones(n)})
    r=apply_transform(P, pivot_operation(index=('a','b'),columns='c',values='v'), **kw)
    f=r.frame; return f.shape, int(f['x'].isna().sum())
attempt('pivot n=3 (library)', lambda: piv(3))
attempt('pivot n=900 (observed 900 combos; 810,000 output rows?)', lambda: piv(900))
attempt('pivot n=3000 default TransformLimits', lambda: piv(3000))
attempt('pivot n=12000 timeout_seconds=1.0 under ulimit 2GB', lambda: piv(12000, timeout_seconds=1.0))
# single-column index: projection is correct
P=pd.DataFrame({'a':np.arange(5000),'c':['x']*5000,'v':np.ones(5000)})
attempt('pivot single index n=5000', lambda: apply_transform(P, pivot_operation(index=('a',),columns='c',values='v')).frame.shape)
print('== join explosion guard (positive) ==')
L=pd.DataFrame({'k':[1]*5000,'a':range(5000)}); R=pd.DataFrame({'k':[1]*5000,'b':range(5000)})
attempt('join 5000x5000 same key (25M projected)', lambda: apply_join(L,R,join_tables_operation(left_on=['k'],right_on=['k'])).frame.shape)
L3=pd.DataFrame({'k':pd.Series([1,1.0,True]*1000,dtype=object),'a':range(3000)}); R3=pd.DataFrame({'k':pd.Series([1,1.0,True]*1000,dtype=object),'b':range(3000)})
attempt('join mixed object keys 1/1.0/True x3000', lambda: apply_join(L3,R3,join_tables_operation(left_on=['k'],right_on=['k'])).frame.shape)
Lf=pd.DataFrame({'k':[1.0]*2000,'a':range(2000)}); Ri=pd.DataFrame({'k':[1]*2000,'b':range(2000)})
attempt('join float 1.0 vs int 1 keys 2000x2000 (4M projected)', lambda: apply_join(Lf,Ri,join_tables_operation(left_on=['k'],right_on=['k'])).frame.shape)
Ln=pd.DataFrame({'k':[np.nan]*2000,'a':range(2000)}); Rn=pd.DataFrame({'k':[np.nan]*2000,'b':range(2000)})
attempt('join NaN keys 2000x2000 (pandas matches NaN to NaN)', lambda: apply_join(Ln,Rn,join_tables_operation(left_on=['k'],right_on=['k'])).frame.shape)
print('== multivalue limits (C15, ASSUMED in internal review) ==')
from aidatasetkit.transform import multivalue as mv
import inspect
print('multivalue public:', [n for n in dir(mv) if not n.startswith('_')][:30])
