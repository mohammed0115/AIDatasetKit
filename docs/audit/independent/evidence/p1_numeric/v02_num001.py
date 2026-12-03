import numpy as np, pandas as pd
from scipy import stats
from scipy.stats.contingency import association
from aidatasetkit.statistics import categorical_association
for name,tab in {"perfect2x2":[[5,0],[0,5]],"20_10_12_18":[[20,10],[12,18]],"2x3":[[10,5,3],[4,9,12]],"4x5":np.arange(1,21).reshape(4,5)**1.3}.items():
    tab=np.array(tab,float)
    rows=[];cols=[]
    # build frame from integer-rounded table
    t=np.rint(tab).astype(int)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            rows+= [f"r{i}"]*t[i,j]; cols+=[f"c{j}"]*t[i,j]
    r=categorical_association(pd.DataFrame({"r":rows,"c":cols}),"r","c")
    ref=association(t,method="cramer",correction=False)
    c0=stats.chi2_contingency(t,correction=False); c1=stats.chi2_contingency(t,correction=True)
    print(name,"lib V=%.6f scipy_V=%.6f | lib chi2=%.5f (uncorr %.5f yates %.5f) lib p=%.5f uncorr p=%.5f"%(r.cramers_v,ref,r.chi2 if hasattr(r,'chi2') else float('nan'),c0[0],c1[0],getattr(r,'p_value',float('nan')),c0[1]))
print("assumptions:",r.assumptions); print("limitations:",r.limitations)
r=categorical_association(pd.DataFrame({"r":["a"]*5+["b"]*5,"c":["x"]*5+["y"]*5}),"r","c")
print(r)
