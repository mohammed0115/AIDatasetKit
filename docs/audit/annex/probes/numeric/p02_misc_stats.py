import numpy as np, pandas as pd
from fractions import Fraction
from scipy import stats
from aidatasetkit.statistics import *
from aidatasetkit.statistics.association import categorical_association
big=1e9+np.array([0.1,0.2,0.3,0.4,0.5])
fr=[Fraction(v) for v in big]; m=sum(fr)/5; exact=sum((f-m)**2 for f in fr)/4
print("bigoffset var lib",StatisticsEngine(big).variance(),"exact-of-stored",float(exact))
# Near-constant float noise in z-scores
noisy=np.array([0.3, 0.1+0.2, 0.3, 0.1+0.2])
print("noisy ptp", np.ptp(noisy))
try: print("zscores noisy", StatisticsEngine(noisy).z_scores())
except Exception as e: print("zscores raised", type(e).__name__)
from sklearn.preprocessing import StandardScaler
print("sklearn StandardScaler", StandardScaler().fit_transform(noisy.reshape(-1,1)).ravel())
# chi-square small expected cells: observed >=5 but expected <5?
df=pd.DataFrame({"r":["a"]*96+["b"]*6,"c":["x"]*90+["y"]*6+["x"]*1+["y"]*5})
tab=pd.crosstab(df.r,df.c).to_numpy(); print("tab",tab.tolist(),"expected",stats.chi2_contingency(tab)[3].round(2).tolist())
res=categorical_association(df,"r","c"); print("limitations",res.limitations)
# NaN rows dropped in crosstab - reported?
df3=pd.DataFrame({"r":["a","a","b","b",None,None],"c":["x","y","x","y","x","x"]})
res3=categorical_association(df3,"r","c"); print("n used", sum(map(sum,res3.contingency)), "of 6; limitations", res3.limitations, res3.to_dict().keys())
# multivariate pairwise n
mdf=pd.DataFrame({"a":[1,2,3,4,5,6,np.nan,np.nan],"b":[2,1,4,3,6,5,7,8],"c":[np.nan,np.nan,1,2,3,4,5,6]})
ms=multivariate_summary(mdf); print("mv", ms.correlation_matrix, ms.n_rows_used, ms.limitations)
# describe of near-constant
print(StatisticsEngine([5.0]).describe())
