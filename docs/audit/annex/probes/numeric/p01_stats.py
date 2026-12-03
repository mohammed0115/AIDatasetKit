import numpy as np, pandas as pd, scipy, sklearn, warnings
from scipy import stats
import aidatasetkit as K
from aidatasetkit.statistics import *
from aidatasetkit.statistics.association import cramers_v, chi_square_independence
print("versions numpy",np.__version__,"pandas",pd.__version__,"scipy",scipy.__version__,"sklearn",sklearn.__version__)
rng=np.random.default_rng(0)
x=rng.normal(10,3,57); y=0.4*x+rng.normal(0,2,57)
e=StatisticsEngine(x)
print("var ddof1", e.variance(), np.var(x,ddof=1))
print("var ddof0", e.variance(0), np.var(x))
print("std", e.std(), stats.tstd(x))
print("pct", e.percentile([10,33.3,90]), np.percentile(x,[10,33.3,90],method="linear"))
print("quartiles", e.quartiles(), pd.Series(x).quantile([.25,.5,.75]).tolist())
print("skew", e.skewness(), pd.Series(x).skew(), stats.skew(x,bias=False))
print("kurt", e.kurtosis(), pd.Series(x).kurt(), stats.kurtosis(x,bias=False))
print("gmean", StatisticsEngine(np.abs(x)).geometric_mean(), stats.gmean(np.abs(x)))
# large offset stability
big=1e9+np.array([0.1,0.2,0.3,0.4,0.5])
eb=StatisticsEngine(big)
print("bigoffset var", eb.variance(), "ref", np.var(np.array([0.1,0.2,0.3,0.4,0.5]),ddof=1))
f32=np.array([1e4+0.1,1e4+0.2,1e4+0.3],dtype=np.float32)
print("float32 var", StatisticsEngine(f32).variance(), np.var(f32.astype(np.float64),ddof=1))
# Correlation
for m,ref in [("pearson",stats.pearsonr(x,y).statistic),("spearman",stats.spearmanr(x,y).statistic),("kendall",stats.kendalltau(x,y).statistic)]:
    print(m, correlation(x,y,method=m), ref)
print("cov", covariance(x,y), np.cov(x,y,ddof=1)[0,1])
print("corr bigoffset", correlation(1e9+np.arange(10.0), 1e9+np.arange(10.0)**2), stats.pearsonr(np.arange(10.0),np.arange(10.0)**2).statistic)
# t-tests
a=rng.normal(0,1,12); b=rng.normal(0.8,3,30)
r=ttest_independent(a,b); print("welch", r.statistic,r.p_value, stats.ttest_ind(a,b,equal_var=False))
r=ttest_independent(a,b,equal_var=True); print("student", r.statistic,r.p_value, stats.ttest_ind(a,b))
# hand Welch
va,vb=a.var(ddof=1)/len(a), b.var(ddof=1)/len(b); t=(a.mean()-b.mean())/np.sqrt(va+vb); df=(va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1)); print("hand welch", t, 2*stats.t.sf(abs(t),df))
# degenerate t-test
r=ttest_independent([1,1,1],[2,2,2]); print("ttest constant", r.status, r.statistic, r.p_value)
r=ttest_independent([1,1,1],[1,1,1]); print("ttest identical constant", r.status, r.statistic, r.p_value)
# MWU
a=[1,2,2,3,3,3,4]; b=[2,3,4,4,5,5,6,7]
r=mann_whitney_u(a,b); print("mwu ties", r.statistic, r.p_value, stats.mannwhitneyu(a,b), r.assumptions, r.limitations)
r=mann_whitney_u([1,2,3],[4,5,6]); print("mwu small exact", r.statistic,r.p_value, stats.mannwhitneyu([1,2,3],[4,5,6],method="exact"))
r=mann_whitney_u([5,5,5],[5,5,5]); print("mwu all tied", r.status, r.statistic, r.p_value)
# Cramer's V 2x2
df=pd.DataFrame({"r":["a"]*30+["b"]*30,"c":["x"]*20+["y"]*10+["x"]*12+["y"]*18})
res=categorical_association(df,"r","c")
tab=pd.crosstab(df.r,df.c).to_numpy()
chi_unc=stats.chi2_contingency(tab,correction=False)[0]
print("2x2 chi2 lib",res.chi2,"yates",stats.chi2_contingency(tab)[0],"uncorrected",chi_unc)
print("cramersV lib",res.cramers_v,"scipy association",stats.contingency.association(tab,method="cramer"),"hand",np.sqrt(chi_unc/(tab.sum()*1)))
# perfect association 2x2
df2=pd.DataFrame({"r":["a"]*5+["b"]*5,"c":["x"]*5+["y"]*5})
res2=categorical_association(df2,"r","c"); tab2=pd.crosstab(df2.r,df2.c).to_numpy()
print("perfect assoc V lib",res2.cramers_v,"scipy",stats.contingency.association(tab2,method="cramer"))
print("limitations", res.limitations)
# multivariate
mdf=pd.DataFrame({"a":x,"b":y,"c":x*2+1e-3*rng.normal(size=57),"k":np.full(57,5.0)})
ms=multivariate_summary(mdf)
print("mv matrix", ms.correlation_matrix)
print("mv vif", ms.vif, "limits",ms.limitations)
# reference VIF via sklearn
from sklearn.linear_model import LinearRegression
for col in ["a","b","c"]:
    X=mdf[["a","b","c"]].drop(columns=[col]); r2=LinearRegression().fit(X,mdf[col]).score(X,mdf[col]); print("ref vif",col,1/(1-r2))
