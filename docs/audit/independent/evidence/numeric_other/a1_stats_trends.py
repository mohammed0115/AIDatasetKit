"""Part A probes: NUM-010,011,012,013,014,015 (own fixtures, scipy/numpy/hand references)."""
import sys, math, warnings
sys.path.insert(0, "/home/mohammed/AIDatasetKit-review")
import numpy as np, pandas as pd
from scipy import stats
import aidatasetkit
from aidatasetkit import trends as T
from aidatasetkit.statistics import comparison as C
from aidatasetkit.statistics.multivariate import multivariate_summary
from aidatasetkit.trends.signals import temporal_anomaly_candidates
from aidatasetkit.trends.aggregate import aggregate_by_period
import inspect
print("aidatasetkit file:", aidatasetkit.__file__)
print("== NUM-010 percentage_change/absolute_change with inf")
for b, c in [(float("inf"), 5.0), (float("inf"), float("inf")), (5.0, float("inf")), (float("nan"), 5.0), (-math.inf, math.inf)]:
    r = T.percentage_change(b, c); a = T.absolute_change(b, c)
    print((b, c), "pct:", r.percentage_change, r.percentage_status, "| abs:", a.absolute_change, a.absolute_status)
print("fields:", [f for f in T.percentage_change(1,2).__dataclass_fields__])
print("== NUM-011 t-test / MWU degenerate")
for name, f, a, b in [("t const diff", C.ttest_independent, [1,1,1],[2,2,2]), ("t const same", C.ttest_independent, [1,1,1],[1,1,1]), ("mwu all tied", C.mann_whitney_u, [5,5,5],[5,5,5])]:
    r = f(a, b); print(name, r.status, r.statistic, r.p_value, r.limitations)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    print("scipy ttest const diff:", stats.ttest_ind([1,1,1],[2,2,2], equal_var=False))
    print("scipy ttest const same:", stats.ttest_ind([1,1,1],[1,1,1], equal_var=False))
    try: print("scipy mwu tied:", stats.mannwhitneyu([5,5,5],[5,5,5]))
    except Exception as e: print("scipy mwu tied raises", e)
# non-degenerate
a=[1.1,2.3,3.1,4.8,5.2,6.9]; b=[2.2,3.9,4.1,7.7,8.1,9.3,10.2]
r=C.ttest_independent(a,b); s=stats.ttest_ind(a,b,equal_var=False); print("welch", r.statistic, r.p_value, s.statistic, s.pvalue)
r=C.mann_whitney_u(a,b); s=stats.mannwhitneyu(a,b); print("mwu", r.statistic, r.p_value, s.statistic, s.pvalue)
print("== NUM-012 anomaly bound")
for n in [8,9,10,11,12]:
    vals=[0.0]*(n-1)+[1000.0]
    df=pd.DataFrame({"t":pd.date_range("2024-01-01",periods=n,freq="MS"),"v":vals})
    sig=inspect.signature(temporal_anomaly_candidates)
    r=temporal_anomaly_candidates(df,value_column="v",order_by="t")
    x=np.array(vals); z=(x-x.mean())/x.std(ddof=1)
    print(n,"cands",int(r.frame["is_anomaly_candidate"].sum()),"max|z| scipy",round(np.abs(stats.zscore(x,ddof=1)).max(),4),"bound",round((n-1)/math.sqrt(n),4),"warn",r.warnings,"statuses",sorted(set(r.frame["anomaly_status"])))
print("sig", sig)
print("== NUM-013 weekly anchors")
d=pd.DataFrame({"t":pd.to_datetime(["2024-01-01","2024-01-02","2024-01-07","2024-01-08"]),"v":[1,2,0,0.5]})
d["v"]=[1,2,0,5]
for anchor in ["MON","SUN"]:
    r=aggregate_by_period(d,time_column="t",frequency="week",aggregations=[{"column":"v","fn":"sum","name":"s"}],week_anchor=anchor)
    print(anchor, r.frame[["period","s"]].to_dict("records"))
print("isocalendar weeks:", [tuple(x.isocalendar())[:2] for x in d.t.dt.date])
print("pandas Period W-MON:", [str(pd.Period(x,'W-MON')) for x in d.t], "W-SUN:", [str(pd.Period(x,'W-SUN')) for x in d.t])
import aidatasetkit.trends.types as ty
print(ty.PeriodSpec.__doc__)
print("== NUM-014 VIF constant col")
rng=np.random.default_rng(0)
x=rng.normal(size=50); df=pd.DataFrame({"a":x,"b":x*0.5+rng.normal(size=50)*0.3,"k":5.0})
r=multivariate_summary(df)
print("fields",r.__dataclass_fields__.keys()); print("vif",getattr(r,"vif",None)); print("limit",getattr(r,"limitations",None))
from sklearn.linear_model import LinearRegression
for col in ["a","b"]:
    oth=df.drop(columns=[col,"k"]); m=LinearRegression().fit(oth,df[col]); r2=m.score(oth,df[col]); print("sklearn VIF",col,1/(1-r2))
print("== NUM-015 near-constant z-score")
col=np.array([0.3,0.1+0.2,0.3,0.1+0.2])
print("ptp",np.ptp(col),"std",col.std(ddof=1))
from sklearn.preprocessing import StandardScaler
print("sklearn",StandardScaler().fit_transform(col.reshape(-1,1)).ravel())
print("scipy zscore",stats.zscore(col,ddof=1))
from aidatasetkit.statistics.engine import StatisticsEngine
try:
    zz=StatisticsEngine(col).z_scores(ddof=1); print("lib z_scores", zz)
except Exception as ex: print("lib z_scores raises", type(ex).__name__, ex)
from aidatasetkit.transform.scaling import fit_table_scaler
print(inspect.signature(fit_table_scaler))
df2=pd.DataFrame({"x":col})
try:
    sc=fit_table_scaler(df2,["x"],method="standard"); print("fit_table_scaler", sc.transform(df2)["x"].tolist())
except Exception as ex: print("fit_table_scaler raises", type(ex).__name__, ex)
