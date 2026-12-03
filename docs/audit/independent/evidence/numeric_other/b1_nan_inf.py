"""Part B: NaN / inf across statistics, trends, segmentation, scaling."""
import sys, math, json
sys.path.insert(0, "/home/mohammed/AIDatasetKit-review")
import numpy as np, pandas as pd
from scipy import stats
from aidatasetkit.statistics.engine import StatisticsEngine
from aidatasetkit.statistics.bivariate import correlation, covariance
from aidatasetkit.statistics import comparison as C
from aidatasetkit.trends.signals import detect_trend, seasonality_indicators, temporal_anomaly_candidates
from aidatasetkit.trends.rolling import rolling_metrics
from aidatasetkit.transform.scaling import fit_table_scaler
from aidatasetkit.segmentation import api as S
from aidatasetkit import trends as T
nan, inf = np.nan, np.inf
def tryit(label, f):
    try:
        r = f(); print(label, "->", r)
    except Exception as e: print(label, "-> RAISES", type(e).__name__, str(e)[:90])
print("== statistics engine")
for v,name in [([1,2,nan,4],"nan"),([1,2,inf,4],"inf"),([nan,nan],"allnan"),([],"empty"),([5.0],"single")]:
    tryit(f"mean raise {name}", lambda v=v: StatisticsEngine(np.array(v,float)).mean())
for v,name in [([1,2,nan,4],"nan"),([nan,nan],"allnan"),([],"empty"),([5.0],"single")]:
    tryit(f"omit mean/var/std {name}", lambda v=v: (StatisticsEngine(np.array(v,float),nan_policy="omit").mean(), StatisticsEngine(np.array(v,float),nan_policy="omit").variance(ddof=1)))
print("ref nanmean [1,2,nan,4]:", np.nanmean([1,2,nan,4]), "nanvar ddof1", np.nanvar([1,2,nan,4],ddof=1))
tryit("omit mean w/ inf allow_inf", lambda: StatisticsEngine(np.array([1,2,inf]),allow_inf=True).mean())
tryit("single var ddof=1", lambda: StatisticsEngine(np.array([5.0])).variance(ddof=1))
tryit("single var ddof=0", lambda: StatisticsEngine(np.array([5.0])).variance(ddof=0))
print("== correlation")
tryit("pearson nan raise", lambda: correlation([1,2,3,nan],[1,2,3,4]))
tryit("pearson nan omit", lambda: (correlation([1,2,3,nan],[1,2,3.5,4],nan_policy="omit"), stats.pearsonr([1,2,3],[1,2,3.5])[0]))
tryit("pearson inf", lambda: correlation([1,2,3,inf],[1,2,3,4]))
tryit("pearson const", lambda: correlation([1,1,1],[1,2,3]))
tryit("pearson n=1", lambda: correlation([1],[1]))
print("== t-test with nan/inf/n=1")
tryit("ttest nan", lambda: C.ttest_independent([1,2,nan,4],[2,3,4,5]))
tryit("ttest inf", lambda: C.ttest_independent([1,2,inf],[2,3,4]))
tryit("ttest n=1", lambda: C.ttest_independent([1],[2,3,4]))
print("== trends: detect_trend / rolling / seasonality")
df=pd.DataFrame({"t":pd.date_range("2024-01-01",periods=8,freq="MS"),"v":[1,2,nan,4,5,inf,7,8.0]})
r=detect_trend(df,value_column="v",order_by="t"); print("detect_trend w/ nan+inf", r.frame.to_dict("records"))
y=np.array([1,2,4,5,7,8.0]); print(" ref slope after dropping nan/inf (index re-compressed)", np.polyfit(np.arange(6),y,1)[0], " ref slope on true positions", np.polyfit([0,1,3,4,6,7],y,1)[0])
df2=pd.DataFrame({"t":pd.date_range("2024-01-01",periods=5,freq="MS"),"v":[1,inf,3,4,5.0]})
r=rolling_metrics(df2,value_column="v",window=2,metrics=("mean","sum"),order_by="t",min_periods=1); print("rolling w/ inf:", r.frame[[c for c in r.frame.columns if c!='t']].to_dict("records"))
print("== percentage change nan / None / inf mix")
for b,c in [(None,1),(nan,nan),(0,0),(0.0,5),(-100,-50),(100,inf),(1e308,-1e308)]:
    x=T.percentage_change(b,c); print((b,c),x.percentage_change,x.percentage_status,x.absolute_change,x.absolute_status)
print("== segmentation with nan/inf")
tryit("percentile_ranks nan", lambda: S.percentile_ranks([1,nan,3]))
tryit("percentile_ranks inf", lambda: S.percentile_ranks([1,inf,3]))
tryit("scale_frame signature", lambda: __import__('inspect').signature(S.scale_frame))
print("== scaling nan/inf")
f=pd.DataFrame({"x":[1,2,3,nan,inf]})
for inf_pol in ("error","ignore","propagate"):
    tryit(f"fit_table_scaler infinite={inf_pol}", lambda p=inf_pol: fit_table_scaler(f,["x"],method="standard",infinite=p).stats)
f=pd.DataFrame({"x":[1,2,3,nan]})
sc=fit_table_scaler(f,["x"],method="standard"); print("nan kept:", sc.transform(f)["x"].tolist(), "ref", ((np.array([1,2,3.])-2)/np.std([1,2,3.])).tolist())
tryit("single-row scaling", lambda: fit_table_scaler(pd.DataFrame({"x":[5.0]}),["x"],method="standard"))
tryit("minmax const", lambda: fit_table_scaler(pd.DataFrame({"x":[5.0,5.0]}),["x"],method="minmax"))
print("== rolling inf provenance")
r=rolling_metrics(df2,value_column="v",window=2,metrics=("mean",),order_by="t",min_periods=2); print(r.frame["rolling_mean_2"].tolist(), "warnings", r.warnings, dict(r.metrics), "pandas ref", df2.v.rolling(2).mean().tolist())
print("== overflow finite->inf")
x=T.absolute_change(1e308,-1e308); print(x.absolute_change,x.absolute_status,x.warnings)
