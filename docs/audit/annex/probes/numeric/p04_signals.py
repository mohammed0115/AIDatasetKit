import numpy as np, pandas as pd, warnings
warnings.simplefilter("ignore")
from scipy import stats
from aidatasetkit import trends as T
# trend: large offset
f=pd.DataFrame({"t":range(10),"v":1e9+100.0*np.arange(10)})
r=T.detect_trend(f,value_column="v",order_by="t"); print("trend 1e9+100t:",r.frame.to_dict("records"), "ref slope", stats.linregress(np.arange(10),f.v).slope)
f=pd.DataFrame({"t":range(10),"v":1e-9*np.arange(10)})
r=T.detect_trend(f,value_column="v",order_by="t"); print("trend 1e-9 t:",r.frame.to_dict("records"), "ref slope", stats.linregress(np.arange(10),f.v).slope)
# trend gap compression
f=pd.DataFrame({"t":range(6),"v":[0,np.nan,np.nan,np.nan,np.nan,5.0]})
r=T.detect_trend(f,value_column="v",order_by="t",min_observations=2); print("trend gaps:",r.frame.to_dict("records"),"ref slope vs time",1.0)
f=pd.DataFrame({"t":range(8),"v":[0,1,2,3,np.nan,np.nan,np.nan,7.0]})
r=T.detect_trend(f,value_column="v",order_by="t"); m=f.v.notna(); print("trend gaps2:",r.frame.trend_magnitude.iloc[0],"ref", stats.linregress(f.t[m],f.v[m]).slope)
# seasonality gap compression
v=np.tile([10.,20,30,40],4); v2=v.copy(); v2[5]=np.nan
f=pd.DataFrame({"t":range(16),"v":v2})
r=T.seasonality_indicators(f,value_column="v",order_by="t",seasonal_period=4); 
s=pd.Series(v2); print("seasonality w/ 1 NaN:",r.frame.seasonality_strength.iloc[0],"ref (pairwise lag on time axis)", s.corr(s.shift(4)))
# anomaly impossibility bound
for n in (8,10,11):
    vals=np.r_[np.zeros(n-1),1000.0]
    f=pd.DataFrame({"t":range(n),"v":vals})
    r=T.temporal_anomaly_candidates(f,value_column="v",order_by="t")
    print(f"anomaly n={n} extreme spike: candidates",r.candidate_count,"max|z|",float(pd.to_numeric(r.frame.anomaly_score).abs().max()),"bound (n-1)/sqrt(n)=",(n-1)/np.sqrt(n), "status", r.frame.anomaly_status.iloc[0])
# rolling: numerical stability and min_periods
f=pd.DataFrame({"t":range(6),"v":[1e15,1.0,1.0,1.0,1.0,1.0]})
r=T.rolling_metrics(f,value_column="v",window=2,metrics=("std","mean","sum"),order_by="t")
print("rolling after spike:",r.frame[["rolling_std_2","rolling_mean_2","rolling_sum_2"]].to_dict("list"))
f=pd.DataFrame({"t":range(5),"v":[1,np.nan,3,4,5.0]})
r=T.rolling_metrics(f,value_column="v",window=3,min_periods=1,metrics=("sum","count"),order_by="t")
print("rolling NaN min_periods=1:",r.frame[["rolling_sum_3","rolling_count_3"]].to_dict("list"),r.warnings)
f=pd.DataFrame({"t":range(4),"v":[np.nan,np.nan,np.nan,4.0]})
r=T.rolling_metrics(f,value_column="v",window=2,min_periods=1,metrics=("sum",),order_by="t")
print("rolling all-NaN window sum:",r.frame["rolling_sum_2"].tolist())
