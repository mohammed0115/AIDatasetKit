import pandas as pd, numpy as np
from aidatasetkit.trends import aggregate_by_period, forecast
agg=[{"column":"v","fn":"sum","name":"s"}]
# DST day with utc policy: local-day totals vs UTC-day totals
t=pd.date_range("2024-03-09 12:00",periods=72,freq="h",tz="America/New_York")
df=pd.DataFrame({"t":t,"v":1.0})
r=aggregate_by_period(df,time_column="t",frequency="day",aggregations=agg,timezone_policy="utc"); print("UTC-day buckets of NY hourly across DST:",r.frame.to_dict("list"))
loc=df.assign(d=df.t.dt.tz_localize(None).dt.floor("D")).groupby("d").v.sum().tolist(); print("local-day truth (wall clock):",loc)
# forecast with tz-aware + frequency
tt=pd.date_range("2024-03-07",periods=8,freq="D",tz="America/New_York"); df=pd.DataFrame({"t":tt,"v":np.arange(8.0)})
for cutoff in (tt[5], pd.Timestamp("2024-03-12"), "2024-03-12"):
    try:
        r=forecast(df,value_column="v",order_by="t",method="naive",horizon=2,train_cutoff=cutoff,frequency="day")
        print("forecast tz-aware cutoff",type(cutoff).__name__,"OK", [ (str(p) ) for p in (r.frame.iloc[:,0].tolist() if hasattr(r,'frame') else [])][:3])
    except Exception as e: print("forecast tz-aware cutoff",type(cutoff).__name__,type(e).__name__,str(e)[:140])
# naive for comparison
dn=pd.DataFrame({"t":pd.date_range("2024-03-07",periods=8,freq="D"),"v":np.arange(8.0)})
r=forecast(dn,value_column="v",order_by="t",method="naive",horizon=2,train_cutoff="2024-03-12",frequency="day"); print("naive forecast ok",type(r).__name__)
print([a for a in dir(r) if not a.startswith('_')][:20])
