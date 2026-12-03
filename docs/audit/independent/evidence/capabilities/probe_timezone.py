"""tz-aware datetimes and DST through aggregate_by_period / forecast / detect_trend / profiler."""
import pandas as pd, numpy as np
from aidatasetkit.core import AIDatasetKitError
from aidatasetkit.trends import aggregate_by_period, forecast, detect_trend
from aidatasetkit.profiling import DataProfiler
agg=[{"column":"v","fn":"sum","name":"s"}]
# 1. tz-aware, default policy
t=pd.date_range("2024-01-01",periods=6,freq="D",tz="Asia/Riyadh")
df=pd.DataFrame({"t":t,"v":range(6)})
for pol in ("require_naive","convert_utc","drop_tz","local","utc","naive_utc","reject"):
    try:
        r=aggregate_by_period(df,time_column="t",frequency="day",aggregations=agg,timezone_policy=pol); print("policy",pol,"OK",r.frame.shape, str(r.frame.iloc[:,0].dtype))
    except AIDatasetKitError as e: print("policy",pol,"LIB",type(e).__name__,str(e)[:100])
    except Exception as e: print("policy",pol,"RAW",type(e).__name__,str(e)[:100])
# 2. DST: America/New_York spring forward (2024-03-10), hourly -> day buckets
t=pd.date_range("2024-03-09 12:00",periods=72,freq="h",tz="America/New_York")
df=pd.DataFrame({"t":t,"v":1.0})
import inspect, aidatasetkit.trends.periods as pr
print("policies in source:",[l.strip() for l in inspect.getsource(pr).splitlines() if "policy" in l.lower()][:12])
for pol in ("convert_utc","require_naive"):
    try:
        r=aggregate_by_period(df,time_column="t",frequency="day",aggregations=agg,timezone_policy=pol); print("DST",pol,r.frame.to_dict("list"))
    except Exception as e: print("DST",pol,type(e).__name__,str(e)[:120])
# 3. forecast with tz-aware order_by
tt=pd.date_range("2024-01-01",periods=10,freq="D",tz="UTC"); df=pd.DataFrame({"t":tt,"v":np.arange(10.0)})
try:
    r=forecast(df,value_column="v",order_by="t",method="naive",horizon=2,train_cutoff=pd.Timestamp("2024-01-08",tz="UTC")); print("forecast tz-aware cutoff-tz OK",type(r).__name__)
except Exception as e: print("forecast tz-aware cutoff tz:",type(e).__name__,str(e)[:120])
try:
    r=forecast(df,value_column="v",order_by="t",method="naive",horizon=2,train_cutoff="2024-01-08"); print("forecast tz-aware string cutoff OK")
except Exception as e: print("forecast tz-aware str cutoff:",type(e).__name__,str(e)[:120])
# 4. mixed offsets in text column
df=pd.DataFrame({"t":["2024-01-01T00:00:00+03:00","2024-01-02T00:00:00+00:00","2024-01-03T00:00:00-05:00"],"v":[1.0,2,3]})
try:
    r=aggregate_by_period(df,time_column="t",frequency="day",aggregations=agg); print("mixed-offset text:",r.frame.shape)
except Exception as e: print("mixed-offset text:",type(e).__name__,str(e)[:140])
# 5. profile tz-aware
p=DataProfiler().profile(pd.DataFrame({"t":pd.date_range("2024-03-09",periods=5,freq="D",tz="America/New_York")}))
print("profile tz-aware:",p.column("t").datetime)
# 6. forecast on day-before-DST gap: daily series tz-aware spanning DST
tt=pd.date_range("2024-03-07",periods=8,freq="D",tz="America/New_York"); df=pd.DataFrame({"t":tt,"v":np.arange(8.0)})
try:
    r=forecast(df,value_column="v",order_by="t",method="naive",horizon=2,train_cutoff=tt[5]); print("forecast across DST:",type(r).__name__, getattr(r,'frame',None) is not None)
    print(getattr(r,'frame',None) if hasattr(r,'frame') else r)
except Exception as e: print("forecast across DST:",type(e).__name__,str(e)[:140])
