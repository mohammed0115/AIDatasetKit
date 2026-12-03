import numpy as np, pandas as pd, warnings
warnings.simplefilter("ignore")
from aidatasetkit import trends as T
a=pd.DataFrame({"t":pd.to_datetime(["2024-01-05","2024-01-06"]),"amt":["100","200"]})
r=T.aggregate_by_period(a,time_column="t",frequency="month",aggregations=[{"column":"amt","fn":"sum","name":"s"}]); print("agg text sum:",r.frame.to_dict("records"),r.warnings)
a=pd.DataFrame({"t":pd.to_datetime(["2024-01-05","2024-01-06","2024-01-07"]),"g":["A",None,"A"],"v":[1.,1000,1]})
r=T.aggregate_by_period(a,time_column="t",frequency="month",group_by=["g"],aggregations=[{"column":"v","fn":"sum","name":"s"}]); print("agg null group key:",r.frame.to_dict("records"),"warnings",r.warnings,"metrics",dict(r.metrics))
s=pd.DataFrame({"seg":["a","a","b","b"],"v":[10.,100,10,100],"w":[1,-1,1,0]})
r=T.compare_segments(s,segment_column="seg",segment_a="a",segment_b="b",value_columns=["v"],weighted=True,weight_column="w"); print("weighted seg:",r.frame[["metric","a_value","b_value"]].to_dict("records"),r.warnings)
w=pd.DataFrame({"period":["2024-01-01/2024-01-07","2024-01-08/2024-01-14"],"v":[1.,2]})
try: r=T.period_over_period(w,value_column="v",frequency="week",week_anchor="SUN"); print("weekly PoP:",r.frame[["comparison_period","baseline_period","percentage_change"]].to_dict("records"))
except Exception as e: print("weekly PoP raised",type(e).__name__,e)
q=pd.DataFrame({"period":["2024Q1","2024Q2"],"v":[1.,2]})
r=T.period_over_period(q,value_column="v",frequency="quarter"); print("quarter PoP:",r.frame[["comparison_period","baseline_period","percentage_change"]].to_dict("records"))
# PoP yoy lag 12
m=pd.DataFrame({"period":[str(p) for p in pd.period_range("2023-01",periods=13,freq="M")],"v":np.arange(1.,14)})
r=T.period_over_period(m,value_column="v",frequency="month",lag=12); print("yoy last row:",r.frame.iloc[-1][["comparison_period","baseline_period","baseline_value","comparison_value","percentage_change"]].to_dict())
# PoP with missing middle period: comparing to prior *calendar* period
g=pd.DataFrame({"period":["2024-01","2024-03"],"v":[1.,2]})
r=T.period_over_period(g,value_column="v",frequency="month"); print("PoP gap:",r.frame[["comparison_period","baseline_period","percentage_status"]].to_dict("records"))
