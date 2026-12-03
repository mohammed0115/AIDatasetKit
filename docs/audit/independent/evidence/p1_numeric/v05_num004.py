import numpy as np, pandas as pd
from sklearn.metrics import mean_absolute_error
from aidatasetkit.trends import backtest_forecast
y=np.array([10,12,11,14,13,15,17,16,18,20,19,22.])
exp=mean_absolute_error(y[1:],y[:-1]); print("sklearn MAE",exp)
lay={"MS":(pd.date_range("2023-01-01",periods=12,freq="MS"),"month"),"ME":(pd.date_range("2023-01-31",periods=12,freq="ME"),"month"),
 "W-MON":(pd.date_range("2023-01-02",periods=12,freq="W-MON"),"week"),"W-SUN":(pd.date_range("2023-01-01",periods=12,freq="W-SUN"),"week"),
 "D@noon":(pd.date_range("2023-01-01 12:00",periods=12,freq="D"),"day"),"D":(pd.date_range("2023-01-01",periods=12,freq="D"),"day")}
for k,(d,f) in lay.items():
    try:
        r=backtest_forecast(pd.DataFrame({"t":d,"v":y}),value_column="v",order_by="t",method="naive",horizon=1,frequency=f)
        print(k,f,"metrics:",getattr(r,"metrics",None), "warnings:",r.warnings)
    except Exception as e: print(k,"EXC",type(e).__name__,e)
