import numpy as np, pandas as pd, warnings
warnings.simplefilter("ignore")
from sklearn import metrics as skm
from aidatasetkit import trends as T
y=np.array([10,12,14,13,15,17,16,18,20,19,21,23.0])
f=pd.DataFrame({"t":range(12),"v":y})
r=T.naive_forecast(f,value_column="v",order_by="t",horizon=3,train_cutoff=8)
print("naive cutoff8:",r.frame.forecast_value.tolist(),"ref",[y[8]]*3, r.frame.forecast_timestamp.tolist())
r=T.seasonal_naive_forecast(f,value_column="v",order_by="t",horizon=5,train_cutoff=11,seasonal_period=4)
print("snaive:",r.frame.forecast_value.tolist(),"ref",[y[8],y[9],y[10],y[11],y[8]])
# leakage: change future values, forecast must not change
f2=f.copy(); f2.loc[9:,"v"]=999
print("leak check", T.naive_forecast(f2,value_column="v",order_by="t",horizon=3,train_cutoff=8).frame.forecast_value.tolist())
b=T.backtest_forecast(f,value_column="v",order_by="t",method="naive",horizon=1)
a=y[1:]; p=y[:-1]
print("backtest naive h1: mae",b.mae,"ref",skm.mean_absolute_error(a,p),"rmse",b.rmse,"ref",np.sqrt(skm.mean_squared_error(a,p)),"mape",b.mape,"ref",100*skm.mean_absolute_percentage_error(a,p), "n",b.valid_evaluation_count)
b=T.backtest_forecast(f,value_column="v",order_by="t",method="naive",horizon=3)
print("backtest h3 n",b.valid_evaluation_count,"rows",len(b.frame),"skips",b.frame.skip_reason.value_counts(dropna=False).to_dict())
# MAPE zero actuals
print("mape zero",T.mean_absolute_percentage_error([0,10],[1,11]))
print("mape all finite", T.mean_absolute_percentage_error([100,-50],[110,-40]), "ref", 100*skm.mean_absolute_percentage_error([100,-50],[110,-40]))
# Backtest with datetime monthly month-end stamps
me=pd.date_range("2023-01-31",periods=12,freq="ME")
fm=pd.DataFrame({"t":me,"v":y})
b=T.backtest_forecast(fm,value_column="v",order_by="t",method="naive",horizon=1,frequency="month")
print("backtest month-END datetime: valid",b.valid_evaluation_count,"of",len(b.frame),"mae",b.mae,b.warnings)
ms=pd.date_range("2023-01-01",periods=12,freq="MS")
fm=pd.DataFrame({"t":ms,"v":y})
b=T.backtest_forecast(fm,value_column="v",order_by="t",method="naive",horizon=1,frequency="month")
print("backtest month-START datetime: valid",b.valid_evaluation_count,"of",len(b.frame),"mae",b.mae)
# weekly datetime
wk=pd.date_range("2024-01-02",periods=12,freq="7D")
fw=pd.DataFrame({"t":wk,"v":y})
try:
    b=T.backtest_forecast(fw,value_column="v",order_by="t",method="naive",horizon=1,frequency="week")
    print("backtest weekly datetime: valid",b.valid_evaluation_count,"of",len(b.frame),b.frame.forecast_timestamp.head(2).tolist())
except Exception as e: print("weekly raised",type(e).__name__,e)
# daily datetime with time component (noon)
dn=pd.date_range("2024-01-01 12:00",periods=12,freq="D")
fd=pd.DataFrame({"t":dn,"v":y})
b=T.backtest_forecast(fd,value_column="v",order_by="t",method="naive",horizon=1,frequency="day")
print("backtest daily noon stamps: valid",b.valid_evaluation_count,"of",len(b.frame))
# forecast with datetime+frequency month-end
r=T.naive_forecast(pd.DataFrame({"t":me,"v":y}),value_column="v",order_by="t",horizon=2,train_cutoff=me[5],frequency="month")
print("forecast stamps", r.frame.forecast_timestamp.tolist())
