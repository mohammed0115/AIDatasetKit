import numpy as np, pandas as pd
from scipy.stats import linregress
from aidatasetkit.trends import detect_trend, seasonality_indicators
v=np.array([0,1,2,3,np.nan,np.nan,np.nan,7.]); t=np.arange(8); m=np.isfinite(v)
r=detect_trend(pd.DataFrame({"t":t,"v":v}),value_column="v",order_by="t")
print("trend lib:",r.frame.to_dict("records")); print("linregress on true positions:",linregress(t[m],v[m]).slope)
print("warnings:",r.warnings)
# seasonality
s=np.tile([10.,20,30,40],4); s[5]=np.nan
r=seasonality_indicators(pd.DataFrame({"t":range(16),"v":s}),value_column="v",order_by="t",seasonal_period=4)
ser=pd.Series(s); print("seasonality lib:",r.frame.to_dict("records")); print("pandas corr(lag4) pairwise:",ser.corr(ser.shift(4)))
print("warnings:",r.warnings)
# date-gap variant: dates with a missing ROW (not NaN) are also index-regressed (design); show NaN-row vs absent-row inconsistency
d=pd.date_range("2024-01-01",periods=8,freq="MS"); vv=np.arange(8.)
nan_=vv.copy(); nan_[3:6]=np.nan
print("NaN rows (slope should stay 1.0):",detect_trend(pd.DataFrame({"t":d,"v":nan_}),value_column="v",order_by="t").frame.to_dict("records"))
