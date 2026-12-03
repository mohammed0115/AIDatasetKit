import pandas as pd
from aidatasetkit.trends import financial_trend, aggregate_by_period
f=pd.DataFrame({"t":pd.to_datetime(["2024-01-05","2024-01-06","2024-01-07"]),"region":["N",None,"N"],"rev":[100.,1000,100],"cost":[50.,50,50]})
r=financial_trend(f,time_column="t",frequency="month",revenue_column="rev",cost_column="cost",group_by=["region"])
print(r.table.to_string()); print("incomplete_periods",r.incomplete_periods,"agg warnings",r.aggregation.warnings,dict(r.aggregation.metrics))
print("input revenue total",f.rev.sum(),"output revenue total",r.table.revenue.sum())
a=aggregate_by_period(f,time_column="t",frequency="month",aggregations=[{"column":"rev","fn":"sum","name":"rev"}],group_by=["region"])
print(a.frame.to_string()); print(a.warnings, dict(a.metrics))
# control: pandas keeps NaN group with dropna=False
print(f.groupby("region",dropna=False).rev.sum().to_dict())
