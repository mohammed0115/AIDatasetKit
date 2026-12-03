import pandas as pd
from aidatasetkit.transform import apply_transform, group_aggregate_operation
from aidatasetkit.trends import aggregate_by_period
for dt in ("object","string"):
    f=pd.DataFrame({"k":["a","a","b"],"amt":pd.Series(["100","200","5"],dtype=dt)})
    r=apply_transform(f,group_aggregate_operation(["k"],[{"column":"amt","fn":"sum","name":"s"}]))
    print(dt,r.frame.to_dict("records"),r.warnings)
for fn in ("mean","median","std"):
    try:
        r=apply_transform(pd.DataFrame({"k":["a","a"],"amt":["1","2"]}),group_aggregate_operation(["k"],[{"column":"amt","fn":fn,"name":"s"}])); print(fn,r.frame.to_dict("records"))
    except Exception as e: print(fn,"raises",type(e).__name__,str(e)[:80])
r=aggregate_by_period(pd.DataFrame({"t":pd.to_datetime(["2024-01-05","2024-01-06"]),"amt":["100","200"]}),time_column="t",frequency="month",aggregations=[{"column":"amt","fn":"sum","name":"s"}])
print(r.frame.to_dict("records"),r.warnings)
print("oracle: float('100')+float('200') =",float('100')+float('200'))
