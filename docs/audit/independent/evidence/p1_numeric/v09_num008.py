import numpy as np, pandas as pd
from aidatasetkit.trends import compare_periods, before_after, actual_vs_target
r=compare_periods(pd.DataFrame({"period":["2024-01","2024-01","2024-02","2024-02"],"v":[100,100,100,np.nan]}),value_column="v",baseline_period="2024-01",comparison_period="2024-02")
print(r.frame.to_string()); print(r.warnings, r.assumptions)
r=actual_vs_target(pd.DataFrame({"g":["A","A"],"actual":[100,np.nan],"target":[100,100]}),actual_column="actual",target_column="target",group_by=["g"])
print(r.frame.to_string()); print(r.warnings)
import inspect
try:
    d=pd.DataFrame({"t":pd.to_datetime(["2024-01-05","2024-01-20","2024-02-05","2024-02-20"]),"v":[100,100,100,np.nan]})
    print(inspect.signature(before_after))
except Exception as e: print(e)
print("oracle: observed 1 of 2 rows in comparison; true change is unknown (not -50%). pandas sum(min_count=1):",pd.Series([100,np.nan]).sum(min_count=1))
