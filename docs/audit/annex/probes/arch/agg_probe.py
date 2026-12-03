import numpy as np, pandas as pd, inspect
from aidatasetkit.statistics.engine import StatisticsEngine
from aidatasetkit.transform import apply_transform
from aidatasetkit.transform.reshape import group_aggregate_operation
vals=np.array([1e16,1.0,-1e16,1.0,3.0]*3)
df=pd.DataFrame({"g":["a"]*len(vals),"v":vals})
op=group_aggregate_operation(["g"],[{"column":"v","fn":"mean","name":"m"},{"column":"v","fn":"sum","name":"s"},{"column":"v","fn":"std","name":"sd"}])
r=apply_transform(df,op)
print("transform  mean/sum/std", r.frame[["m","s","sd"]].to_dict("records"))
e=StatisticsEngine(vals,nan_policy="omit"); print("engine     mean/std", e.mean(), e.std(ddof=1))
print("math.fsum mean", __import__('math').fsum(vals)/len(vals), "np.mean", vals.mean(), "pandas", pd.Series(vals).mean())
