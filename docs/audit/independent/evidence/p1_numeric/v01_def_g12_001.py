import numpy as np, pandas as pd
from aidatasetkit.segmentation import deterministic_score
df = pd.DataFrame({"a":[1.0,np.nan,3.0,None],"b":[2.0,2.0,"x",2.0]})
out = deterministic_score(df, {"a":1.0,"b":1.0})
print(out)
# independent oracle: NaN propagation (numpy) -> missing/non-numeric must not be a valid score
a=pd.to_numeric(df["a"],errors="coerce").to_numpy(float); b=pd.to_numeric(df["b"],errors="coerce").to_numpy(float)
exp=a+b
print("oracle (NaN-propagating):",exp.tolist())
print("actual:",out["score"].tolist())
print("row1 expected NaN, actual",out["score"][1]," | row2 'x' expected NaN, actual",out["score"][2]," | row3 expected NaN actual",out["score"][3])
print("missing_flagged_by_any_warning_or_column:", [c for c in out.columns if c not in df.columns])
# ranking effect: a customer with missing 'a' (unknown) outranks known-low customer
d2=pd.DataFrame({"tenure":[5.0,np.nan],"spend":[1.0,1.0]})
o2=deterministic_score(d2,{"tenure":-1.0,"spend":0.0})  # penalty weight
print("negative-weight case: known tenure=5 ->",o2.score[0],"; missing ->",o2.score[1])
