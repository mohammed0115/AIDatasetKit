import numpy as np, pandas as pd, warnings
warnings.simplefilter("ignore")
from scipy import stats
from aidatasetkit.segmentation import api as S
from aidatasetkit import transform as X
from aidatasetkit import trends as T
print("pct ranks", S.percentile_ranks([3,1,2,2,np.nan]).tolist(), "ref scipy rank-kind", [stats.percentileofscore([3,1,2,2],v,kind="rank") for v in [3,1,2,2]])
print("weighted mean", S.weighted_metric([1,2,3],[1,1,2]).value, "ref", np.average([1,2,3],weights=[1,1,2]))
print("weighted metric='median' ->", S.weighted_metric([1,2,100],[1,1,1],metric="median").to_dict() if hasattr(S.weighted_metric([1],[1]),"to_dict") else S.weighted_metric([1,2,100],[1,1,1],metric="median"))
r=S.weighted_metric([1,2,3],[1,-1,0.0001]); print("weighted near-zero signed weights", r.status, r.value)
r=S.weighted_metric([1,np.inf],[1,1]); print("weighted inf", r.status, r.value)
r=S.weighted_metric(["1,000","2"],[1,1]); print("weighted text coerced", r.status, r.value, r.n)
r=S.composite_metric({"a":np.nan,"b":2.0},{"a":1,"b":1}); print("composite NaN component", r.status, r.value)
r=S.composite_metric({"a":1.0,"b":2.0},{"a":1,"b":1},reduce="bogus"); print("composite bogus reduce", r.status, r.value)
# deterministic_score blast
d=pd.DataFrame({"a":[10,np.nan,"n/a"],"b":[1,1,1]})
print("det score", S.deterministic_score(d,{"a":1,"b":1})["score"].tolist())
# numeric bins out of range vs non-numeric
d=pd.DataFrame({"x":[1,5,15,"bad",np.nan]})
a=S.assign_numeric_bins(d,"x",bins=[0,10]); print("bins out-of-range", a.frame.segment.tolist(), a.segment_sizes)
# scale_frame near-constant
d=pd.DataFrame({"x":[0.3,0.1+0.2,0.3,0.1+0.2]})
try: out,_=S.scale_frame(d,["x"]); print("scale near-constant", out.x.tolist())
except Exception as e: print("scale raised", type(e).__name__)
d=pd.DataFrame({"x":[1.,2,3,4,100]})
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
for m,sk in [("standard",StandardScaler()),("robust",RobustScaler()),("minmax",MinMaxScaler())]:
    out,_=S.scale_frame(d,["x"],method=m); print("scale",m,np.allclose(out.x,sk.fit_transform(d[["x"]]).ravel()), out.x.round(6).tolist())
# leakage: fit on train apply on test
tr=pd.DataFrame({"x":[1.,2,3]}); te=pd.DataFrame({"x":[10.,20]})
sc=X.fit_table_scaler(tr,["x"],method="standard"); print("scaler test transform", sc.transform(te).x.tolist(), "ref", StandardScaler().fit(tr).transform(te).ravel().tolist())
# group_aggregate on text column sum
g=pd.DataFrame({"k":["a","a","b"],"amt":["100","200","5"]})
try:
    r=X.apply_transform(g, X.group_aggregate_operation(["k"],[{"column":"amt","fn":"sum","name":"s"}])); print("group sum text:", r.frame.to_dict("records"))
except Exception as e: print("group sum text raised", type(e).__name__, str(e)[:100])
g=pd.DataFrame({"k":["a","a","b"],"amt":pd.Series(["100","200","5"],dtype=object)})
try:
    r=X.apply_transform(g, X.group_aggregate_operation(["k"],[{"column":"amt","fn":"sum","name":"s"}])); print("group sum object text:", r.frame.to_dict("records"))
except Exception as e: print("group sum object raised", type(e).__name__, str(e)[:100])
# pivot all-missing cell
p=pd.DataFrame({"i":["r1","r1","r2"],"c":["x","y","x"],"v":[np.nan,1.0,2.0]})
r=X.apply_transform(p, X.pivot_operation(index=["i"],columns="c",values="v",aggfunc="sum")); print("pivot sum all-NaN cell / absent cell:", r.frame.to_dict("records"))
# group partial missing sum
g=pd.DataFrame({"k":["a"]*3,"v":[100,np.nan,np.nan]})
r=X.apply_transform(g, X.group_aggregate_operation(["k"],[{"column":"v","fn":"sum","name":"s"},{"column":"v","fn":"std","name":"sd"}])); print("partial sum:", r.frame.to_dict("records"), r.warnings)
# group std single value
