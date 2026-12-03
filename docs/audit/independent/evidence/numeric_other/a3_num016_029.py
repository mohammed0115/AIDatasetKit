"""NUM-016..029 probes. References: numpy/scipy/pandas/fsum/Fraction/hand."""
import sys, math, json, tempfile, os, inspect
sys.path.insert(0, "/home/mohammed/AIDatasetKit-review")
import numpy as np, pandas as pd
from fractions import Fraction
from scipy import stats
from aidatasetkit.segmentation import api as S
from aidatasetkit.trends.segment_compare import compare_segments
from aidatasetkit.trends.financial import financial_trend
from aidatasetkit.trends.aggregate import aggregate_by_period
from aidatasetkit.statistics.association import categorical_association
from aidatasetkit.statistics.multivariate import multivariate_summary
nan=np.nan; inf=np.inf
print("== NUM-016 weighted_metric")
for args,kw,desc in [(([1,2,100],[1,1,1]),{"metric":"median"},"metric=median"),(([1,inf],[1,1]),{},"inf value"),(([1,2,inf],[1,1,1]),{"metric":"sum"},"inf sum"),(([1,2],[1,inf]),{},"inf weight"),(([1,2,3],[1,-1,1e-4]),{},"signed w"),((["1,000","2"],[1,1]),{},"text"),(([1,2,3],[1,1,2]),{},"control")]:
    r=S.weighted_metric(*args,**kw); print(desc, r.status, r.metric, r.value, r.n, r.limitations)
print(" refs: np.average control", np.average([1,2,3],weights=[1,1,2]), " mean(1,2,100)=",np.mean([1,2,100])," weighted median true=2; signed ref sum(xw)/sum(w)=",(1-2+3e-4)/(1e-4))
print("== NUM-017 composite_metric")
r=S.composite_metric({"a":nan,"b":2.0},{"a":1,"b":1}); print("nan comp", r.status, r.value)
r=S.composite_metric({"a":1.0,"b":2.0},{"a":1,"b":1},reduce="bogus"); print("bogus reduce", r.status, r.value)
r=S.composite_metric({"a":inf,"b":2.0},{"a":1,"b":1}); print("inf comp", r.status, r.value)
r=S.composite_metric({"a":1.0,"b":2.0},{"a":nan,"b":1}); print("nan weight", r.status, r.value)
try: print("json strict:", json.dumps({"v":S.composite_metric({"a":nan},{"a":1}).value}, allow_nan=False))
except ValueError as e: print("strict JSON refuses nan:", e)
print("== NUM-018 bins")
r=S.assign_numeric_bins(pd.DataFrame({"x":[1,5,15,"bad",nan]}),"x",bins=[0,10]); print(r.segment_sizes, r.limitations)
print("pd.cut ref:", pd.cut(pd.Series([1,5,15]),[0,10],include_lowest=True).tolist())
print("== NUM-019 chi2 warn")
def tab(m):
    rows=[];
    for i,r_ in enumerate(m):
        for j,c in enumerate(r_): rows += [(f"r{i}",f"c{j}")]*c
    return pd.DataFrame(rows,columns=["r","c"])
for m in ([[5,5],[5,100]],[[90,6],[1,5]],[[50,50],[50,50]]):
    r=categorical_association(tab(m),"r","c"); chi2,p,dof,exp=stats.chi2_contingency(np.array(m),correction=False)
    print(m,"lib limitations",r.limitations,"min expected (scipy)",round(exp.min(),3), "chi2 lib",r.chi2,"ref(corrected)",stats.chi2_contingency(np.array(m))[0])
df=tab([[5,5],[5,5]]); df.loc[0,"c"]=None; df.loc[1,"r"]=None
r=categorical_association(df,"r","c"); print("missing cat rows: n fields",[f for f in r.__dataclass_fields__], "table sum",sum(map(sum,r.contingency)),"of",len(df))
print("== NUM-020 chunked profiler")
from aidatasetkit.profiling.chunked import profile_delimited_chunks
from aidatasetkit.statistics.engine import StatisticsEngine
d=tempfile.mkdtemp()
for name,vals in [("p1",[0.1]*10),("p2",[1e16,1,-1e16]),("p3",[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]*3)]:
    path=os.path.join(d,name+".csv"); pd.DataFrame({"v":vals}).to_csv(path,index=False)
    try:
        res=profile_delimited_chunks(path,chunk_rows=1)
        col=[c for c in res.columns if c.name=="v"][0] if hasattr(res,"columns") else None
        print(name,"sig",inspect.signature(profile_delimited_chunks)) if name=="p1" else None
        st=getattr(col,"numeric",None) or col
        print(name,"chunked:",{k:getattr(st,k,None) for k in ("sum","mean")},"fsum",math.fsum(vals),"fsum mean",math.fsum(vals)/len(vals),"naive sum",sum(vals),"engine",StatisticsEngine(np.array(vals)).sum() if hasattr(StatisticsEngine,'sum') else None)
    except Exception as e:
        print(name,"ERR",type(e).__name__,e)
print("== NUM-021 weighted segment drop")
df=pd.DataFrame({"s":["a","a","b","b"],"v":[10.,100,10,100],"w":[1,-1,1,0]})
r=compare_segments(df,segment_column="s",segment_a="a",segment_b="b",value_columns=["v"],weighted=True,weight_column="w")
print(r.table.to_dict("records") if hasattr(r,"table") else r.frame.to_dict("records"), r.warnings, dict(r.metrics))
print("== NUM-022 financial negative revenue")
f=pd.DataFrame({"t":pd.to_datetime(["2024-01-05"]),"rev":[-100.0],"cost":[50.0]})
r=financial_trend(f,time_column="t",frequency="month",revenue_column="rev",cost_column="cost"); print(r.table.to_dict("records"), "neg rows",r.negative_revenue_rows,"limitations",r.limitations)
print("== NUM-023 percentage_change string")
from aidatasetkit import trends as T
for a in [("100","110"),(b"100",110),("abc",1),(True,False)]:
    try: x=T.percentage_change(*a); print(a,x.percentage_change,x.percentage_status,x.warnings)
    except Exception as e: print(a,"raises",type(e).__name__,e)
print("== NUM-024 ONE_TO_MANY default contract")
from aidatasetkit.contracts.relationship import RelationshipContract, Cardinality
import aidatasetkit.contracts.relationship as RC
print([n for n in dir(RC) if n.startswith("validate") or n.startswith("check")])
