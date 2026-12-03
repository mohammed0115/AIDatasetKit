import sys, math, json
sys.path.insert(0, "/home/mohammed/AIDatasetKit-review")
import numpy as np, pandas as pd
from fractions import Fraction
from scipy import stats
from aidatasetkit.contracts.relationship import RelationshipContract, Cardinality, validate_relationship
from aidatasetkit.trends.aggregate import aggregate_by_period
from aidatasetkit.statistics.multivariate import multivariate_summary
from aidatasetkit.statistics.comparison import mann_whitney_u
from aidatasetkit.statistics.association import categorical_association
from aidatasetkit.segmentation.api import percentile_ranks
from aidatasetkit.trends.financial import financial_trend
nan=np.nan
print("== NUM-024")
L=pd.DataFrame({"k":[1,2,3]}); R=pd.DataFrame({"k":[1,1,2,2,2,3],"v":range(6)})
for dk in ("error","allow"):
    c=RelationshipContract(left_on=("k",),right_on=("k",),cardinality=Cardinality.ONE_TO_MANY,duplicate_keys=dk)
    r=validate_relationship(L,R,c); print(dk, r.status, r.observed_cardinality, [(v.code if hasattr(v,'code') else v.kind, v.count) for v in r.violations])
c=RelationshipContract(left_on=("k",),right_on=("k",),cardinality=Cardinality.ONE_TO_ONE)
r=validate_relationship(L,R,c); print("declared 1:1 on 1:m data:", r.status, [(getattr(v,'code',None) or v.kind) for v in r.violations])
print("== NUM-025 completed periods count")
d=pd.DataFrame({"t":pd.to_datetime(["2024-01-05","2024-03-04"]),"v":[1.0,2.0]})
r=aggregate_by_period(d,time_column="t",frequency="month",missing_periods="complete",aggregations=[{"column":"v","fn":"sum","name":"s"},{"column":"v","fn":"count","name":"n"}])
print(r.frame.to_dict("records"), r.warnings)
print("== NUM-026 pairwise deletion")
rng=np.random.default_rng(1); x=rng.normal(size=8); y=x*2+1; z=rng.normal(size=8)
df=pd.DataFrame({"x":x,"y":y,"z":z}); df.loc[[0,1,2,3],"y"]=nan  # y observed on 4 rows
r=multivariate_summary(df); print("n_rows_used",r.n_rows_used,"matrix",[[None if v is None else round(v,3) for v in row] for row in r.correlation_matrix],"limits",r.limitations)
m=df[["x","y"]].dropna(); print("ref pairwise x-y n=",len(m),"r=",np.corrcoef(m.x,m.y)[0,1], "pandas corr", df.corr().loc["x","y"])
print("fields",[f for f in r.__dataclass_fields__])
print("== NUM-027 MWU method + Cramer V")
a=[1,2,2,3,4];b=[2,3,5,6,7,7]
r=mann_whitney_u(a,b); print(r.statistic,r.p_value,r.assumptions, "scipy auto:",stats.mannwhitneyu(a,b), "exact:", stats.mannwhitneyu(a,b,method="exact") if False else "n/a-ties", "asymptotic:",stats.mannwhitneyu(a,b,method="asymptotic"))
a=[1.1,2.2,3.3];b=[4.4,5.5,6.6]; r=mann_whitney_u(a,b); print("untied small:",r.statistic,r.p_value,stats.mannwhitneyu(a,b,method="exact").pvalue, stats.mannwhitneyu(a,b,method="asymptotic").pvalue, r.assumptions)
t=np.array([[10,5,3],[4,12,6],[2,6,15]]); 
rows=[]
for i in range(3):
    for j in range(3): rows+=[(f"r{i}",f"c{j}")]*int(t[i,j])
r=categorical_association(pd.DataFrame(rows,columns=["r","c"]),"r","c"); n=t.sum(); chi2=stats.chi2_contingency(t)[0]
print("3x3 V lib",r.cramers_v,"hand sqrt(chi2/(n*2))",math.sqrt(chi2/(n*2)),"scipy association",stats.contingency.association(t,method="cramer"))
k,l=t.shape; phi2=chi2/n; phi2c=max(0,phi2-(k-1)*(l-1)/(n-1)); kc=k-(k-1)**2/(n-1); lc=l-(l-1)**2/(n-1); print("Bergsma-corrected V",math.sqrt(phi2c/min(kc-1,lc-1)))
print("== NUM-028 float64 money")
f=pd.DataFrame({"t":pd.to_datetime(["2024-01-05","2024-01-06"]),"rev":pd.Series([2**53,1],dtype="int64"),"cost":pd.Series([0,0],dtype="int64")})
r=financial_trend(f,time_column="t",frequency="month",revenue_column="rev",cost_column="cost")
print("lib",repr(r.table.revenue.iloc[0]),"exact",2**53+1,"Fraction",Fraction(2**53)+1, "float64 of exact", float(2**53+1))
f2=pd.DataFrame({"t":pd.to_datetime(["2024-01-05"]*3),"rev":[1234567890123.45,0.01,0.02],"cost":[0.0,0.0,0.0]})
r=financial_trend(f2,time_column="t",frequency="month",revenue_column="rev",cost_column="cost"); print("cent sum",repr(r.table.revenue.iloc[0]),"fsum",math.fsum([1234567890123.45,0.01,0.02]),"Decimal-exact", __import__('decimal').Decimal('1234567890123.45')+__import__('decimal').Decimal('0.03'))
print("limitation mentions float?", [l for l in r.limitations if 'float' in l.lower()])
print("== NUM-029 percentile ranks")
v=[3,1,2,2]
print(percentile_ranks(v), [stats.percentileofscore(v,x,kind="rank") for x in v], "min=",percentile_ranks(v).min())
print(percentile_ranks(v,method="min"))
import inspect; print(percentile_ranks.__doc__)
