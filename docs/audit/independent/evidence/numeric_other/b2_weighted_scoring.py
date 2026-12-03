"""Part B: weighted metrics, compare_segments weighted, prepare_scoring_inputs determinism."""
import sys, math
sys.path.insert(0, "/home/mohammed/AIDatasetKit-review")
import numpy as np, pandas as pd
from fractions import Fraction
from scipy import stats
from aidatasetkit.segmentation import api as S
from aidatasetkit.segmentation.scoring_inputs import prepare_scoring_inputs
from aidatasetkit.trends.segment_compare import compare_segments
from aidatasetkit.core.exceptions import ValidationError
nan, inf = np.nan, np.inf
rng=np.random.default_rng(7)
print("== weighted_metric vs np.average / exact Fraction")
x=rng.normal(size=50)*10+5; w=rng.uniform(0.1,3,size=50)
r=S.weighted_metric(x,w); print("mean",r.value,np.average(x,weights=w), r.value==np.average(x,weights=w) or abs(r.value-np.average(x,weights=w)))
r2=S.weighted_metric(x,w,metric="sum"); print("sum",r2.value,float(np.dot(x,w)),math.fsum(a*b for a,b in zip(x,w)))
fr=sum(Fraction(float(a))*Fraction(float(b)) for a,b in zip(x,w))/sum(Fraction(float(b)) for b in w); print("Fraction exact mean",float(fr))
print("NaN pair drop:", S.weighted_metric([1,nan,3],[1,1,2]).value, "ref", np.average([1,3],weights=[1,2]), "n", S.weighted_metric([1,nan,3],[1,1,2]).n)
print("NaN weight drop:", S.weighted_metric([1,2,3],[1,nan,2]).value)
print("all weights zero:", S.weighted_metric([1,2],[0,0]).status, "| empty:", S.weighted_metric([],[]).status, "| single:", S.weighted_metric([4.0],[2.0]).value)
print("len mismatch:", end=" ")
try: S.weighted_metric([1,2],[1])
except ValidationError as e: print("ValidationError")
print("negative weight single positive sum -> ", S.weighted_metric([1,2],[-1,2]).value, "(=",(-1*1+2*2)/(1),")")
print("== compare_segments weighted vs np.average")
df=pd.DataFrame({"s":["a"]*4+["b"]*4,"v":[1,2,3,4,10,20,30,40.0],"w":[1,1,2,2,1,0,3,1.0]})
r=compare_segments(df,segment_column="s",segment_a="a",segment_b="b",value_columns=["v"],weighted=True,weight_column="w")
row=[x for x in r.frame.to_dict("records") if x["metric"]=="v"][0]
print("a",row["a_value"],np.average([1,2,3,4],weights=[1,1,2,2]),"b(zero weight excluded)",row["b_value"],np.average([10,30,40],weights=[1,3,1]), "b incl zero wt", np.average([10,20,30,40],weights=[1,0,3,1]))
df.loc[0,"v"]=nan
r=compare_segments(df,segment_column="s",segment_a="a",segment_b="b",value_columns=["v"],weighted=True,weight_column="w")
row=[x for x in r.frame.to_dict("records") if x["metric"]=="v"][0]; print("with NaN in a:",row["a_value"],np.average([2,3,4],weights=[1,2,2]), r.warnings)
df2=df.copy(); df2["w"]=0.0
r=compare_segments(df2,segment_column="s",segment_a="a",segment_b="b",value_columns=["v"],weighted=True,weight_column="w"); print("all-zero weights:",[ (x["metric"],x["a_value"],x["absolute_status"]) for x in r.frame.to_dict("records")])
print("== prepare_scoring_inputs vs scipy percentileofscore / minmax hand")
d=pd.DataFrame({"a":[3,1,2,2,9.0],"b":[10,20,20,40,5.0],"id":list("vwxyz")})
si=prepare_scoring_inputs(d,{"a":"higher","b":"lower"})
refa=[stats.percentileofscore(d.a,v,kind="rank") for v in d.a]
refb=[stats.percentileofscore(-d.b,v,kind="rank") for v in -d.b]
print("a_input",si.frame["a__input"].tolist(),"ref",refa); print("b_input (lower)",si.frame["b__input"].tolist(),"ref",refb)
sc=si.score({"a":3,"b":1}); print("score",sc["score"].tolist(),"ref",[0.75*p+0.25*q for p,q in zip(refa,refb)])
si2=prepare_scoring_inputs(d,{"a":"higher","b":"lower"},method="minmax")
refa=[(v-1)/(9-1)*100 for v in d.a]; refb=[(40-v)/(40-5)*100 for v in d.b]
print("minmax a",si2.frame["a__input"].tolist(),"ref",refa); print("minmax b",si2.frame["b__input"].tolist(),"ref",refb)
print("determinism (2 runs, 2 input orders):")
r1=prepare_scoring_inputs(d,{"a":"higher","b":"lower"}).score({"a":1,"b":1}); r2=prepare_scoring_inputs(d.copy(),{"a":"higher","b":"lower"}).score({"a":1,"b":1})
print(" identical runs:", r1.equals(r2))
dp=d.sample(frac=1,random_state=3); r3=prepare_scoring_inputs(dp,{"a":"higher","b":"lower"}).score({"a":1,"b":1}).set_index("id").loc[d.id]
print(" row-order invariance of scores (percentile):", np.allclose(r3["score"].to_numpy(), r1["score"].to_numpy()))
print("missing: refuse / exclude / all-missing / single row / constant minmax")
dn=d.copy(); dn.loc[1,"a"]=nan
try: prepare_scoring_inputs(dn,{"a":"higher"})
except ValidationError as e: print(" refuse ->",str(e)[:60])
s=prepare_scoring_inputs(dn,{"a":"higher","b":"lower"},missing="exclude"); print(" exclude -> excluded_rows",s.excluded_rows,"scores",s.score({"a":1,"b":1})["score"].tolist())
ref_a=[stats.percentileofscore(dn.a.drop(1),v,kind="rank") for v in dn.a.drop(1)]; print(" ref a inputs on kept rows",ref_a, "lib", s.frame["a__input"].tolist())
dn["a"]=nan
try: prepare_scoring_inputs(dn,{"a":"higher"},missing="exclude")
except ValidationError as e: print(" all missing exclude ->",str(e))
print(" single row percentile:", prepare_scoring_inputs(d.iloc[:1],{"a":"higher"}).frame["a__input"].tolist(), "(single row => 100; no discrimination, not flagged)")
try: prepare_scoring_inputs(d.iloc[:1],{"a":"higher"},method="minmax")
except ValidationError as e: print(" single row minmax ->",str(e)[:70])
print(" inf:", end=" ")
try: prepare_scoring_inputs(pd.DataFrame({"a":[1,inf]}),{"a":"higher"})
except ValidationError as e: print(str(e))
print(" text criterion:", end=" ")
try: prepare_scoring_inputs(pd.DataFrame({"a":["1","2"]}),{"a":"higher"})
except ValidationError as e: print(str(e))
print(" nullable Int64 with NA:", prepare_scoring_inputs(pd.DataFrame({"a":pd.array([1,None,3],dtype="Int64")}),{"a":"higher"},missing="exclude").frame["a__input"].tolist())
print(" negative weights:", end=" ")
try: si.score({"a":1,"b":-1})
except ValidationError as e: print(str(e))
