import numpy as np, pandas as pd, warnings
warnings.simplefilter("ignore")
from aidatasetkit import trends as T
from aidatasetkit.statistics.association import categorical_association
print([n for n in dir(T) if not n.startswith("_")])
# chi2 expected <5 with observed >=5
df=pd.DataFrame({"r":["a"]*10+["b"]*105,"c":["x"]*5+["y"]*5+["x"]*5+["y"]*100})
print("obs>=5 exp<5 limitations:", categorical_association(df,"r","c").limitations)
# 1. percentage change with inf
print("pct inf", T.percentage_change(float("inf"),5.0).to_dict())
print("pct both inf", T.percentage_change(float("inf"),float("inf")).to_dict())
print("pct str", end=" ")
try: print(T.percentage_change("100","110").to_dict())
except Exception as e: print("raised",type(e).__name__,e)
print("pct zero", T.percentage_change(0,5).to_dict())
print("pct neg", T.percentage_change(-100,-50).to_dict())
# 2. period_over_period with unaggregated duplicate rows
f=pd.DataFrame({"period":["2024-01"]*3+["2024-02"]*3,"v":[10,20,30,40,50,60]})
r=T.period_over_period(f,value_column="v",frequency="month")
print("PoP dup rows: out rows",len(r.frame),"warnings",r.warnings)
print(r.frame[["comparison_period","baseline_period","baseline_value","comparison_value","percentage_change"]].to_string())
# 3. PoP missing group (group_by forgotten)
f=pd.DataFrame({"period":["2024-01","2024-01","2024-02","2024-02"],"region":["N","S","N","S"],"v":[100,1,110,2]})
r=T.period_over_period(f,value_column="v",frequency="month")
print("PoP no group_by:",len(r.frame),"rows",r.warnings); print(r.frame[["comparison_period","region","baseline_value","comparison_value","percentage_change"]].to_string())
# 4. weekly default anchor
ts=pd.Series(pd.to_datetime(["2024-01-01","2024-01-02","2024-01-07","2024-01-08"]))  # Mon, Tue, Sun, Mon
w=pd.DataFrame({"t":ts,"v":[1,1,1,1]})
r=T.aggregate_by_period(w,time_column="t",frequency="week",aggregations=[{"column":"v","fn":"sum","name":"s"}])
print("weekly default:",r.frame.to_dict("records"))
print("ISO weeks:",[d.isocalendar().week for d in ts])
# 5. aggregate sum all-missing (DEF-002 blast) and 'complete'
a=pd.DataFrame({"t":pd.to_datetime(["2024-01-05","2024-01-06","2024-03-01"]),"v":[np.nan,np.nan,5.0]})
r=T.aggregate_by_period(a,time_column="t",frequency="month",aggregations=[{"column":"v","fn":"sum","name":"s"},{"column":"v","fn":"mean","name":"m"},{"column":"v","fn":"count","name":"n"}],missing_periods="complete")
print("agg all-missing:",r.frame.to_dict("records"),r.warnings)
# 6. compare_periods partial missing coverage
cp=pd.DataFrame({"period":["2024-01","2024-01","2024-02","2024-02"],"v":[100,100,100,np.nan]})
r=T.compare_periods(cp,value_column="v",baseline_period="2024-01",comparison_period="2024-02")
print("compare_periods partial:",r.frame[["baseline_value","comparison_value","percentage_change","percentage_status"]].to_dict("records"),r.warnings)
# 7. actual vs target partial
at=pd.DataFrame({"g":["A","A"],"actual":[100,np.nan],"target":[100,100]})
r=T.actual_vs_target(at,actual_column="actual",target_column="target",group_by=["g"])
print("actual_vs_target partial:",r.frame[["comparison_value","baseline_value","percentage_change","percentage_status"]].to_dict("records"),r.warnings)
