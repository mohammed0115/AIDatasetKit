import pandas as pd
from aidatasetkit.trends import period_over_period
f=pd.DataFrame({"period":["2024-01"]*3+["2024-02"]*3,"v":[10,20,30,40,50,60]})
r=period_over_period(f,value_column="v",frequency="month")
print("case1 input rows",len(f),"output rows",len(r.frame)); print(r.frame.to_string()); print("warnings",r.warnings)
print("oracle: sum-aggregated Feb/Jan-1 =",(150/60-1)*100,"%")
f=pd.DataFrame({"period":["2024-01","2024-01","2024-02","2024-02"],"region":["N","S","N","S"],"v":[100,1,110,2]})
r=period_over_period(f,value_column="v",frequency="month")
print(r.frame.to_string()); print("warnings",r.warnings)
print("oracle per-region: N +10%, S +100%")
# control: with group_by correct
r=period_over_period(f,value_column="v",frequency="month",group_by=["region"]); print(r.frame.to_string())
