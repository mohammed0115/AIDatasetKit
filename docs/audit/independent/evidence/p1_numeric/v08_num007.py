import pandas as pd
from aidatasetkit.transform import cross_dataset_aggregate
from aidatasetkit.contracts import RelationshipContract, Cardinality
cust=pd.DataFrame({"cid":[1,2],"region":["N","S"],"credit_limit":[1000.,500.]})
orders=pd.DataFrame({"cid":[1,1,1,2],"amount":[10.,20,30,40]})
c=RelationshipContract(left_on=("cid",),right_on=("cid",),cardinality=Cardinality.ONE_TO_MANY,duplicate_keys="allow")
r=cross_dataset_aggregate(cust,orders,c,group_by=["region"],aggregations=[{"column":"amount","fn":"sum","name":"rev"},{"column":"credit_limit","fn":"sum","name":"credit"}],fact_side="right")
print(r.frame.to_dict("records"),r.warnings)
# oracle with plain pandas: dimension measure summed at customer grain
print("oracle credit by region:",cust.groupby("region").credit_limit.sum().to_dict())
print("oracle rev by region:",cust.merge(orders,on="cid").groupby("region").amount.sum().to_dict())
