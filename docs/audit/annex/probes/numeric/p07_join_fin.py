import numpy as np, pandas as pd, warnings
warnings.simplefilter("ignore")
from aidatasetkit import transform as X
from aidatasetkit import trends as T
from aidatasetkit.contracts import RelationshipContract, Cardinality, validate_relationship
cust=pd.DataFrame({"cid":[1,2],"region":["N","S"],"credit_limit":[1000.0,500.0]})
orders=pd.DataFrame({"cid":[1,1,1,2],"amount":[10.,20,30,40]})
c=RelationshipContract(left_on=("cid",),right_on=("cid",),cardinality=Cardinality.ONE_TO_MANY,duplicate_keys="allow")
r=X.cross_dataset_aggregate(cust,orders,c,group_by=["region"],aggregations=[{"column":"amount","fn":"sum","name":"rev"},{"column":"credit_limit","fn":"sum","name":"credit"}],fact_side="right")
print("cross agg:",r.frame.to_dict("records"),"warnings",r.warnings, "ref credit N=1000 S=500")
# left join orphan -> all-missing sum
cust2=pd.DataFrame({"cid":[1,2,3],"region":["N","S","E"]})
c2=RelationshipContract(left_on=("cid",),right_on=("cid",),cardinality=Cardinality.ONE_TO_MANY,how="left",duplicate_keys="allow")
r=X.cross_dataset_aggregate(cust2,orders,c2,group_by=["region"],aggregations=[{"column":"amount","fn":"sum","name":"rev"}],fact_side="right")
print("cross agg left-join orphan:",r.frame.to_dict("records"))
# observed cardinality
rep=validate_relationship(cust,orders,c); print("observed card",rep.observed_cardinality, rep.is_valid)
# join row counts
j=X.apply_join(cust,orders,X.join_tables_operation(left_on=["cid"],right_on=["cid"],how="inner"))
print("join rows",j.output_row_count,"ref",len(cust.merge(orders,on="cid")),"matched_row_count",j.matched_row_count)
# key dtype int vs float join
o2=orders.assign(cid=orders.cid.astype(float)+np.array([0,0,0,0.0]))
print("join int/float rows", X.apply_join(cust,o2,X.join_tables_operation(left_on=["cid"],right_on=["cid"])).output_row_count)
# financial: missing group key
f=pd.DataFrame({"t":pd.to_datetime(["2024-01-05","2024-01-06","2024-01-07"]),"region":["N",None,"N"],"rev":[100.,1000,100],"cost":[50.,50,50]})
r=T.financial_trend(f,time_column="t",frequency="month",revenue_column="rev",cost_column="cost",group_by=["region"])
print("financial NaN group key:",r.table.to_dict("records"),"incomplete",r.incomplete_periods,"agg warnings",r.aggregation.warnings, "agg metrics", dict(r.aggregation.metrics))
# financial precision
f=pd.DataFrame({"t":pd.to_datetime(["2024-01-01"]*10),"rev":[0.1]*10,"cost":[0.0]*10})
r=T.financial_trend(f,time_column="t",frequency="month",revenue_column="rev",cost_column="cost")
print("financial 10x0.10:",repr(r.table.revenue.iloc[0]), "exact 1.0")
f=pd.DataFrame({"t":pd.to_datetime(["2024-01-01"]*2),"rev":np.array([2**53,1],dtype="int64"),"cost":[0,0]})
r=T.financial_trend(f,time_column="t",frequency="month",revenue_column="rev",cost_column="cost")
print("financial int64 2^53+1:",repr(r.table.revenue.iloc[0]),"exact",2**53+1)
# financial: negative revenue ratio
f=pd.DataFrame({"t":pd.to_datetime(["2024-01-01"]),"rev":[-100.],"cost":[50.]})
r=T.financial_trend(f,time_column="t",frequency="month",revenue_column="rev",cost_column="cost"); print("neg revenue ratio",r.table.margin_ratio.iloc[0], r.negative_revenue_rows)
