"""Several datasets: verify a relationship, aggregate without double counting."""

from _data import customers, orders

from aidatasetkit.contracts import Cardinality, RelationshipContract, validate_relationship
from aidatasetkit.transform import cross_dataset_aggregate

facts, people = orders(), customers()
contract = RelationshipContract(left_on=("customer_id",), right_on=("customer_id",),
                                cardinality=Cardinality.ONE_TO_MANY, how="inner",
                                duplicate_keys="allow")
report = validate_relationship(people, facts, contract)
print("relationship", report.status.value, "observed", report.observed_cardinality)

by_region = cross_dataset_aggregate(
    people[["customer_id", "region"]], facts[["customer_id", "revenue"]], contract,
    group_by=["region"], aggregations=[{"column": "revenue", "fn": "sum", "name": "revenue"}],
    fact_side="right",
).frame
print(by_region)
assert abs(by_region["revenue"].sum() - facts["revenue"].sum()) < 1e-6  # no double counting
