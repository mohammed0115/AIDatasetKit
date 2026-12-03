"""A bounded, redacted analytical context for an AI agent (no network, no LLM)."""

import json

from _data import customers, orders

from aidatasetkit.contracts import Cardinality, RelationshipContract
from aidatasetkit.evidence import (
    DeclaredRelationship,
    build_multi_dataset_context,
    result_payload,
)
from aidatasetkit.trends import compare_segments, financial_trend

facts, people = orders(), customers()
fin = financial_trend(facts, time_column="ordered_at", frequency="quarter",
                      revenue_column="revenue", cost_column="cost")
channels = compare_segments(facts, segment_column="channel", segment_a="web",
                            segment_b="store", value_columns=["revenue"])
contract = RelationshipContract(left_on=("customer_id",), right_on=("customer_id",),
                                cardinality=Cardinality.MANY_TO_ONE, duplicate_keys="allow")
context = build_multi_dataset_context(
    {"orders": facts, "customers": people},
    relationships=[DeclaredRelationship("orders", "customers", contract)],
    temporal=result_payload(fin),
    comparisons=result_payload(channels),
)
doc = context.to_dict()
for key, section in doc["sections"].items():
    print(f"{key:20} {section['status']:8} {section['kind']}")
print(doc["truth_notes"][0])
print("bytes", len(json.dumps(doc)))
assert doc["sections"]["relationships"]["kind"] == "verified_relationship"
