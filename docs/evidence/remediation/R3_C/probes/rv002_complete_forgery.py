"""CTO-039 A: a COMPLETE report (a real to_dict()) passed as plain data, and a JSON round trip."""
from __future__ import annotations

import json

import pandas as pd

from aidatasetkit.contracts.relationship import Cardinality, RelationshipContract, validate_relationship
from aidatasetkit.evidence import build_analytical_context

left = pd.DataFrame({"k": [1, 2]})
right = pd.DataFrame({"k": [1, 2, 2]})
contract = RelationshipContract(left_on=("k",), right_on=("k",), cardinality=Cardinality.ONE_TO_MANY)
report = validate_relationship(left, right, contract)
for label, value in [("report object", report), ("to_dict() as plain dict", report.to_dict()),
                     ("JSON round trip", json.loads(json.dumps(report.to_dict())))]:
    kind = build_analytical_context(relationships=value).sections["relationships"].kind.value
    print(f"{label:28s} -> {kind}")
