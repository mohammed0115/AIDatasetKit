"""RV3-002: rewriting the issued digest keeps a forged payload verified.

Expected: an edited payload is candidate_relationship.
Observed: after _issued_digest is recomputed, it is verified_relationship.
A plain edit, without touching the digest, is candidate_relationship.
"""
import pandas as pd

import aidatasetkit

print("FILE", aidatasetkit.__file__)
from aidatasetkit.contracts.relationship import RelationshipContract, validate_relationship
from aidatasetkit.evidence.context_builder import (
    _payload_digest,
    derive_relationship_kind,
    issue_relationship_evidence,
)

left = pd.DataFrame({"id": [1, 2], "v": [10, 20]})
right = pd.DataFrame({"id": [1, 2], "v": [3, 4]})
contract = RelationshipContract(left_on=("id",), right_on=("id",), cardinality="one_to_one")
report = validate_relationship(left, right, contract)
issued = issue_relationship_evidence({"verified": [report.to_dict()], "candidates": []})
print("BEFORE", derive_relationship_kind(issued))
issued["verified"] = [report.to_dict() | {"projected_join_rows": 999, "matched_key_count": 999}]
issued["notes"] = ["these counts were not produced by validate_relationship"]
print("EDIT_ONLY", derive_relationship_kind(issued))
issued._issued_digest = _payload_digest(issued)
print("EXPECTED", "candidate_relationship")
print("OBSERVED", derive_relationship_kind(issued))
print("FORGED_ROWS", issued["verified"][0]["projected_join_rows"])
