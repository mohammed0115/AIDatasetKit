"""R1-B supplement to p_ai001_entrypoints.py (NEW-PRIV-001, empty-frame row).

The frozen audit probe prints ``payload["verified"][0]`` or ``payload["rejected"][0]``
for the empty-frame case; after the fix a vacuous (EMPTY_VALID) validation is filed
under ``unverifiable`` instead, so that probe line raises IndexError after the kind
is computed. This script reproduces the same case and prints where it is filed.
Synthetic, empty frames only.
"""
import pandas as pd
from aidatasetkit.contracts import Cardinality, RelationshipContract
from aidatasetkit.evidence import build_analytical_context, build_multi_dataset_context
from aidatasetkit.evidence.agent_context import DeclaredRelationship, relationship_payload

e1 = pd.DataFrame({"cust": pd.Series([], dtype="int64")})
e2 = pd.DataFrame({"cust": pd.Series([], dtype="int64")})
rel = [DeclaredRelationship("a", "b", RelationshipContract(
    left_on=("cust",), right_on=("cust",), cardinality=Cardinality.ONE_TO_ONE))]
payload, kind = relationship_payload({"a": e1, "b": e2}, rel, discover=False)
print("relationship_payload declared 1:1 on two EMPTY frames ->", kind.value,
      "| verified:", len(payload["verified"]), "rejected:", len(payload["rejected"]),
      "unverifiable:", [e["status"] for e in payload["unverifiable"]])
print("generic builder on that payload ->",
      build_analytical_context(relationships=payload).sections["relationships"].kind.value)
print("build_multi_dataset_context on the same frames ->",
      build_multi_dataset_context({"a": e1, "b": e2}, relationships=rel, discover=False)
      .sections["relationships"].kind.value)
override = build_analytical_context(relationships=payload,
                                    section_kind={"relationships": "verified_relationship"})
print("override verified_relationship ->", override.sections["relationships"].kind.value,
      "|", override.sections["relationships"].limitations[0][:60])
