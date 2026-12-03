"""AI-001: every builder / entry point that can label the relationships section.

Oracle: the payload's own per-entry kind ("candidate_relationship" in DiscoveryReport
entries; relationship_payload's 'verified'/'candidates' lists). A section labelled
verified_relationship must contain only validated entries.
"""
import pandas as pd
from aidatasetkit.contracts import discover_relationships, RelationshipContract, Cardinality, promote_candidate_to_verified
from aidatasetkit.evidence import build_analytical_context, build_multi_dataset_context
from aidatasetkit.evidence.agent_context import relationship_payload, DeclaredRelationship
from aidatasetkit.facade import AIDataFacade

a = pd.DataFrame({"cust": [1, 2, 3, 4], "v": [1, 2, 3, 4]})
b = pd.DataFrame({"cust": [1, 2, 2, 3], "w": [5, 6, 7, 8]})
ds = {"a": a, "b": b}
rep = discover_relationships(ds)
print("discovery candidate kinds:", [c.kind.value for c in rep.candidates])
fac = AIDataFacade(task="clustering")

def kind(ctx): return ctx.sections["relationships"].kind.value
cases = [
    ("generic(relationships=DiscoveryReport)", lambda: build_analytical_context(relationships=rep)),
    ("generic(relationships=DiscoveryReport.to_dict())", lambda: build_analytical_context(relationships=rep.to_dict())),
    ("generic(relationships={'candidates':[...]})", lambda: build_analytical_context(relationships={"candidates": [c.to_dict() for c in rep.candidates]})),
    ("generic(relationships=relationship_payload(...)[0]) candidates-only payload",
     lambda: build_analytical_context(relationships=relationship_payload(ds)[0])),
    ("generic(relationships={}) empty mapping", lambda: build_analytical_context(relationships={})),
    ("facade.build_analytical_context(relationships=DiscoveryReport)", lambda: fac.build_analytical_context(relationships=rep)),
    ("facade.discover_relationships -> facade.build_analytical_context", lambda: fac.build_analytical_context(relationships=fac.discover_relationships(ds))),
    ("build_multi_dataset_context(ds)", lambda: build_multi_dataset_context(ds)),
    ("facade.build_multi_dataset_context(ds)", lambda: fac.build_multi_dataset_context(ds)),
    ("multi with section_kind override verified (owned by fn)", lambda: build_multi_dataset_context(ds, section_kind={"relationships": "verified_relationship"})),
]
for label, fn in cases:
    try:
        print(f"{label:80s} -> {kind(fn())}")
    except Exception as e:
        print(f"{label:80s} -> {type(e).__name__}: {e}")

# declared contracts through relationship_payload
ok = DeclaredRelationship("a", "b", RelationshipContract(left_on=("cust",), right_on=("cust",), cardinality=Cardinality.ONE_TO_MANY, duplicate_keys="allow"))
bad = DeclaredRelationship("a", "b", RelationshipContract(left_on=("cust",), right_on=("cust",), cardinality=Cardinality.ONE_TO_ONE))
for label, rels in (("declared valid 1:N, no discovery", [ok]), ("declared valid 1:N + discovery on", None), ("declared failing 1:1 only (rejected-only)", [bad])):
    payload, k = relationship_payload(ds, rels if rels is not None else [ok], discover=rels is None)
    print(f"relationship_payload {label:45s} -> {k.value}; verified={len(payload['verified'])} rejected={len(payload['rejected'])} candidates={len(payload['candidates'])}")
e1 = pd.DataFrame({"cust": pd.Series([], dtype="int64")}); e2 = pd.DataFrame({"cust": pd.Series([], dtype="int64")})
try:
    payload, k = relationship_payload({"a": e1, "b": e2}, [DeclaredRelationship("a", "b", RelationshipContract(left_on=("cust",), right_on=("cust",), cardinality=Cardinality.ONE_TO_ONE))], discover=False)
    print("relationship_payload declared 1:1 on two EMPTY frames ->", k.value, "| status:", payload["verified"][0].get("status") if payload["verified"] else payload["rejected"][0].get("status"))
except Exception as e:
    print("empty frames:", type(e).__name__, e)

# promote: explicit, validated, returns enum only; candidate object unchanged
c0 = rep.candidates[0]
print("promote (inferred cardinality):", promote_candidate_to_verified(a, b, c0).value, "| candidate still:", c0.kind.value)
print("promote (caller passes MANY_TO_MANY):", promote_candidate_to_verified(a, b, c0, cardinality=Cardinality.MANY_TO_MANY).value)
b_dup = pd.DataFrame({"cust": [1, 1, 2, 9], "w": [1, 2, 3, 4]})
a_dup = pd.DataFrame({"cust": [1, 1, 2, 3], "v": [1, 2, 3, 4]})
r2 = discover_relationships({"a": a_dup, "b": b_dup})
if r2.candidates:
    print("promote on M:N data with inferred cardinality", r2.candidates[0].candidate_cardinality, "->", promote_candidate_to_verified(a_dup, b_dup, r2.candidates[0]).value)
