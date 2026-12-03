import pandas as pd
from aidatasetkit.contracts import discover_relationships, RelationshipContract, Cardinality, validate_relationship, promote_candidate_to_verified
from aidatasetkit.evidence import build_analytical_context, build_multi_dataset_context
from aidatasetkit.evidence.agent_context import relationship_payload, DeclaredRelationship
from aidatasetkit.facade import AIDataFacade
a = pd.DataFrame({"cust":[1,2,3,4],"v":[1,2,3,4]}); b = pd.DataFrame({"cust":[1,2,2,3],"w":[5,6,7,8]})
ds = {"a":a,"b":b}
rep = discover_relationships(ds)
print("candidates:", len(rep.candidates), [c.kind.value for c in rep.candidates])
ctx = build_analytical_context(relationships=rep)
s = ctx.sections["relationships"]; print("generic builder default kind:", s.kind.value, s.status.value)
print("candidate kind inside payload:", {c["kind"] for c in s.payload["candidates"]})
ctx2 = build_multi_dataset_context(ds); print("multi:", ctx2.sections["relationships"].kind.value)
ctx3 = AIDataFacade(target="v").build_multi_dataset_context(ds); print("facade multi:", ctx3.sections["relationships"].kind.value)
ctx4 = AIDataFacade(target="v").build_analytical_context(relationships=rep); print("facade generic:", ctx4.sections["relationships"].kind.value)
# declared that fails -> rejected + candidates -> MIXED
bad = DeclaredRelationship("a","b",RelationshipContract(left_on=("cust",),right_on=("cust",),cardinality=Cardinality.ONE_TO_ONE))
print("declared failing 1:1 ->", build_multi_dataset_context(ds, relationships=[bad], discover=False).sections["relationships"].kind.value)
# caller override
ctx5 = build_multi_dataset_context(ds, section_kind={"relationships":"verified_relationship"}); print("override via section_kind in multi (owned by fn):", ctx5.sections["relationships"].kind.value)
ctx6 = build_analytical_context(relationships=rep, section_kind={"relationships":"verified_relationship"}); print("generic override:", ctx6.sections["relationships"].kind.value)
# promote: pure function, does it mutate / return only enum
c0 = rep.candidates[0]; print("promote returns:", promote_candidate_to_verified(a,b,c0), "candidate kind afterwards:", c0.kind.value)
# does promote verify with a caller-supplied cardinality weaker than reality?
print("promote w/ MANY_TO_MANY:", [n for n in dir(Cardinality) if n.isupper()], )
try:
    print(promote_candidate_to_verified(a,b,c0,cardinality=Cardinality.MANY_TO_MANY))
except Exception as e: print(type(e).__name__, e)
# candidate.kind frozen?
try: c0.kind = None
except Exception as e: print("mutate candidate:", type(e).__name__)
# grep for other relationships producers
