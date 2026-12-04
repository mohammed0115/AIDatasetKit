"""P1 trust boundary and privacy. Synthetic data only. Prints FILE first."""
from __future__ import annotations

import copy
import gc
import json
import pickle

import pandas as pd

import aidatasetkit

print("FILE", aidatasetkit.__file__)

from aidatasetkit.contracts.relationship import (
    RelationshipContract,
    RelationshipValidationReport,
    validate_relationship,
)
from aidatasetkit.evidence.agent_context import result_payload
from aidatasetkit.evidence.context_builder import (
    RelationshipEvidence,
    build_analytical_context,
    derive_relationship_kind,
    issue_relationship_evidence,
)


def kind_of(payload) -> str:
    try:
        return str(derive_relationship_kind(payload))
    except Exception as error:
        return type(error).__name__ + " " + str(error).splitlines()[0][:160]


def section(name: str) -> None:
    print(f"\n== {name}")


left = pd.DataFrame({"id": [1, 2], "v": [10, 20]})
right = pd.DataFrame({"id": [1, 2], "v": [3, 4]})
contract = RelationshipContract(left_on=("id",), right_on=("id",), cardinality="one_to_one")
report = validate_relationship(left, right, contract)
print("REPORT_STATUS", report.status, "PROJECTED", report.projected_join_rows)

section("issued report")
print("REPORT", kind_of(report))
print("TO_DICT", kind_of(report.to_dict()))
print("JSON", kind_of(json.loads(json.dumps(report.to_dict()))))
print("COPY", kind_of(copy.copy(report)))
try:
    print("DEEPCOPY", kind_of(copy.deepcopy(report)))
except Exception as error:
    print("DEEPCOPY", type(error).__name__, str(error).splitlines()[0][:160])
try:
    print("PICKLE", kind_of(pickle.loads(pickle.dumps(report))))
except Exception as error:
    print("PICKLE", type(error).__name__, str(error).splitlines()[0][:160])

section("subclass and setattr")


class Fake(RelationshipValidationReport):
    pass


try:
    forged = Fake(**{field: getattr(report, field) for field in report.__dataclass_fields__})
    print("SUBCLASS", kind_of(forged), "ISSUED_TYPE", type(forged).__name__)
except Exception as error:
    print("SUBCLASS", type(error).__name__, str(error).splitlines()[0][:160])

mutated = validate_relationship(left, right, contract)
try:
    object.__setattr__(mutated, "projected_join_rows", 999)
    object.__setattr__(mutated, "matched_key_count", 999)
    print("SETATTR", kind_of(mutated), "ROWS", mutated.projected_join_rows)
except Exception as error:
    print("SETATTR", type(error).__name__, str(error).splitlines()[0][:160])

section("relationship evidence")
payload = {
    "verified": [report.to_dict()],
    "rejected": [],
    "candidates": [],
    "unverifiable": [],
}
issued = issue_relationship_evidence(payload)
print("ISSUED", kind_of(issued))
print("DICT_COPY", kind_of(dict(issued)))
edited = issue_relationship_evidence(payload)
edited["verified"] = []
edited["candidates"] = [{"kind": "candidate_relationship"}]
print("EDIT_NO_DIGEST", kind_of(edited))
rewritten = issue_relationship_evidence(payload)
rewritten["verified"] = [report.to_dict()]
rewritten["notes"] = ["forged narrative about other frames"]
from aidatasetkit.evidence.context_builder import _payload_digest

rewritten._issued_digest = _payload_digest(rewritten)
print("EDIT_AND_REDIGEST", kind_of(rewritten))

section("id reuse")
temporary = validate_relationship(left, right, contract)
old_id = id(temporary)
del temporary
gc.collect()
print("OLD_STILL_ISSUED", old_id)
hand = {
    "status": "verified",
    "kind": "relationship_validation",
    "contract": contract.to_dict(),
    "declared_cardinality": "one_to_one",
    "observed_cardinality": "one_to_one",
    "left_row_count": 2,
    "right_row_count": 2,
    "left_unique_keys": 2,
    "right_unique_keys": 2,
    "left_duplicate_key_rows": 0,
    "right_duplicate_key_rows": 0,
    "left_null_key_rows": 0,
    "right_null_key_rows": 0,
    "matched_key_count": 2,
    "left_orphan_rows": 0,
    "right_orphan_rows": 0,
    "projected_join_rows": 2,
    "violations": [],
}
print("HAND_DICT", kind_of(hand))

section("privacy")
ID11 = 12345678901


class Holder:
    def __init__(self, frame, evidence=None):
        self.frame = frame
        self._evidence = evidence or {}

    def to_dict(self):
        return {"operation_id": "probe", **self._evidence}


def dump(value) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


payload = result_payload(Holder(pd.DataFrame({"revenue": [12.5, float(ID11)]})))
text = dump(payload)
print("ID_IN_MEASURE", str(ID11) in text, "SMALL", payload["results"][0]["revenue"])

payload = result_payload(
    Holder(
        pd.DataFrame({"revenue": [12.5, ID11]}),
        {"note": f"largest {ID11}", "nested": {"max": ID11}},
    )
)
print("ID_IN_EVIDENCE_TEXT", str(ID11) in dump(payload))

ctx = build_analytical_context(
    statistics={"summary": f"largest value {ID11}", "mean": 3.5, "email": "a@b.co"}
)
blob = dump(ctx.sections["statistics"].to_dict())
print("ID_IN_OTHER_SECTION", str(ID11) in blob)
print("EMAIL_IN_SECTION", "a@b.co" in blob)
print("MEAN_KEPT", ctx.sections["statistics"].payload.get("mean"))

for key, name in (
    ("arabic_name", "لينا أحمد"),
    ("name", "سارة"),
    ("fullName", "Lina Ahmed"),
    ("اسم", "خالد"),
    ("column_name", "revenue"),
):
    ctx = build_analytical_context(statistics={key: name, "mean": 3.5})
    blob = dump(ctx.sections["statistics"].payload)
    print("KEY", key, "NAME_PRESENT", name in blob, "MEAN", ctx.sections["statistics"].payload.get("mean"))

eight = result_payload(Holder(pd.DataFrame({"revenue": [12.5, 12345678.0]})))
print("EIGHT_DIGIT_PRESENT", "12345678" in dump(eight))
arabic_digits = "٠١٢٣٤٥٦٧٨٩١"
ctx = build_analytical_context(statistics={"note": f"id {arabic_digits}"})
print("ARABIC_INDIC_PRESENT", arabic_digits in dump(ctx.sections["statistics"].payload))
phone = "+249 912 345 678"
ctx = build_analytical_context(warnings=(f"call {phone}",))
print("PHONE_IN_WARNING", phone in dump(ctx.to_dict()) if hasattr(ctx, "to_dict") else phone in dump(ctx))
