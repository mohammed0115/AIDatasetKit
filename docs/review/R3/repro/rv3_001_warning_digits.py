"""RV3-001: an 11-digit id in context warnings is not redacted.

Expected: the warning does not contain 12345678901.
Observed: it does. The same digits inside evidence text are redacted.
"""
import json

import pandas as pd

import aidatasetkit

print("FILE", aidatasetkit.__file__)
from aidatasetkit.evidence.agent_context import result_payload
from aidatasetkit.evidence.context_builder import build_analytical_context

IDENTIFIER = 12345678901


class Holder:
    def __init__(self, frame, evidence=None):
        self.frame = frame
        self._evidence = evidence or {}

    def to_dict(self):
        return {"operation_id": "probe", **self._evidence}


payload = result_payload(
    Holder(
        pd.DataFrame({"revenue": [12.5, float(IDENTIFIER)]}),
        {"note": f"largest {IDENTIFIER}"},
    )
)
print("EXPECTED_EVIDENCE", "redacted")
print("OBSERVED_EVIDENCE_LEAK", str(IDENTIFIER) in json.dumps(payload))
context = build_analytical_context(warnings=(f"call {IDENTIFIER}",), statistics={"mean": 3.5})
print("EXPECTED_WARNING", "redacted")
print("OBSERVED_WARNING", context.warnings)
print("MEAN_KEPT", context.sections["statistics"].payload.get("mean"))
