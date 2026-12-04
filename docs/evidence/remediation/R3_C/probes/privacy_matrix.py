"""CTO-039 B: privacy follow-up matrix for RV-001 / RV-003 (synthetic values only).

Prints one line per case: whether the synthetic identifier text appears anywhere
in the serialized context / payload. Run with PYTHONPATH=<tree>.
"""
from __future__ import annotations

import json

import pandas as pd

from aidatasetkit.evidence import build_analytical_context
from aidatasetkit.evidence.agent_context import result_payload


class R:
    def __init__(self, frame, extra=None):
        self.frame = frame
        self.extra = extra or {}

    def to_dict(self):
        return {"operation_id": "probe", **self.extra}


def ctx_text(**kw):
    return json.dumps(build_analytical_context(**kw).to_dict(), ensure_ascii=False)


def show(label, text, secret):
    print(f"{label:60s} leaked={secret in text}")


ID = "12345678901"
# RV-001 family: result tables
show("int id in inferred measure", json.dumps(result_payload(R(pd.DataFrame({"revenue": [12.5, 12345678901]})))), ID)
show("8-digit id in inferred measure", json.dumps(result_payload(R(pd.DataFrame({"revenue": [12.5, 12345678]})))), "12345678")
show("id as text column", json.dumps(result_payload(R(pd.DataFrame({"g": ["a", ID], "revenue": [1.0, 2.0]})))), ID)
show("id with dashes as text", json.dumps(result_payload(R(pd.DataFrame({"g": ["a", "123-456-78901"], "revenue": [1.0, 2.0]})))), "123-456-78901")
show("id leading zeros text", json.dumps(result_payload(R(pd.DataFrame({"g": ["a", "0012345678901"], "revenue": [1.0, 2.0]})))), "0012345678901")
p = result_payload(R(pd.DataFrame({"revenue": [12.5, 12345678901]}), {"max_value": 12345678901, "nested": {"top": [12345678901.0]}}))
show("id repeated in evidence (int+float)", json.dumps(p), ID)
show("group label id (group column)", json.dumps(result_payload(R(pd.DataFrame({"customer": [ID, "98765432109"], "revenue": [1.0, 2.0]})))), ID)
# measure safety: aggregates must survive
p = result_payload(R(pd.DataFrame({"revenue": [12.5, 1500000.0, 250.25]})))
print("aggregates kept:", [r["revenue"] for r in p["results"]])
# RV-003 family: mapping redaction in context sections
show("name key arabic", ctx_text(statistics={"name": "لينا أحمد", "mean": 1.0}), "لينا")
show("customer_name english", ctx_text(statistics={"customer_name": "Lina Ahmed", "mean": 1.0}), "Lina Ahmed")
show("الاسم key", ctx_text(statistics={"الاسم": "لينا أحمد", "mean": 1.0}), "لينا")
show("nested name", ctx_text(statistics={"by": [{"owner": {"name": "Lina Ahmed"}}]}), "Lina Ahmed")
show("phone text under neutral key", ctx_text(statistics={"note": "call 0912345678"}), "0912345678")
show("id number under neutral key (int)", ctx_text(statistics={"top": 12345678901}), ID)
show("id under phone key (int)", ctx_text(statistics={"phone": 912345678}), "912345678")
show("id string under neutral key", ctx_text(statistics={"top": ID}), ID)
show("id repeated across sections", ctx_text(statistics={"phone": ID}, temporal={"label": ID}), ID)
show("email anywhere", ctx_text(segments={"label": "lina@example.test"}), "lina@example.test")
c = build_analytical_context(statistics={"mean": 3.5, "count": 120, "total": 1250000.75, "column_name": "revenue"})
print("statistics kept:", c.sections["statistics"].payload)
seg = R(pd.DataFrame({"customer": [ID, "98765432109"], "revenue": [1.0, 2.0]}))
show("table-withheld id repeated in another section", ctx_text(segments=seg, statistics={"top_customer": ID, "top": int(ID)}), ID)
show("table-withheld big int repeated in another section",
     ctx_text(segments=R(pd.DataFrame({"revenue": [12.5, 12345678901]})), comparisons={"best": 12345678901}), ID)
