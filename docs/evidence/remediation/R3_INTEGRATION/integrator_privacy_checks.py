"""CTO-039 §6: integrator's independent privacy checks for RV-001 / RV-003 (synthetic data only).
Oracle: substring search of the serialised payload for each synthetic secret; safe aggregates by hand."""
import json
import pandas as pd
import aidatasetkit
from aidatasetkit.evidence.agent_context import result_payload
from aidatasetkit.evidence.context_builder import build_analytical_context

print("aidatasetkit", aidatasetkit.__file__)
results = []
def check(label, ok, detail=""):
    results.append(ok); print(("PASS " if ok else "FAIL ") + label, detail)

class R:
    def __init__(self, frame, ev=None): self.frame, self._ev = frame, ev or {}
    def to_dict(self): return {"operation_id": "probe", **self._ev}

ID11 = 12345678901
# 1. long integer mixed into an inferred measure (the RV-001 case) and its float form
p = result_payload(R(pd.DataFrame({"revenue": [12.5, float(ID11)]})))
t = json.dumps(p)
check("RV-001 11-digit id withheld", str(ID11) not in t)
check("RV-001 small measure kept", p["results"][0]["revenue"] == 12.5)
# 2. id repeated in nested evidence and another section
p = result_payload(R(pd.DataFrame({"revenue": [12.5, ID11]}), {"top": {"max": ID11, "note": f"max was {ID11}"}}))
check("RV-001 id scrubbed from nested evidence", str(ID11) not in json.dumps(p))
ctx = build_analytical_context(statistics={"summary": f"largest value {ID11}", "mean": 3.5})
check("id inside text in another section", str(ID11) not in json.dumps(ctx.sections["statistics"].to_dict(), ensure_ascii=False))
# 3. string representations
for s in ("12345678901", "123-456-78901", "0912 345 678", "+249 912 345 678"):
    p = result_payload(R(pd.DataFrame({"code_text": [s, "x"]})))
    check(f"string id {s!r} withheld (non-numeric column)", s not in json.dumps(p))
# 4. declared measures keep large genuine totals
p = result_payload(R(pd.DataFrame({"revenue": [12.5, float(ID11)]})), column_roles={"revenue": "measure"})
check("declared measure keeps large total", p["results"][1]["revenue"] == float(ID11))
# 5. safe aggregates preserved
p = result_payload(R(pd.DataFrame({"total": [1500.25, 99999999.0, 123456789.5]})))
check("safe aggregates preserved", [r["total"] for r in p["results"]] == [1500.25, 99999999.0, 123456789.5])
# 6. names, Arabic and English, under unlisted keys
for key, name in (("arabic_name", "لينا أحمد"), ("display_name", "Lina Ahmed"), ("patron_name", "Omar Ali"), ("name", "سارة")):
    ctx = build_analytical_context(statistics={key: name, "mean": 3.5})
    payload = ctx.sections["statistics"].payload
    check(f"name under {key!r} withheld, mean kept", name not in json.dumps(payload, ensure_ascii=False) and payload["mean"] == 3.5)
for key in ("column_name", "metric_name", "test_name"):
    ctx = build_analytical_context(statistics={key: "revenue"})
    check(f"structural {key!r} kept", ctx.sections["statistics"].payload[key] == "revenue")
# 7. group labels digested by default
class G(R):
    group_columns = ("customer",)
p = result_payload(G(pd.DataFrame({"customer": ["Lina Ahmed", "Omar Ali"], "sales": [10.0, 20.0]})))
check("group labels digested", "Lina Ahmed" not in json.dumps(p) and [r["sales"] for r in p["results"]] == [10.0, 20.0])
# 8. documented limit: identifiers shorter than nine digits in an inferred measure stay clear
p = result_payload(R(pd.DataFrame({"revenue": [12.5, 12345678.0]})))
print("LIMIT (documented): 8-digit integer in an inferred measure exported:", "12345678" in json.dumps(p))
print(f"SUMMARY {sum(results)}/{len(results)} passed")
