"""AI-002 / SEC-008: PII in result tables through result_payload -> build_analytical_context."""
import json
import pandas as pd
from aidatasetkit.evidence import build_analytical_context, result_payload

CANARIES = {"email_lc":"alice.canary@example.test","email_mixed":"bob.canary@example.test",
 "email_ar":"carol.canary@example.test","nid":"NID-CANARY-111222","nid_ar":"NID-CANARY-ARAB-333",
 "phone_str":"+000-555-0101-CANARY","free":"free-text-canary-zzz","nested":"nested.canary@example.test",
 "unk":"unknown-field-canary-qqq"}
table = pd.DataFrame({
  "email": [CANARIES["email_lc"]], "E-Mail": [CANARIES["email_mixed"]],
  "البريد الإلكتروني": [CANARIES["email_ar"]], "national_id": [CANARIES["nid"]],
  "رقم الهوية": [CANARIES["nid_ar"]], "phone": [5550102],      # numeric phone under the 'phone' key
  "Phone": [CANARIES["phone_str"]], "notes": [CANARIES["free"]],
  "meta": [{"contact": {"email": CANARIES["nested"]}}], "zz_field": [CANARIES["unk"]],
  "revenue": [10.5],
})
class R:
    frame = table
    def to_dict(self): return {"operation":"demo","parameters":{"n":1}}
payload = result_payload(R())
def leaks(ctx_json):
    return {k: (v in ctx_json) for k, v in CANARIES.items()} | {"numeric_phone_5550102": "5550102" in ctx_json}
for label, section in (("statistics", dict(statistics=payload)), ("comparisons", dict(comparisons=payload)),
                       ("temporal", dict(temporal=payload)), ("relationships", dict(relationships=payload))):
    ctx = build_analytical_context(**section)   # default redact_values=True
    js = ctx.to_json() if hasattr(ctx, "to_json") else json.dumps(ctx.to_dict(), ensure_ascii=False)
    print("DEFAULT redact_values=True  section=%s ->"%label, json.dumps(leaks(js), ensure_ascii=False))
ctx = build_analytical_context(statistics=payload, redact_values=True)
rows = ctx.sections["statistics"].payload["results"]
print("row after redaction:", json.dumps(rows, ensure_ascii=False))
# also column names are emitted: result_columns
print("result_columns exported:", ctx.sections["statistics"].payload["result_columns"])
# Under 'rows' key (sensitive key) the whole list is blanked -> contrast
ctx2 = build_analytical_context(statistics={"rows":[{"email":CANARIES["email_lc"],"x":CANARIES["free"]}]})
print("payload under key 'rows':", json.dumps(ctx2.sections["statistics"].payload, ensure_ascii=False))
ctx3 = build_analytical_context(statistics={"results":[{"email":CANARIES["email_lc"],"x":CANARIES["free"]}]})
print("payload under key 'results' (what result_payload emits):", json.dumps(ctx3.sections["statistics"].payload, ensure_ascii=False))
# numeric-only sensitive keys
ctx4 = build_analytical_context(statistics={"phone":5550102,"values":[1.5,2.5],"max_value":99.5,"ssn":123456789,"email":["a@example.test"]})
print("numeric/list under sensitive keys:", json.dumps(ctx4.sections["statistics"].payload))
