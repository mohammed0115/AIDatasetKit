"""CTO-036 §8: synthetic-PII matrix through result_payload and every AI-context entry point.

Synthetic data only (example.test domain, NID-CANARY-*, +000 numbers). Oracle: plain
substring search of the canonical JSON the library emits (context.to_json / json.dumps).
"""
import json, subprocess, sys, tempfile, pathlib
import pandas as pd
from aidatasetkit.evidence import build_analytical_context, build_multi_dataset_context, result_payload
from aidatasetkit.facade import AIDataFacade
from aidatasetkit.transform import TransformPipeline, group_aggregate_operation, multi_value_frequencies
from aidatasetkit.trends import aggregate_by_period
from aidatasetkit.trends.segment_compare import compare_segments
from aidatasetkit.visualization.dashboard import build_dashboard, panel_from_temporal

def ctx_json(ctx):
    return ctx.to_json() if hasattr(ctx, "to_json") else json.dumps(ctx.to_dict(), ensure_ascii=False)

# ---------------------------------------------------------------- A. column-name matrix
CAN = {  # column name -> synthetic value (str) ; numeric ones handled below
    "email": "a1.canary@example.test",            # exact sensitive key (control)
    "EMAIL": "a2.canary@example.test",            # mixed/upper case of exact key
    "Email": "a3.canary@example.test",
    "mail": "a4.canary@example.test",
    "e_mail": "a5.canary@example.test",
    "E-Mail": "a6.canary@example.test",
    "Email Address": "a7.canary@example.test",
    "user_email": "a8.canary@example.test",
    "البريد الإلكتروني": "a9.canary@example.test",
    "phone": "+000-555-0001",                     # exact sensitive key (control)
    "Phone": "+000-555-0002",
    "mobile": "+000-555-0003",
    "msisdn": "+000-555-0004",
    "phone_number": "+000-555-0005",
    "الجوال": "+000-555-0006",
    "ssn": "SSN-CANARY-0001",                     # exact sensitive key (control)
    "SSN": "SSN-CANARY-0002",
    "nid": "NID-CANARY-0003",
    "national_id": "NID-CANARY-0004",
    "NationalID": "NID-CANARY-0005",
    "رقم الهوية": "NID-CANARY-0006",
    "customer_name": "Canary Personname-0007",
    "notes": "free text with a8x.canary@example.test inside",   # PII inside unrecognised field
    "zz_field": "NID-CANARY-0009-unrecognised",
}
NUMERIC = {"ssn_num": 900000001, "phone_num": 9665550010, "nid_num": 1012345011}
row = dict(CAN)
frame = pd.DataFrame([row])
# numeric PII under exact sensitive keys and under alt names
frame2 = pd.DataFrame([{"phone": NUMERIC["phone_num"], "ssn": NUMERIC["ssn_num"], "nid": NUMERIC["nid_num"], "revenue": 10.5}])
# nested record / list / tuple cells
frame3 = pd.DataFrame([{"meta": {"contact": {"email": "n1.canary@example.test"}},
                        "tags": ["n2.canary@example.test"], "pair": ("n3.canary@example.test", 1),
                        "revenue": 1.0}])

class R:
    def __init__(self, f): self.frame = f
    def to_dict(self): return {"operation": "synthetic"}

def report(label, js, canaries):
    leaked = sorted(k for k, v in canaries.items() if str(v) in js)
    safe = sorted(k for k, v in canaries.items() if str(v) not in js)
    print(f"{label}: leaked {len(leaked)}/{len(canaries)}")
    print("   LEAKED:", leaked)
    print("   redacted/absent:", safe)

p1 = result_payload(R(frame))
for section in ("statistics", "temporal", "forecasts", "segments", "comparisons", "relationships"):
    js = ctx_json(build_analytical_context(**{section: p1}))
    report(f"A1 result_payload -> build_analytical_context({section}=..., redact_values default)", js, CAN)
report("A2 facade.build_analytical_context(statistics=result_payload)",
       ctx_json(AIDataFacade(task="clustering").build_analytical_context(statistics=p1)), CAN)
ds = {"x": pd.DataFrame({"k": [1, 2]}), "y": pd.DataFrame({"k": [1, 2]})}
report("A3 build_multi_dataset_context(..., statistics=result_payload)",
       ctx_json(build_multi_dataset_context(ds, statistics=p1)), CAN)
report("A4 numeric PII under phone/ssn/nid", ctx_json(build_analytical_context(statistics=result_payload(R(frame2)))),
       {"phone_num": NUMERIC["phone_num"], "ssn_num": NUMERIC["ssn_num"], "nid_num": NUMERIC["nid_num"]})
js3 = ctx_json(build_analytical_context(statistics=result_payload(R(frame3))))
report("A5 nested dict / list / tuple cells", js3,
       {"nested_dict": "n1.canary@example.test", "list_cell": "n2.canary@example.test", "tuple_cell": "n3.canary@example.test"})
print("   column names exported in result_columns:", "البريد الإلكتروني" in ctx_json(build_analytical_context(statistics=p1)))

# ---------------------------------------------------------------- B. direct mapping payloads (no result_payload)
direct = {
    "EMAIL": "b1.canary@example.test",                       # case variant of exact key
    "contacts": [{"Mail": "b2.canary@example.test"}],
    "nested": {"deeper": {"email": "b3.canary@example.test"}},   # exact key deep down (control)
    "values_tuple": {"values": ("b4.canary@example.test",)},     # tuple under sensitive key
    "phone": 9665550099,                                      # number under exact key
    "الجوال": "+000-555-0098",
}
jsd = ctx_json(build_analytical_context(statistics=direct))
report("B direct mapping payload", jsd, {"EMAIL": "b1.canary", "Mail_in_list": "b2.canary", "deep_email": "b3.canary",
                                          "tuple_values": "b4.canary", "phone_number_value": "9665550099",
                                          "arabic_mobile": "+000-555-0098"})
jsoff = ctx_json(build_analytical_context(statistics=direct, redact_values=False))
print("B' redact_values=False keeps everything (expected):", "b3.canary" in jsoff)

# ---------------------------------------------------------------- C. realistic producers grouped by a PII column
people = pd.DataFrame({
    "mail": [f"c{i}.canary@example.test" for i in range(4)] * 3,
    "الجوال": [f"+000-555-1{i:03d}" for i in range(4)] * 3,
    "date": pd.to_datetime(["2024-01-05"] * 4 + ["2024-02-05"] * 4 + ["2024-03-05"] * 4),
    "amount": [float(i) for i in range(12)],
})
ga = TransformPipeline().run(people, [group_aggregate_operation(["mail"], [{"column": "amount", "fn": "sum", "name": "total"}])])
js = ctx_json(build_analytical_context(comparisons=result_payload(ga)))
print("C1 group_aggregate by 'mail' -> result_payload -> context: leaked e-mails:", sum(f"c{i}.canary" in js for i in range(4)), "of 4")
tr = aggregate_by_period(people, time_column="date", frequency="month", aggregations=[{"column": "amount", "fn": "sum", "name": "total"}], group_by=["الجوال"])
js = ctx_json(build_analytical_context(temporal=result_payload(tr)))
print("C2 aggregate_by_period group_by Arabic phone column -> context: leaked phones:", sum(f"+000-555-1{i:03d}" in js for i in range(4)), "of 4")
js_td = ctx_json(build_analytical_context(temporal=tr))
print("C2' same result passed WITHOUT result_payload (to_dict only): leaked phones:", sum(f"+000-555-1{i:03d}" in js_td for i in range(4)), "of 4")
sc = compare_segments(people, segment_column="mail", segment_a="c0.canary@example.test", segment_b="c1.canary@example.test", value_columns=["amount"])
js = ctx_json(build_analytical_context(comparisons=result_payload(sc)))
print("C3 compare_segments on 'mail' -> context: segment e-mails leaked:", ("c0.canary" in js, "c1.canary" in js))
mv = multi_value_frequencies(pd.DataFrame({"skills": ["py;sql", "py"]}), "skills")
js = ctx_json(build_analytical_context(statistics=result_payload(mv)))
print("C4 multi_value_frequencies (column named 'value'): skill text leaked:", '"py"' in js or '"sql"' in js)
dash = build_dashboard("d", [panel_from_temporal(tr, panel_id="p", title="t", value_columns=["total"])])
print("C5 dashboard panel_from_temporal grouped by Arabic phone column: phones in export:",
      sum(f"+000-555-1{i:03d}" in dash.to_json() for i in range(4)), "of 4")

# ---------------------------------------------------------------- D. multi-dataset discovery on a PII key
cust = pd.DataFrame({"email": [f"d{i}.canary@example.test" for i in range(6)], "seg": list("abcabc")})
orders = pd.DataFrame({"email": [f"d{i % 6}.canary@example.test" for i in range(12)], "amt": range(12)})
js = ctx_json(build_multi_dataset_context({"cust": cust, "orders": orders}))
print("D multi-dataset discovery on an e-mail key: key values in context:", any(f"d{i}.canary" in js for i in range(6)))

# ---------------------------------------------------------------- E. audit artifact section (CLI audit.json fed to context)
d = pathlib.Path(tempfile.mkdtemp())
lines = ["mail,رقم الهوية,amount,target"] + [f"e{i}.canary@example.test,NID-CANARY-E{i:03d},{i}.5,{i % 2}" for i in range(40)]
(d / "a.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
p = subprocess.run([sys.executable, "-W", "ignore", "-m", "aidatasetkit.cli.main", "audit", str(d / "a.csv"), "--output", str(d / "o"), "--target", "target"], capture_output=True, text=True)
audit_files = list((d / "o").rglob("audit.json"))
if audit_files:
    aud = json.loads(audit_files[0].read_text(encoding="utf-8"))
    js = ctx_json(build_analytical_context(audit=aud))
    print("E audit.json -> context(audit=...): e-mails", any(f"e{i}.canary" in js for i in range(40)),
          "| national IDs", any(f"NID-CANARY-E{i:03d}" in js for i in range(40)), "| CLI rc", p.returncode)
else:
    print("E no audit.json", p.returncode, p.stderr[-300:])

# ---------------------------------------------------------------- F. run records: do error messages echo cell values?
from aidatasetkit.transform import parse_dates_operation, map_categories_operation, cast_columns_operation
fac = AIDataFacade(task="clustering")
fr = pd.DataFrame({"mail": ["f1.canary@example.test", "f2.canary@example.test"], "y": [1, 2]})
for label, op in (("parse_dates", lambda: parse_dates_operation(["mail"], format="%Y-%m-%d")),
                  ("map_categories", lambda: map_categories_operation(["mail"], mapping={"zz": "q"})),
                  ("cast", lambda: cast_columns_operation([{"column": "mail", "to": "date"}]))):
    try:
        fac.transform(fr, op()); print("F", label, "ok (no error)")
    except Exception as e:
        print("F", label, type(e).__name__, "| message echoes value:", "canary" in str(e))
rr = json.dumps(fac.run_record().to_dict(), ensure_ascii=False)
print("F run_record contains any canary value:", "f1.canary" in rr or "f2.canary" in rr)
fac.build_analytical_context(statistics=p1)
rr = json.dumps(fac.run_record().to_dict(), ensure_ascii=False)
print("F run_record after context build stores payload values:", "a4.canary" in rr)
