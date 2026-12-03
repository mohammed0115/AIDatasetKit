"""Dashboard export + facade run records with synthetic PII."""
import json, tempfile, pathlib
import pandas as pd
from aidatasetkit.visualization.dashboard import _panel, build_dashboard, export_dashboard_json, panel_from_frequencies
from aidatasetkit.transform import multi_value_frequencies
from aidatasetkit.facade import AIDataFacade
C = ["dash.canary@example.test", "NID-CANARY-DASH-9", "series.canary@example.test"]
# 1. generic table panel: string value columns are allowed for kind="table"
df = pd.DataFrame({"email":[C[0],"x@example.test"],"national_id":[C[1],"NID-2"],"n":[1,2]})
p = _panel(df, panel_id="p1", title="t", kind="table", x="email", y=("national_id","n"), units=None, source={})
d = build_dashboard("demo", [p]); out = pathlib.Path(tempfile.mkdtemp())/"d.json"
export_dashboard_json(d, out); txt = out.read_text(encoding="utf-8")
print("dashboard table panel leaks email:", C[0] in txt, " national id:", C[1] in txt)
# 2. frequencies panel over a PII-ish category column (value column = the categories themselves)
f = pd.DataFrame({"contact":[C[0], C[0], "z@example.test"], "g":["a","a","b"]})
mv = multi_value_frequencies(f, "contact")
dp = build_dashboard("freq", [panel_from_frequencies(mv, panel_id="f", title="f")])
print("frequency panel exports category values verbatim (email):", C[0] in dp.to_json())
# 3. series column
d3 = pd.DataFrame({"period":["2024-01","2024-02"],"who":[C[2],C[2]],"v":[1.0,2.0]})
p3 = _panel(d3, panel_id="s", title="t", kind="line", x="period", y=("v",), units=None, source={}, series="who")
print("series column leaks:", C[2] in build_dashboard("s",[p3]).to_json())
# 4. free-text title / notes unvalidated
print("title/notes free text kept:", "title-canary@example.test" in build_dashboard("title-canary@example.test",[p3],notes=["n-canary@example.test"]).to_json())

# 5. run record: parameters / errors
fac = AIDataFacade(target="y")
fr = pd.DataFrame({"email":["err.canary@example.test"], "y":[1]})
from aidatasetkit.transform import filter_rows_operation, cast_columns_operation, derive_column_operation
for label, op in (("filter literal", filter_rows_operation([{"column":"email","op":"eq","value":"filter.canary@example.test"}])),
                  ("cast bad", cast_columns_operation([{"column":"email","to":"integer"}])),):
    try:
        r = fac.transform(fr, op); print(label,"ok")
    except Exception as e: print(label,"raised",type(e).__name__, str(e)[:150])
try:
    fac.transform(fr, filter_rows_operation([{"column":"nope.canary@example.test","op":"eq","value":1}]))
except Exception as e: print("missing-col raised:", type(e).__name__, str(e)[:160])
rec = json.dumps(fac.run_record().to_dict(), ensure_ascii=False)
for c in ("filter.canary@example.test","err.canary@example.test","nope.canary@example.test"):
    print("run_record contains", c, ":", c in rec)
print(rec[:900])
# 6. build_analytical_context record parameters
fac.build_analytical_context(statistics={"email":"ctx.canary@example.test"}, redact_values=False)
print("run_record after context (redact_values=False):", json.dumps(fac.run_record().to_dict()["operations"][-1])[:300])
