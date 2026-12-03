"""§14 Unicode/Arabic: Arabic column names and values through load -> profile -> transform/trends -> context
-> CSV/Excel/Markdown/dashboard export, plus NFC/NFD header pairs and bidi/zero-width characters.
Oracle: the original Python str objects (exact round-trip equality) and unicodedata."""
import json, pathlib, tempfile, unicodedata, warnings
import pandas as pd
from aidatasetkit.ingestion import load_table
from aidatasetkit.profiling import DataProfiler, DataQualityInspector
from aidatasetkit.trends import aggregate_by_period
from aidatasetkit.evidence import build_analytical_context, canonical_json
from aidatasetkit.evidence.agent_context import result_payload, build_multi_dataset_context
from aidatasetkit.visualization.exports import export_csv, export_excel, write_markdown_report
from aidatasetkit.visualization.dashboard import build_dashboard, export_dashboard_json, panel_from_temporal
tmp = pathlib.Path(tempfile.mkdtemp(prefix="cap-uni-"))

AR = {"t": "التاريخ", "city": "المدينة", "amt": "المبلغ_ر.س", "note": "ملاحظة"}
vals_city = ["الخرطوم", "أم درمان", "بحري‏", "جدة"]   # ‏ = RIGHT-TO-LEFT MARK inside a value
df = pd.DataFrame({AR["t"]: pd.date_range("2024-01-01", periods=8, freq="W"),
                   AR["city"]: vals_city * 2, AR["amt"]: [10.5, 20, 30, 40, 50, 60, 70, 80.25],
                   AR["note"]: ["نص", "", "١٢٣", "😀 emoji", "é", "é", "zero​width", None]})
src = tmp / "ar.csv"; df.to_csv(src, index=False, encoding="utf-8")
lt = load_table(src)
print("[load] headers round-trip:", list(lt.frame.columns) == list(df.columns), "| values round-trip (city):", lt.frame[AR["city"]].tolist() == df[AR["city"]].tolist())
p = DataProfiler().profile(lt.frame)
t = p.column(AR["note"]).text
oracle_lengths = [len(v) for v in df[AR["note"]] if isinstance(v, str)]
print("[profile] note text min/max:", (t.min_length, t.max_length), "oracle (code points):", (min(oracle_lengths), max(oracle_lengths)),
      "| distinct 'é' NFC vs NFD counted separately:", p.column(AR["note"]).unique_count if hasattr(p.column(AR["note"]), "unique_count") else "n/a")
q = DataQualityInspector().inspect(lt.frame)
print("[quality] codes:", sorted({i.code for i in q.issues}), "| finding columns are original Arabic names:", all(i.column in df.columns for i in q.issues if i.column))
tr = aggregate_by_period(lt.frame.assign(**{AR["t"]: pd.to_datetime(lt.frame[AR["t"]])}), time_column=AR["t"], frequency="month",
                         aggregations=[{"column": AR["amt"], "fn": "sum", "name": "الإجمالي"}], group_by=[AR["city"]])
print("[trends] output columns:", list(tr.frame.columns), "| RLM-bearing city kept distinct:", "بحري‏" in set(tr.frame[AR["city"]]))
payload = result_payload(tr)
ctx = build_analytical_context(temporal=payload, redact_values=False)
cj = canonical_json(ctx.to_dict()) if hasattr(ctx, "to_dict") else canonical_json(ctx)
cj_text = cj if isinstance(cj, str) else cj.decode("utf-8")
print("[context] Arabic column name literally present:", "الإجمالي" in cj_text, "| RLM preserved:", "‏" in cj_text or "\\u200f" in cj_text,
      "| deterministic:", cj_text == (canonical_json(build_analytical_context(temporal=result_payload(tr), redact_values=False, created_at=getattr(ctx, 'created_at', None)).to_dict()) if hasattr(ctx, "to_dict") else cj_text) or "created_at differs")
mctx = build_multi_dataset_context({"مبيعات": lt.frame, "مدن": pd.DataFrame({AR["city"]: vals_city})})
print("[multi-context] Arabic dataset names kept:", "مبيعات" in json.dumps(mctx.to_dict(), ensure_ascii=False))
export_csv(tr.frame, tmp / "out.csv")
back = pd.read_csv(tmp / "out.csv", encoding="utf-8")
print("[csv] header+values round-trip:", list(back.columns) == list(tr.frame.columns) and back[AR["city"]].tolist() == tr.frame[AR["city"]].astype(str).tolist(),
      "| file starts with UTF-8 BOM:", (tmp / "out.csv").read_bytes()[:3] == b"\xef\xbb\xbf")
try:
    export_excel(tr.frame, tmp / "out.xlsx")
    bx = pd.read_excel(tmp / "out.xlsx")
    print("[xlsx] header+values round-trip:", list(bx.columns) == list(tr.frame.columns) and bx[AR["city"]].tolist() == tr.frame[AR["city"]].tolist())
except Exception as e:
    print("[xlsx]", type(e).__name__, str(e)[:100])
write_markdown_report(tmp / "r.md", title="تقرير", sections=[("الملخص", "المبلغ الإجمالي")])
print("[markdown] Arabic preserved:", "تقرير" in (tmp / "r.md").read_text(encoding="utf-8"))
try:
    panel = panel_from_temporal(tr, panel_id="p1", title="الإيراد", value_columns=["الإجمالي"])
    d = build_dashboard("لوحة", [panel])
    er = export_dashboard_json(d, tmp / "d.json")
    raw = (tmp / "d.json").read_bytes()
    import hashlib
    sha = [a for a in er.assumptions if a.startswith("sha256=")][0].split("=")[1]
    print("[dashboard] Arabic preserved:", "لوحة" in raw.decode("utf-8"), "| recorded sha256 == hashlib(file bytes):", sha == hashlib.sha256(raw).hexdigest())
except Exception as e:
    print("[dashboard]", type(e).__name__, str(e)[:120])
# NFC/NFD and look-alike headers: two visually identical headers are accepted as distinct columns
nfc, nfd = unicodedata.normalize("NFC", "مُدير"), unicodedata.normalize("NFD", "مُدير")
e1, e2 = "é", unicodedata.normalize("NFD", "é")
r = load_table(pd.DataFrame({e1: [1, 2], e2: [3, 4]}))
print("[headers] NFC 'é' and NFD 'é' accepted as two columns:", len(r.frame.columns) == 2, "| Arabic NFC==NFD here:", nfc == nfd)
