import zipfile, tempfile, pathlib, re, shutil
import openpyxl
from aidatasetkit.ingestion import load_table, IngestionLimits
d = pathlib.Path(tempfile.mkdtemp())
wb = openpyxl.Workbook(); ws = wb.active; ws.append(["id","amt"])
for i in range(5000): ws.append([i, i*1.5])
wb.save(d/"honest.xlsx")
def forge(src, dst, dim):
    with zipfile.ZipFile(src) as zi, zipfile.ZipFile(dst,"w",zipfile.ZIP_DEFLATED) as zo:
        for it in zi.infolist():
            data = zi.read(it.filename)
            if it.filename == "xl/worksheets/sheet1.xml":
                s = data.decode(); print("original dimension:", re.search(r'<dimension[^>]*>', s).group(0))
                s = re.sub(r'<dimension ref="[^"]*"', f'<dimension ref="{dim}"', s); data = s.encode()
            zo.writestr(it, data)
forge(d/"honest.xlsx", d/"forged_A1B2.xlsx", "A1:B2")
forge(d/"honest.xlsx", d/"forged_A1A1.xlsx", "A1")
lim = IngestionLimits(max_rows=100)
for name in ("honest","forged_A1B2","forged_A1A1"):
    try:
        t = load_table(d/f"{name}.xlsx", limits=lim); print(name, "max_rows=100 -> LOADED rows:", len(t.frame), "cols:", list(t.frame.columns), "| metadata rows:", getattr(t.metadata,'row_count',None))
    except Exception as e: print(name, "max_rows=100 ->", type(e).__name__, str(e)[:90])
for name in ("honest","forged_A1B2"):
    t = load_table(d/f"{name}.xlsx"); print(name, "default limits rows:", len(t.frame))
# does the audit/metadata warn about truncation?
t = load_table(d/"forged_A1B2.xlsx"); print("warnings/notes:", getattr(t.metadata,"notes",None), getattr(t.metadata,"warnings",None))
