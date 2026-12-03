import sys, time, resource, zipfile, re, io
from pathlib import Path
sys.path.insert(0, sys.argv[2])
import openpyxl
from aidatasetkit.ingestion import load_table
from aidatasetkit.ingestion.types import IngestionLimits
FX = Path(sys.argv[1]); mode = sys.argv[3]

def rewrite(src, dst, fn):
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "xl/worksheets/sheet1.xml":
                data = fn(data)
            zout.writestr(item, data)

if mode == "dim":
    wb = openpyxl.Workbook(); ws = wb.active
    ws.append(["id", "v"])
    for i in range(5000): ws.append([i, i*2])
    wb.save(FX/"honest.xlsx")
    rewrite(FX/"honest.xlsx", FX/"forged_dim.xlsx",
            lambda d: re.sub(rb'<dimension ref="[^"]+" ?/>', b'<dimension ref="A1:B2"/>', d))
    lim = IngestionLimits(max_rows=10, max_cells=100)
    for name in ("honest.xlsx", "forged_dim.xlsx"):
        try:
            r = load_table(FX/name, limits=lim); print(name, "LOADED shape", r.frame.shape, "with max_rows=10,max_cells=100")
        except Exception as e: print(name, type(e).__name__, str(e)[:150])
    # also: no dimension element at all
    rewrite(FX/"honest.xlsx", FX/"no_dim.xlsx", lambda d: re.sub(rb'<dimension ref="[^"]+" ?/>', b'', d))
    try:
        r = load_table(FX/"no_dim.xlsx", limits=lim); print("no_dim.xlsx LOADED shape", r.frame.shape)
    except Exception as e: print("no_dim.xlsx", type(e).__name__, str(e)[:150])
elif mode == "bomb":
    # one inline string cell of 400M chars, deflate-compressed; dimension honest (A1:A2)
    big = 400_000_000
    head = (b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            b'<dimension ref="A1:A2"/><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>h</t></is></c></row>'
            b'<row r="2"><c r="A2" t="inlineStr"><is><t>')
    tail = b'</t></is></c></row></sheetData></worksheet>'
    wb = openpyxl.Workbook(); wb.active["A1"] = "h"; wb.active["A2"] = "x"; wb.save(FX/"base.xlsx")
    with zipfile.ZipFile(FX/"base.xlsx") as zin, zipfile.ZipFile(FX/"bomb.xlsx", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zout:
        for item in zin.infolist():
            if item.filename == "xl/worksheets/sheet1.xml":
                with zout.open("xl/worksheets/sheet1.xml", "w", force_zip64=True) as h:
                    h.write(head)
                    block = b"A" * 10_000_000
                    for _ in range(big // len(block)): h.write(block)
                    h.write(tail)
            else:
                zout.writestr(item, zin.read(item.filename))
    print("bomb.xlsx bytes on disk", (FX/"bomb.xlsx").stat().st_size)
else:
    t = time.time()
    try:
        r = load_table(FX/"bomb.xlsx"); print("bomb LOADED", r.frame.shape)
    except Exception as e: print("bomb.xlsx", type(e).__name__, str(e)[:150])
    print("elapsed %.1fs peak_rss_MB=%d" % (time.time()-t, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024))
