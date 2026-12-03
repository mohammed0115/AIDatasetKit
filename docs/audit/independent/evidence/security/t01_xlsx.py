# XLSX: false dimensions, missing dimension, expansion ratio. Context for SEC-001/002 (other agent owns verdicts).
import zipfile, sys, os, io
sys.path.insert(0, os.getcwd())
from common import *
from pathlib import Path
import aidatasetkit as ak
from aidatasetkit.ingestion.loader import load_table
from aidatasetkit.ingestion.types import IngestionLimits
F=Path(os.getcwd())/'_fixtures'
import openpyxl
# honest small file
wb=openpyxl.Workbook(); ws=wb.active
ws.append(['a','b'])
for i in range(50): ws.append([i,'x'])
honest=F/'honest.xlsx'; wb.save(honest)
def rewrite(src,dst,fn):
    zin=zipfile.ZipFile(src)
    with zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED) as zo:
        for n in zin.namelist():
            d=zin.read(n)
            if n=='xl/worksheets/sheet1.xml': d=fn(d)
            zo.writestr(n,d)
import re
# 1 forged small dimension, 50 data rows, max_rows=10
f1=F/'forged_small.xlsx'; rewrite(honest,f1,lambda d: re.sub(rb'<dimension ref="[^"]*"',b'<dimension ref="A1:B2"',d))
lim=IngestionLimits(max_rows=10)
attempt('honest max_rows=10', lambda: load_table(honest,limits=lim).frame.shape)
attempt('forged dim A1:B2, 51 real rows, max_rows=10', lambda: load_table(f1,limits=lim).frame.shape)
# 2 forged huge dim on tiny file (false refusal)
f2=F/'forged_huge.xlsx'; rewrite(honest,f2,lambda d: re.sub(rb'<dimension ref="[^"]*"',b'<dimension ref="A1:XFD1048576"',d))
attempt('forged dim A1:XFD1048576 on 51-row file (default limits)', lambda: load_table(f2).frame.shape)
# 3 no dimension
f3=F/'nodim.xlsx'; rewrite(honest,f3,lambda d: re.sub(rb'<dimension ref="[^"]*" ?/>',b'',d))
attempt('no <dimension> element', lambda: load_table(f3).frame.shape)
# 4 expansion: sheet with N rows of long inline strings via repetition; ratio
def bomb(n_rows, dst, rowxml):
    head=b'<?xml version="1.0"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><dimension ref="A1:A2"/><sheetData>'
    def gen():
        yield head
        yield b'<row r="1"><c r="A1" t="inlineStr"><is><t>h</t></is></c></row>'
        for i in range(n_rows): yield rowxml.replace(b'@',str(i+2).encode())
        yield b'</sheetData></worksheet>'
    zin=zipfile.ZipFile(honest)
    with zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as zo:
        for n in zin.namelist():
            if n=='xl/worksheets/sheet1.xml':
                with zo.open(n,'w',force_zip64=True) as w:
                    for chunk in gen(): w.write(chunk)
            else: zo.writestr(n,zin.read(n))
f4=F/'bomb_rows.xlsx'
bomb(3_000_000,f4,b'<row r="@"><c r="A@" t="n"><v>1</v></c></row>')
sz=f4.stat().st_size
print('bomb file bytes',sz,'(default max_source_bytes 67108864)')
z=zipfile.ZipFile(f4); i=z.getinfo('xl/worksheets/sheet1.xml'); print('uncompressed sheet bytes',i.file_size,'ratio',i.file_size/max(1,i.compress_size))
attempt('forged dim A1:A2, 3M real rows (default limits)', lambda: load_table(f4).frame.shape)
f4.unlink()
# 5 giant single cell (field length late check) 
f5=F/'bigcell.xlsx'
bomb(1,f5,b'<row r="@"><c r="A@" t="inlineStr"><is><t>'+b'A'*30_000_000+b'</t></is></c></row>')
print('bigcell file bytes',f5.stat().st_size)
attempt('30M-char cell, max_field_length=1M', lambda: load_table(f5).frame.shape)
f5.unlink()
