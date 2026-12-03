# XLSX single-cell inflation: tiny compressed file, huge uncompressed part, honest dimension (context for SEC-002)
import zipfile, sys, os
sys.path.insert(0, os.getcwd())
from common import *
from pathlib import Path
from aidatasetkit.ingestion.loader import load_table
F=Path(os.getcwd())/'_fixtures'; src=F/'honest.xlsx'
def mk(dst, n):
    zin=zipfile.ZipFile(src)
    with zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as zo:
        for nm in zin.namelist():
            if nm=='xl/worksheets/sheet1.xml':
                with zo.open(nm,'w',force_zip64=True) as w:
                    w.write(b'<?xml version="1.0"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><dimension ref="A1:A2"/><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>h</t></is></c></row><row r="2"><c r="A2" t="inlineStr"><is><t>')
                    blk=b'A'*(1<<20)
                    for _ in range(n): w.write(blk)
                    w.write(b'</t></is></c></row></sheetData></worksheet>')
            else: zo.writestr(nm,zin.read(nm))
for mb in (100, 400, 1200):
    p=F/f'inflate_{mb}.xlsx'; mk(p,mb)
    print(f'{mb} MB uncompressed cell -> file {p.stat().st_size} bytes (ratio {mb*1048576/p.stat().st_size:.0f}x)')
    attempt(f'load_table {mb}MB-cell xlsx under ulimit -v 2GB', lambda: load_table(p).frame.shape)
    p.unlink()
