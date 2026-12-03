# SEC-001 extension: understated column extent (A1:A51 on a 2-column, 50-data-row sheet); independent oracle = raw sheet XML cell count.
import sys, os, zipfile, re
sys.path.insert(0, os.getcwd())
from common import *
from pathlib import Path
import openpyxl
from aidatasetkit.ingestion.loader import load_table
F=Path(os.getcwd())/'_fixtures'
src=F/'honest.xlsx'; dst=F/'forged_cols.xlsx'
zin=zipfile.ZipFile(src)
with zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED) as zo:
    for n in zin.namelist():
        d=zin.read(n)
        if n=='xl/worksheets/sheet1.xml': d=re.sub(rb'<dimension ref="[^"]*"',b'<dimension ref="A1:A51"',d)
        zo.writestr(n,d)
xml=zipfile.ZipFile(dst).read('xl/worksheets/sheet1.xml')
print('oracle: <row> elements in sheet XML =', len(re.findall(rb'<row ',xml)), '| <c> cells =', len(re.findall(rb'<c ',xml)))
print('oracle: openpyxl full (non read-only) mode shape =', (lambda ws:(ws.max_row, ws.max_column))(openpyxl.load_workbook(dst).active))
attempt('load_table forged A1:A51 (true extent A1:B51)', lambda: (lambda t:(t.frame.shape, list(t.frame.columns), t.metadata.warnings))(load_table(dst)))
dst.unlink()
