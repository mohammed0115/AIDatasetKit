# Optional-dependency boundaries: each optional reader/exporter refuses with MissingDependencyError when its extra is absent.
# Absence simulated per child process with sys.modules[name] = None (import fails, find_spec returns None).
import sys, os, subprocess
from pathlib import Path
F=Path(os.getcwd())/'_fixtures'
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.feather, openpyxl
pq.write_table(pa.table({'a':[1,2]}), F/'o.parquet'); pa.feather.write_feather(pa.table({'a':[1,2]}), F/'o.feather')
wb=openpyxl.Workbook(); wb.active.append(['a']); wb.active.append([1]); wb.save(F/'o.xlsx')
CHILD=r'''
import sys; sys.path.insert(0,'/home/mohammed/AIDatasetKit-review')
block=sys.argv[1]; target=sys.argv[2]
for m in list(sys.modules):
    if m==block or m.startswith(block+'.'): del sys.modules[m]
sys.modules[block]=None
from pathlib import Path
try:
    if target=='export_excel':
        import pandas as pd; from aidatasetkit.visualization.exports import export_excel
        export_excel(pd.DataFrame({'a':[1]}), Path(sys.argv[3])); print('OK (no refusal)')
    else:
        from aidatasetkit.ingestion.loader import load_table
        print('OK', load_table(Path(target)).frame.shape)
except Exception as e: print(type(e).__module__+'.'+type(e).__name__+':', str(e)[:110])
'''
for block,target in (('pyarrow',F/'o.parquet'),('pyarrow',F/'o.feather'),('openpyxl',F/'o.xlsx'),('openpyxl','export_excel')):
    r=subprocess.run([sys.executable,'-I','-c',CHILD,block,str(target),str(F/'x.xlsx')],capture_output=True,text=True,timeout=60)
    print(f'{block:9s} absent, {Path(str(target)).name:12s} ->', (r.stdout+r.stderr).strip().splitlines()[-1])
for p in ('o.parquet','o.feather','o.xlsx','x.xlsx'):
    (F/p).unlink(missing_ok=True)
