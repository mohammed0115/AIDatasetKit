# SEC-007: validation pass and pandas parse open the path separately. Simulated concurrent writer (hook on plan_delimited).
import sys, os
sys.path.insert(0, os.getcwd())
from common import *
from pathlib import Path
import aidatasetkit.ingestion.loader as L
from aidatasetkit.ingestion.types import IngestionLimits
F=Path(os.getcwd())/'_fixtures'; p=F/'race.csv'; p.write_text('a,b\nx,1\n')
real=L.plan_delimited
def plan_then_swap(*a, **k):
    plan=real(*a, **k)
    p.write_text('a,b\n'+'Z'*20_000_000+',1\n')   # same shape (1 data row, 2 cols), 20M-char field
    return plan
L.plan_delimited=plan_then_swap
def go():
    r=L.load_table(p, limits=IngestionLimits(max_source_bytes=1024, max_field_length=10))
    return r.frame.shape, len(r.frame.iloc[0,0]), p.stat().st_size
attempt('swap after validation, max_source_bytes=1024, max_field_length=10', go)
# shape-changing swap is caught by the cross-check
def plan_then_swap_rows(*a, **k):
    plan=real(*a, **k); p.write_text('a,b\nx,1\ny,2\n'); return plan
p.write_text('a,b\nx,1\n'); L.plan_delimited=plan_then_swap_rows
attempt('swap that changes the row count', lambda: L.load_table(p).frame.shape)
p.unlink()
