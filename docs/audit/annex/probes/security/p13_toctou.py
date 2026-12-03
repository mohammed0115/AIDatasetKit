import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1]); FX = Path(sys.argv[2])
import aidatasetkit.ingestion.loader as L
from aidatasetkit.ingestion.types import IngestionLimits
p = FX/"race.csv"; p.write_text("a,b\nx,1\n")
real = L.plan_delimited
def plan_then_swap(*a, **k):
    plan = real(*a, **k)
    p.write_text("a,b\n" + "Z"*50_000_000 + ",1\n")   # simulated concurrent writer: same shape, 50M-char field
    return plan
L.plan_delimited = plan_then_swap
r = L.load_table(p, limits=IngestionLimits(max_source_bytes=1024, max_field_length=10))
print("loaded after swap with max_source_bytes=1024, max_field_length=10 -> shape", r.frame.shape, "field len", len(r.frame.iloc[0,0]), "file bytes now", p.stat().st_size)
