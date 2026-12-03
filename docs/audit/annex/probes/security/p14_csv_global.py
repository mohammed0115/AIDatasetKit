import sys, threading, time
from pathlib import Path
sys.path.insert(0, sys.argv[1]); FX = Path(sys.argv[2])
from aidatasetkit.ingestion import load_table
from aidatasetkit.ingestion.types import IngestionLimits
from aidatasetkit.core.exceptions import FieldLengthLimitError
big = FX/"bigfield.csv"; big.write_text("a,b\n" + "\n".join(f"r{i},{i}" for i in range(20000)) + "\n" + "Z"*200_000 + ",1\n")
small = FX/"small.csv"; small.write_text("a,b\n" + "\n".join(f"{i},{i}" for i in range(3000)) + "\n")
stop = False
def noise():
    while not stop:
        load_table(small)
ok = refused = 0
# baseline single-thread
try: load_table(big, limits=IngestionLimits(max_field_length=1000)); print("baseline: accepted (unexpected)")
except FieldLengthLimitError: print("baseline single-thread: FieldLengthLimitError (correct)")
ts = [threading.Thread(target=noise) for _ in range(2)]; [t.start() for t in ts]
end = time.time() + 20
while time.time() < end:
    try:
        load_table(big, limits=IngestionLimits(max_field_length=1000)); ok += 1
    except FieldLengthLimitError: refused += 1
    except Exception as e: print("other", type(e).__name__, str(e)[:100]); break
stop = True; [t.join() for t in ts]
print(f"concurrent: oversize field ACCEPTED {ok} times, refused {refused} times (limit 1000, field 200000)")
