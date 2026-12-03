import tempfile, pathlib
from aidatasetkit.ingestion import load_table, IngestionLimits
from aidatasetkit.core.exceptions import RecordLimitError
d = pathlib.Path(tempfile.mkdtemp())
for n in (2, 3, 4):
    y = d/f"t{n}.yaml"; y.write_text("".join(f"- a: {i}\n  b: {i}\n" for i in range(n)))
    try:
        t = load_table(y, limits=IngestionLimits(max_records=2))
        print(n, "records, max_records=2 -> loaded rows =", t.metadata.row_count)
    except RecordLimitError as e:
        print(n, "OK RecordLimitError", e)
    except Exception as e:
        print(n, "WRONG", type(e).__name__, e)
# JSON comparison: what does the json path do at max_records?
j = d/"t.json"; j.write_text('[{"a":1},{"a":2},{"a":3}]')
try:
    load_table(j, limits=IngestionLimits(max_records=2)); print("json loaded")
except Exception as e:
    print("json:", type(e).__name__, getattr(e,'limit_name',None), e)
