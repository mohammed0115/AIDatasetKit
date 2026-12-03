import tempfile, pathlib, traceback
from aidatasetkit.ingestion import load_table, IngestionLimits
from aidatasetkit.core.exceptions import RecordLimitError
d = pathlib.Path(tempfile.mkdtemp())
y = d/"t.yaml"; y.write_text("- a: 1\n  b: 2\n- a: 3\n  b: 4\n- a: 5\n  b: 6\n")
x = d/"t.xml"; x.write_text("<rows><row><a>1</a></row><row><a>2</a></row><row><a>3</a></row></rows>")
for p in (y, x):
    try:
        load_table(p, limits=IngestionLimits(max_records=2))
        print(p.suffix, "loaded (no error)")
    except RecordLimitError as e:
        print(p.suffix, "OK RecordLimitError", e)
    except Exception as e:
        print(p.suffix, "WRONG", type(e).__module__, type(e).__name__, e)
