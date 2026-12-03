"""TD-MYPY-002 (XML/YAML max_records -> TypeError) and TD-MYPY-003 (YAML off-by-one)."""
import tempfile, pathlib
from aidatasetkit.ingestion import load_table
from aidatasetkit.core.exceptions import RecordLimitError, AIDatasetKitError
from aidatasetkit.ingestion.types import IngestionLimits
d = pathlib.Path(tempfile.mkdtemp())
def attempt(name, text, n):
    p = d / name; p.write_text(text)
    try:
        t = load_table(p, limits=IngestionLimits(max_records=n))
        return f"LOADED rows={len(t.frame)}"
    except RecordLimitError as e: return f"RecordLimitError limit_name={e.limit_name}"
    except AIDatasetKitError as e: return f"{type(e).__name__}"
    except Exception as e: return f"RAW {type(e).__module__}.{type(e).__name__}: {str(e)[:70]}"
xml = lambda k: "<r>" + "".join(f"<row><a>{i}</a></row>" for i in range(k)) + "</r>"
yml = lambda k: "".join(f"- a: {i}\n" for i in range(k))
for k in (2, 3):
    print(f"xml {k} rows, max=2 ->", attempt(f"t{k}.xml", xml(k), 2))
for k in (2, 3, 4):
    print(f"yaml {k} rows, max=2 ->", attempt(f"t{k}.yaml", yml(k), 2))
print("json 3 rows, max=2 ->", attempt("t.json", '[{"a":1},{"a":2},{"a":3}]', 2))
