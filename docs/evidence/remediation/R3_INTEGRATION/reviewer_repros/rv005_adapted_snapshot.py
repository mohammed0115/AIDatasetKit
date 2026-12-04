"""RV-005 adapted (integrator): the reviewer's script patches pd.read_csv assuming a
path argument; after the fix pandas receives the bounded in-memory snapshot, so the
script's Path(BytesIO) fails mechanically. Same attack, path-independent: rewrite the
file on disk at the moment pandas parses. Oracle: the 80-char field is never parsed;
the result is either the validated content or a refusal."""
import tempfile
from pathlib import Path
import pandas as pd
import aidatasetkit
import aidatasetkit.ingestion.loader as loader
from aidatasetkit.ingestion.loader import load_table
from aidatasetkit.ingestion.types import IngestionLimits

real = pd.read_csv
seen = {}
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "s.csv"
    path.write_text("h\nok\n", encoding="utf-8")
    def swapped(source, *args, **kwargs):
        path.write_text("h\n" + "Z" * 80 + "\n", encoding="utf-8")  # attacker rewrites the file
        frame = real(source, *args, **kwargs)
        seen["parsed"] = frame.to_dict("records")
        return frame
    loader.pd.read_csv = swapped
    try:
        try:
            out = load_table(path, limits=IngestionLimits(max_source_bytes=1000, max_field_length=10))
            result = ("RETURNED", out.frame.to_dict("records"))
        except Exception as exc:
            result = (type(exc).__name__, str(exc)[:160])
    finally:
        loader.pd.read_csv = real
print("aidatasetkit", aidatasetkit.__file__)
print("pandas_parsed", seen.get("parsed"))
print("swapped_field_parsed", any("Z" * 80 in str(v) for v in (seen.get("parsed") or [{}])[0].values()))
print("observed", *result)
