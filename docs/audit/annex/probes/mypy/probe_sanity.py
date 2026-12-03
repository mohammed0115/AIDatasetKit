import pandas as pd, pickle, tempfile, pathlib, dataclasses
# loader.py:145
from aidatasetkit.contracts import loader as cl
try:
    cl.ExpectedType(None)
except ValueError as e: print("ExpectedType(None) -> ValueError (caught by loader):", e)
# datetime.py:39
s = pd.Series(pd.to_datetime(["2024-01-01", None, "2024-01-03"]))
print("DatetimeArray.asi8 exists:", hasattr(s.array, "asi8"), s.array.asi8[:1])
from aidatasetkit.profiling.datetime import _duration
print("_duration(5,'s') =", _duration(5, "s"))
# preprocessing/types.py FrozenMapping
from aidatasetkit.preprocessing.types import FrozenMapping
fm = FrozenMapping({"a": 1}); print("FrozenMapping roundtrip:", pickle.loads(pickle.dumps(fm)) == fm, fm)
# evidence/builder.py:421 IngestionEvidence(**metadata.to_dict())
from aidatasetkit.ingestion import load_table
from aidatasetkit.evidence.builder import AuditBuilder
from aidatasetkit.evidence.types import IngestionEvidence
d = pathlib.Path(tempfile.mkdtemp()); p = d/"t.csv"; p.write_text("a,b\n1,2\n3,4\n")
t = load_table(p)
ev = AuditBuilder._ingestion_evidence(t.metadata, t.frame)
print("IngestionEvidence built:", type(ev).__name__, "fields match:", set(f.name for f in dataclasses.fields(IngestionEvidence)) == set(t.metadata.to_dict()))
