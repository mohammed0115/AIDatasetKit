"""Independent runtime checks behind the NON-functional classifications (one block per mypy root cause).
Each block prints SAFE/UNSAFE with the observed behaviour. Library errors (AIDatasetKitError subclasses) count as SAFE."""
import dataclasses, pickle, sqlite3, sys
import numpy as np, pandas as pd
from aidatasetkit.core.exceptions import AIDatasetKitError
def run(tag, fn):
    try: print(f"{tag}: {fn()}")
    except AIDatasetKitError as e: print(f"{tag}: SAFE library {type(e).__name__}: {str(e)[:80]}")
    except Exception as e: print(f"{tag}: UNSAFE raw {type(e).__module__}.{type(e).__name__}: {str(e)[:80]}")

# R1 contracts/loader.py:145 ExpectedType(None)
from aidatasetkit.contracts.loader import schema_contract_from_mapping
run("R1 loader missing type", lambda: schema_contract_from_mapping({"columns": [{"name": "a"}]}))
run("R1 loader type=7", lambda: schema_contract_from_mapping({"columns": [{"name": "a", "type": 7}]}))
# R2 profiling/datetime.py:39 asi8 (stub-only absence)
s = pd.Series(pd.to_datetime(["2024-01-01", None, "2024-01-03"]))
run("R2 DatetimeArray.asi8 at runtime", lambda: f"SAFE present={hasattr(s.array, 'asi8')} values={s.array.asi8.tolist()}")
# R3 preprocessing/types.py FrozenMapping._data
from aidatasetkit.preprocessing.types import FrozenMapping
fm = FrozenMapping({"a": 1})
run("R3 FrozenMapping", lambda: f"SAFE get={fm['a']} len={len(fm)} pickle_roundtrip={dict(pickle.loads(pickle.dumps(fm))) == {'a': 1}}")
# R4 evidence/builder.py:421 **to_dict splat: field sets must match exactly
from aidatasetkit.ingestion.types import LoadMetadata
from aidatasetkit.evidence.types import IngestionEvidence
lm = {f.name for f in dataclasses.fields(LoadMetadata)}; ie = {f.name for f in dataclasses.fields(IngestionEvidence)}
run("R4 LoadMetadata vs IngestionEvidence fields", lambda: f"{'SAFE' if lm == ie else 'UNSAFE'} only_meta={sorted(lm - ie)} only_evidence={sorted(ie - lm)}")
from aidatasetkit.ingestion import load_table
from aidatasetkit.evidence import AuditBuilder
def r4b():
    t = load_table(pd.DataFrame({"a": [1, 2, 3]}))
    from aidatasetkit.profiling import DataProfiler
    art = AuditBuilder(dataset_name=None).build(t.frame, profile=DataProfiler().profile(t.frame), ingestion=t.metadata)
    return f"SAFE built {type(art.ingestion).__name__} row_count={art.ingestion.row_count}"
run("R4b build with metadata", r4b)
# R5 statistics/engine.py:189 counts.max() on empty
from aidatasetkit.statistics.engine import StatisticsEngine
run("R5 engine empty", lambda: StatisticsEngine([]).mode())
run("R5 engine mode", lambda: f"SAFE mode={StatisticsEngine([1.0, 2.0, 2.0]).mode()}")
# R6 evidence/types.py:347-368 correlated-None invariant
from aidatasetkit.evidence.types import _validate_datetime_evidence, _DATETIME_FIELDS
base = {k: None for k in _DATETIME_FIELDS}
base.update(total_count=2, valid_count=2, missing_count=0, distinct_valid_count=2, duplicate_timestamp_count=0,
            interval_count=1, distinct_spacing_count=1, minimum="2024-01-01T00:00:00", maximum=None, resolution="ns")
for k in _DATETIME_FIELDS:
    if k.endswith("_count") and base[k] is None: base[k] = 0
run("R6 min present, max None", lambda: _validate_datetime_evidence(base))
b2 = dict(base, minimum="2024-01-01T00:00:00", maximum="2024-01-02T00:00:00", minimum_spacing="P1D", maximum_spacing=None)
run("R6 min_spacing present, max_spacing None", lambda: _validate_datetime_evidence(b2))
# R7 transform/operations.py:186 frame[column] DataFrame when duplicate labels
from aidatasetkit.transform.executor import apply_transform
from aidatasetkit.transform.types import filter_rows_operation
dup = pd.DataFrame([[1, 2], [3, 4]], columns=["a", "a"])
run("R7 filter on duplicate-label frame", lambda: apply_transform(dup, filter_rows_operation([{"column": "a", "op": "gt", "value": 1}])))
# R8 models/factory.py:97 create() -> non-Estimator (contract)
from aidatasetkit.models.factory import ModelFactory
run("R8 ModelFactory.create('dbscan')", lambda: f"CONTRACT returns {type(ModelFactory.create('dbscan')).__name__} has_predict={hasattr(ModelFactory.create('dbscan'), 'predict')}")
# R9 trainer.py:280 / clustering.py:179 - clustering model via supervised path; non-assignable predict
from aidatasetkit import AIDataFacade
rng = np.random.default_rng(0); df = pd.DataFrame({"x": rng.normal(size=60), "y": rng.integers(0, 2, 60)})
def r9():
    f = AIDataFacade(target="y"); f.load(df); f.check_quality(); f.prepare(); return f.select_model("dbscan")
run("R9 supervised select_model('dbscan')", r9)
def r9b():
    f = AIDataFacade(task="clustering"); f.load(df.drop(columns="y")); r = f.cluster("dbscan"); return r.assign(df.drop(columns="y"))
run("R9b dbscan out-of-sample assign", r9b)
# R10 visualization/preparation.py:751-761 monkey-patched handlers
import aidatasetkit.visualization.preparation as P
from aidatasetkit.visualization.types import ChartType
run("R10 _HANDLERS line/time_series", lambda: f"SAFE line={P._HANDLERS[ChartType.LINE].__qualname__} ts={P._HANDLERS[ChartType.TIME_SERIES].__qualname__}")
# R11 ingestion/sqlite.py:115 setconfig availability by interpreter (hardening skipped where absent)
run("R11 sqlite setconfig this interpreter", lambda: f"python {sys.version.split()[0]} setconfig={hasattr(sqlite3.Connection, 'setconfig')} (3.11 interpreter not available here)")
