"""Wrong-kind errors, pickle, fingerprint warning, sum, snapshot."""
import math
import pickle
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import aidatasetkit

print("FILE", aidatasetkit.__file__)
print("PANDAS", pd.__version__)

from aidatasetkit.core.exceptions import FileSizeLimitError
from aidatasetkit.statistics import StatisticsEngine

print("SUM", StatisticsEngine(pd.Series([1e16, 1.0, -1e16])).sum(), "ORACLE", math.fsum([1e16, 1.0, -1e16]))

try:
    error = FileSizeLimitError(
        "too big",
        limit_name="max_source_bytes",
        configured_limit=10,
        observed_value=11,
        input_kind="file",
    )
    restored = pickle.loads(pickle.dumps(error))
    print("PICKLE", restored.limit_name, restored.configured_limit, restored.observed_value, type(restored).__name__)
except Exception as error:
    print("PICKLE", type(error).__name__, str(error).splitlines()[0][:180])

try:
    from aidatasetkit.trends import compare_segments

    compare_segments(
        pd.DataFrame({"s": ["a", "b"], "v": [1.0, 2.0]}),
        segment_column=["s"],
        segment_a="a",
        segment_b="b",
        value_columns=["v"],
    )
except Exception as error:
    print("COMPARE", type(error).__name__, str(error).splitlines()[0][:180])

from aidatasetkit.evidence.fingerprint import dataset_fingerprint

frame = pd.DataFrame({"x": [1, "a", np.nan]})
with warnings.catch_warnings():
    warnings.simplefilter("error", RuntimeWarning)
    try:
        print("FINGERPRINT", dataset_fingerprint(frame))
    except Warning as error:
        print("FINGERPRINT_WARN", type(error).__name__, error)

import aidatasetkit.ingestion.loader as loader
from aidatasetkit.ingestion import load_table
from aidatasetkit.ingestion.types import IngestionLimits

path = Path(tempfile.mkdtemp()) / "s.csv"
path.write_text("h\nok\n", encoding="utf-8")
real = pd.read_csv


def swapped(source, *args, **kwargs):
    path.write_text("h\n" + "Z" * 80 + "\n", encoding="utf-8")
    return real(source, *args, **kwargs)


loader.pd.read_csv = swapped
try:
    loaded = load_table(path, limits=IngestionLimits(max_source_bytes=1000, max_field_length=10))
    print("SNAPSHOT", "RETURNED", loaded.frame.to_dict("records"))
except Exception as error:
    print("SNAPSHOT", type(error).__name__, str(error).splitlines()[0][:180])
finally:
    loader.pd.read_csv = real
