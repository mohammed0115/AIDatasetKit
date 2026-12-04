"""Default-path label collisions. Synthetic data only."""
from __future__ import annotations

import aidatasetkit
import numpy as np
import pandas as pd

print("FILE", aidatasetkit.__file__)

from aidatasetkit.core.types import ColumnKind
from aidatasetkit.profiling.profiler import DataProfiler
from aidatasetkit.statistics import multivariate_summary

frame = pd.DataFrame({0: [1.0, 2.0, 3.0, 4.0], "0": [4.0, 3.0, 2.0, 1.0]})
oracle = float(np.corrcoef(frame.iloc[:, 0], frame.iloc[:, 1])[0, 1])
print("ORACLE", oracle)
try:
    result = multivariate_summary(frame, include_vif=False)
    print("DEFAULT", result.columns, result.correlation_matrix, result.warnings, result.status)
except Exception as error:
    print(type(error).__name__, str(error).splitlines()[0][:240])

profile = DataProfiler().profile(frame)
print("KINDS", [(c.name, type(c.name).__name__, c.detected_kind) for c in profile.column_profiles])
print("NUMERIC", profile.columns_of_kind(ColumnKind.NUMERIC))

from aidatasetkit.core.types import TargetProfile, TaskType
from aidatasetkit.evidence.builder import AuditBuilder

target = TargetProfile(
    task_type=TaskType.CLASSIFICATION,
    target_name="y",
    n_classes=2,
    class_counts={0: 4, "0": 7},
    classes=(0, "0"),
)
built = AuditBuilder._target_evidence(target)
print("EVIDENCE_COUNTS", None if built is None else built.class_counts)
print("EVIDENCE_LABELS", None if built is None else built.class_labels)
