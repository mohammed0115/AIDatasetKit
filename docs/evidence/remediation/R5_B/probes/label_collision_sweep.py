"""R5-B sweep probe: public entry points fed labels 0 and "0" (and 1 vs True).

Prints one line per entry point: OK (separate results), REFUSED (library error)
or MERGED/RAW (silent merge or non-library error). Exploratory evidence; the
binding checks are tests/unit/test_r5b_label_collisions_sweep.py.
"""
import json
import numpy as np
import pandas as pd
from aidatasetkit.core.exceptions import AIDatasetKitError


def run(name, fn):
    try:
        out = fn()
        print(f"{name}: {out}")
    except AIDatasetKitError as e:
        print(f"{name}: REFUSED {type(e).__name__}: {str(e)[:110]}")
    except Exception as e:  # noqa: BLE001
        print(f"{name}: RAW {type(e).__name__}: {str(e)[:110]}")


cols = pd.DataFrame({0: [1.0, 2.0, 3.0, 4.0], "0": [10.0, 20.0, 30.0, 40.0], "g": ["a", "b", "a", "b"]})
vals = pd.DataFrame({"k": pd.Series([0, "0", 0, "0", 1], dtype=object), "v": [1.0, 2.0, 3.0, 4.0, 5.0]})
bools = pd.DataFrame({"k": pd.Series([1, True, 1, True, 0], dtype=object), "v": [1.0, 2.0, 3.0, 4.0, 5.0]})

from aidatasetkit.facade import AIDataFacade
run("facade.statistics cols", lambda: {k: s.mean for k, s in AIDataFacade(task="clustering").load(cols[[0, "0"]]).statistics().items()})
from aidatasetkit.profiling import DataProfiler
run("profile.to_dict cols", lambda: [c["name"] for c in DataProfiler().profile(cols).to_dict()["column_profiles"]])
from aidatasetkit.statistics import StatisticsEngine
from aidatasetkit.statistics.frequency import FrequencyTable
run("FrequencyTable 0/'0' to_dict", lambda: FrequencyTable(vals["k"]).to_dict()["counts"])
run("FrequencyTable 1/True to_frame", lambda: FrequencyTable(bools["k"]).to_frame().to_dict("records"))
from aidatasetkit.transform import multi_value_frequencies
mv = pd.DataFrame({"s": ["a", "a", "b", "a"], "g": pd.Series([0, "0", 0, 1], dtype=object)})
run("multi_value_frequencies by 0/'0' table", lambda: multi_value_frequencies(mv, "s", by="g").to_records())
run("multi_value_frequencies by 0/'0' to_dict", lambda: multi_value_frequencies(mv, "s", by="g").to_dict()["denominators"])
mvb = pd.DataFrame({"s": ["a", "a", "b", "a"], "g": pd.Series([1, True, 1, 0], dtype=object)})
run("multi_value_frequencies by 1/True", lambda: multi_value_frequencies(mvb, "s", by="g").denominators)
from aidatasetkit.evidence.agent_context import result_payload
class R:
    def __init__(s, f): s.frame = f
    def to_dict(s): return {"operation": "x"}
run("result_payload cols", lambda: result_payload(R(cols[[0, "0"]]), allow_columns=("0",))["results"][:1])
from aidatasetkit.core.types import TargetProfile, TaskType
run("TargetProfile.to_dict", lambda: TargetProfile(task_type=TaskType.CLASSIFICATION, target_name="y", n_classes=2, classes=(0, "0"), class_counts={0: 4, "0": 7}, class_ratios={0: 4/11, "0": 7/11}).to_dict()["class_counts"])
from aidatasetkit.profiling import TaskDetector
run("TaskDetector target 0/'0'", lambda: TaskDetector().detect(pd.Series([0, "0", 0, "0", 0, "0"] * 5, dtype=object, name="y"), target_name="y").class_counts)
run("TaskDetector target 1/True", lambda: TaskDetector().detect(pd.Series([1, True, 0, 1, True, 0] * 5, dtype=object, name="y"), target_name="y").class_counts)
from aidatasetkit.visualization.preparation import ChartPreparer
run("ChartPreparer._category_counts 0/'0'", lambda: ChartPreparer()._category_counts(vals["k"]))
run("ChartPreparer._category_counts 1/True", lambda: ChartPreparer()._category_counts(bools["k"]))
from aidatasetkit.segmentation import assign_categorical_segments
run("assign_categorical_segments 0/'0'", lambda: dict(assign_categorical_segments(vals, "k").segment_sizes))
run("assign_categorical_segments 1/True", lambda: dict(assign_categorical_segments(bools, "k").segment_sizes))
from aidatasetkit.trends import compare_datasets
run("compare_datasets 0 vs '0'", lambda: compare_datasets(pd.DataFrame({0: [1.0, 2.0]}), pd.DataFrame({"0": [5.0, 6.0]})).to_dict().get("shared_columns", "see frame"))
from aidatasetkit.transform import apply_transform, group_aggregate_operation
run("group_aggregate 0/'0'", lambda: apply_transform(vals, group_aggregate_operation(["k"], [{"column": "v", "fn": "sum", "name": "t"}])).frame.to_dict("records"))
run("group_aggregate 1/True", lambda: apply_transform(bools, group_aggregate_operation(["k"], [{"column": "v", "fn": "sum", "name": "t"}])).frame.to_dict("records"))
from aidatasetkit.core.schema import detect_column_kinds as column_kinds
run("ColumnKinds.to_dict cols", lambda: column_kinds(cols).to_dict())
from aidatasetkit.segmentation import deterministic_score
run("deterministic_score zero_filled cols", lambda: deterministic_score(pd.DataFrame({0: [1.0, np.nan], "0": [np.nan, 2.0]}), {0: 1.0, "0": 1.0}, missing="zero").to_dict())
