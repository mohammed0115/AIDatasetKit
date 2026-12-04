"""R5-C probe: NEW-R5B-001..003 and neighbours, before/after.

Run with PYTHONPATH pointing at the tree under test; prints one line per case:
the result, or the exception class and the first line of its message.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.profiling import TaskDetector
from aidatasetkit.segmentation import assign_categorical_segments, deterministic_score
from aidatasetkit.statistics.frequency import FrequencyTable
from aidatasetkit.transform import (
    apply_transform,
    group_aggregate_operation,
    multi_value_frequencies,
    pivot_operation,
)
from aidatasetkit.trends import compare_datasets

ONE_TRUE = pd.Series([1, True, 1, True, 0], dtype=object)


def _agg(keys: pd.Series) -> Any:
    frame = pd.DataFrame({"k": keys, "v": [1.0, 2.0, 3.0, 4.0, 5.0]})
    out = apply_transform(frame, group_aggregate_operation(
        ["k"], [{"column": "v", "fn": "sum", "name": "t"}])).frame
    return [(type(k).__name__, k, t) for k, t in zip(out["k"], out["t"])]


def _pivot() -> Any:
    frame = pd.DataFrame({"i": ["a"] * 5, "c": ONE_TRUE, "v": [1.0, 2.0, 3.0, 4.0, 5.0]})
    return apply_transform(frame, pivot_operation(index=["i"], columns="c", values="v")).frame.to_dict("records")


CASES: dict[str, Callable[[], Any]] = {
    "001 FrequencyTable [1,True,1,True,0]": lambda: FrequencyTable(ONE_TRUE).counts(),
    "001 FrequencyTable [1,1.0,2] (1 == 1.0 merges, D-064)": lambda: FrequencyTable(
        pd.Series([1, 1.0, 2], dtype=object)).counts(),
    "001 TaskDetector class_counts [1,True,1,True,0]": lambda: dict(
        TaskDetector().detect(ONE_TRUE.rename("y")).class_counts or {}),
    "001 multi_value_frequencies by [1,True,1,True,0]": lambda: dict(multi_value_frequencies(
        pd.DataFrame({"s": ["a"] * 5, "g": ONE_TRUE}), "s", by="g").denominators),
    "001 group_aggregate keys [1,True,1,True,0]": lambda: _agg(ONE_TRUE),
    "001 group_aggregate keys [1,1.0,2,2,1]": lambda: _agg(pd.Series([1, 1.0, 2, 2, 1], dtype=object)),
    "001 pivot columns [1,True,...] (not in scope)": _pivot,
    "002 assign_categorical_segments [0,'0',0,'0',1]": lambda: dict(assign_categorical_segments(
        pd.DataFrame({"k": pd.Series([0, "0", 0, "0", 1], dtype=object)}), "k").segment_sizes),
    "002 assign_categorical_segments [1,True,1,True,0]": lambda: dict(assign_categorical_segments(
        pd.DataFrame({"k": ONE_TRUE}), "k").segment_sizes),
    "002 assign_categorical_segments ['<missing>',None] (open)": lambda: dict(
        assign_categorical_segments(pd.DataFrame({"k": ["<missing>", None]}), "k").segment_sizes),
    "002 deterministic_score zero-filled, columns 0 and '0'": lambda: deterministic_score(
        pd.DataFrame({0: [1.0, np.nan], "0": [np.nan, 2.0]}), {0: 1.0, "0": 1.0},
        missing="zero").attrs["missing_values_treated_as_zero"],
    "003 compare_datasets 0 vs '0'": lambda: compare_datasets(
        pd.DataFrame({0: [1.0, 2.0]}), pd.DataFrame({"0": [5.0, 6.0]})).to_dict()["parameters"],
    "003 compare_datasets 0 vs 0": lambda: compare_datasets(
        pd.DataFrame({0: [1.0, 2.0]}), pd.DataFrame({0: [5.0, 7.0]})).frame[
            ["column", "A_value", "B_value"]].to_dict("records"),
}


def main() -> None:
    for name, call in CASES.items():
        try:
            result: Any = call()
        except Exception as error:  # noqa: BLE001 - a probe reports every outcome
            message = str(error).splitlines()[0] if str(error) else ""
            result = f"{type(error).__name__}: {message}"
        print(f"{name}: {result}")


if __name__ == "__main__":
    main()
