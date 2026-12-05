"""Equality policy and the rolling non-finite fix. Oracles are plain Python counts."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/mohammed/AIDatasetKit-r8b")

import aidatasetkit
from aidatasetkit.segmentation.api import assign_categorical_segments
from aidatasetkit.statistics.frequency import FrequencyTable
from aidatasetkit.transform.reshape import group_aggregate, pivot
from aidatasetkit.transform.types import TransformLimits
from aidatasetkit.trends.dataset_compare import compare_datasets
from aidatasetkit.trends.rolling import rolling_metrics


def show(key: str, value: object) -> None:
    print(f"{key} {value}", flush=True)


def attempt(label: str, fn) -> None:
    try:
        show(label, fn())
    except Exception as exc:
        show(label, f"{type(exc).__name__}: {exc}".split("\n")[0][:240])


def main() -> None:
    show("FILE", aidatasetkit.__file__)
    show("PANDAS", pd.__version__)
    limits = TransformLimits()
    attempt("FREQ_1_TRUE", lambda: FrequencyTable([1, True, 1, True, 0]).counts())
    attempt("FREQ_1_1_0", lambda: FrequencyTable([1, 1.0, np.int64(1)]).counts())
    attempt("FREQ_TRUE_2", lambda: FrequencyTable([True, 2]).counts())
    attempt("FREQ_0_STR", lambda: FrequencyTable([0, "0"]).counts())

    frame = pd.DataFrame({"k": [1, True, 0, 1], "v": [10, 6, 5, 4]})
    attempt(
        "GROUP",
        lambda: [
            (row.k, row.s)
            for row in group_aggregate(
                frame,
                {"group_by": ("k",), "aggregations": ({"column": "v", "fn": "sum", "name": "s"},)},
                limits=limits,
            ).frame.itertuples(index=False)
        ],
    )
    attempt(
        "SEG_0",
        lambda: assign_categorical_segments(pd.DataFrame({"c": [0, "0", 0]}), "c").segment_sizes,
    )
    attempt(
        "SEG_BOOL",
        lambda: assign_categorical_segments(pd.DataFrame({"c": [1, True, 1]}), "c").segment_sizes,
    )
    left = pd.DataFrame({0: [1, 2], "0": [3, 4]})
    right = pd.DataFrame({0: [1, 2]})
    attempt("COMPARE", lambda: compare_datasets(left, right).shared_columns)
    both = pd.DataFrame({0: [2.0, 4.0]})
    attempt("COMPARE_INT", lambda: compare_datasets(both, both.copy(), statistic="sum"))

    piv = pd.DataFrame({"i": ["a", "a"], "c": [1, True], "v": [10, 3]})
    attempt(
        "PIVOT",
        lambda: pivot(
            piv,
            {"index": ("i",), "columns": "c", "values": "v", "aggfunc": "sum"},
            limits=limits,
        ).frame.to_dict(),
    )

    roll = pd.DataFrame({"t": [1, 2, 3], "x": [1.0, float("inf"), 3.0]})
    result = rolling_metrics(roll, value_column="x", window=2, metrics=("mean", "max", "count"), order_by="t")
    show("ROLL_MEAN", result.frame.filter(like="mean").iloc[:, 0].tolist())
    show("ROLL_WARN", [w for w in result.warnings if "non_finite" in w])
    attempt(
        "ROLL_TEXT",
        lambda: rolling_metrics(
            pd.DataFrame({"t": [1, 2], "x": ["1", "2"]}),
            value_column="x",
            window=2,
            order_by="t",
        ),
    )
    show("DONE", "equality")


if __name__ == "__main__":
    main()
