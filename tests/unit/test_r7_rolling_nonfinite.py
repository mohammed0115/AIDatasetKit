"""NEW-R7-001: rolling_metrics / moving_average with +-inf, text and booleans.

Oracle: plain-Python trailing windows over the raw values (no pandas rolling);
a window holding +-inf has no finite value metric, and text/booleans are not
numbers under the library policy (NUM-006, NEW-NUMOTHER-002).
"""

from __future__ import annotations

import math
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.exceptions import AIDatasetKitError, ValidationError
from aidatasetkit.trends import moving_average, rolling_metrics


def _oracle(values: list[float], window: int, fn: str) -> list[float]:
    out: list[float] = []
    for i in range(len(values)):
        w = [v for v in values[max(0, i - window + 1): i + 1] if not math.isnan(v)]
        if any(math.isinf(v) for v in w) and fn != "count":
            out.append(math.nan)
        elif fn == "count":
            out.append(float(len(w)))
        elif fn == "mean":
            out.append(math.fsum(w) / len(w))
        elif fn == "sum":
            out.append(math.fsum(w))
        elif fn == "max":
            out.append(max(w))
        else:
            out.append(min(w))
    return out


def _same(got: list[float], want: list[float]) -> bool:
    return all((math.isnan(a) and math.isnan(b)) or math.isclose(a, b) for a, b in zip(got, want, strict=True))


@pytest.mark.parametrize("fn", ["mean", "sum", "max", "min", "count"])
def test_window_holding_inf_has_no_value_metric(fn: str) -> None:
    values = [1.0, math.inf, 3.0, 5.0, -math.inf, 2.0, math.nan, 4.0]
    frame = pd.DataFrame({"t": range(len(values)), "v": values})
    r = rolling_metrics(frame, value_column="v", window=2, metrics=(fn,), order_by="t", min_periods=1)
    assert _same(r.frame[f"rolling_{fn}_2"].tolist(), _oracle(values, 2, fn))
    assert "non_finite_values:v:2" in r.warnings


def test_finite_input_is_unchanged_and_silent() -> None:
    values = [3.0, 1.0, math.nan, 4.0, 1.5, 9.0]
    frame = pd.DataFrame({"t": range(6), "v": values})
    r = rolling_metrics(frame, value_column="v", window=3, metrics=("mean", "count"), order_by="t", min_periods=1)
    assert _same(r.frame["rolling_mean_3"].tolist(), _oracle(values, 3, "mean"))
    assert _same(r.frame["rolling_count_3"].tolist(), _oracle(values, 3, "count"))
    assert not any(w.startswith("non_finite_values") for w in r.warnings)


def test_grouped_inf_stays_in_its_group() -> None:
    frame = pd.DataFrame({"g": ["a", "a", "b", "b"], "t": [0, 1, 0, 1], "v": [1.0, math.inf, 2.0, 4.0]})
    r = rolling_metrics(frame, value_column="v", window=2, metrics=("mean",), order_by="t", group_by=["g"], min_periods=1)
    got = dict(zip(zip(r.frame["g"], r.frame["t"]), r.frame["rolling_mean_2"], strict=True))
    assert got[("a", 0)] == 1.0 and math.isnan(got[("a", 1)])
    assert got[("b", 0)] == 2.0 and got[("b", 1)] == 3.0


@pytest.mark.parametrize(
    "column",
    [["1", "2", "3"], ["1,000", "2", "3"], [b"1", b"2", b"3"], [True, False, True], [1.0, "x", 3.0]],
)
def test_non_numeric_values_are_refused_not_coerced(column: list[object]) -> None:
    frame = pd.DataFrame({"t": range(3), "v": column})
    with pytest.raises(ValidationError):
        moving_average(frame, value_column="v", window=2, order_by="t", min_periods=1)


def test_refusal_is_a_library_error() -> None:
    frame = pd.DataFrame({"t": range(3), "v": ["1,000", "2", "3"]})
    with pytest.raises(AIDatasetKitError):
        rolling_metrics(frame, value_column="v", window=2, order_by="t")


def test_numeric_objects_and_nullable_ints_are_accepted() -> None:
    obj = pd.DataFrame({"t": range(3), "v": pd.Series([Decimal("1.5"), None, np.int64(4)], dtype=object)})
    r = moving_average(obj, value_column="v", window=2, order_by="t", min_periods=1)
    assert _same(r.frame["rolling_mean_2"].tolist(), [1.5, 1.5, 4.0])
    nullable = pd.DataFrame({"t": range(3), "v": pd.array([1, None, 3], dtype="Int64")})
    r = moving_average(nullable, value_column="v", window=2, order_by="t", min_periods=1)
    assert _same(r.frame["rolling_mean_2"].tolist(), [1.0, 1.0, 3.0])


def test_value_column_is_not_rewritten() -> None:
    frame = pd.DataFrame({"t": range(3), "v": pd.array([1, None, 3], dtype="Int64")})
    r = moving_average(frame, value_column="v", window=2, order_by="t")
    assert str(r.frame["v"].dtype) == "Int64"
