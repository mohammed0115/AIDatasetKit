"""Fixes for the independent R8 review (RV8-001); the oracle is a plain Python check."""
import pandas as pd
import pytest

from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.transform import apply_transform, pivot_operation


def _pivot(frame: pd.DataFrame, index: tuple[str, ...] = ("k",), columns: str = "c"):
    return apply_transform(frame, pivot_operation(index=index, columns=columns, values="v"))


@pytest.mark.parametrize("labels", [[1, True], [0, False], [1.0, True], [True, 1]])
def test_rv8_001_pivot_refuses_bool_and_equal_number_in_columns(labels):
    frame = pd.DataFrame({"k": ["a", "a"], "c": pd.Series(labels, dtype=object), "v": [1, 2]})
    with pytest.raises(ValidationError, match="bool and a number"):
        _pivot(frame)


def test_rv8_001_pivot_refuses_overlap_in_index():
    frame = pd.DataFrame({"k": pd.Series([1, True], dtype=object), "c": ["x", "x"], "v": [1, 2]})
    with pytest.raises(ValidationError, match="'k'"):
        _pivot(frame)


def test_rv8_001_pivot_keeps_unrelated_mixes():
    # True next to 2 is not an equal pair; 1 and 1.0 are one numeric value (D-064).
    frame = pd.DataFrame({"k": ["a", "a", "a"], "c": pd.Series([True, 2, 2], dtype=object), "v": [1, 2, 3]})
    out = _pivot(frame).frame
    assert sorted(c for c in out.columns if c != "k") == sorted({str(True), str(2)})
    nums = pd.DataFrame({"k": ["a", "a"], "c": pd.Series([1, 1.0], dtype=object), "v": [1, 2]})
    out2 = _pivot(nums).frame
    assert out2.shape == (1, 2) and out2.iloc[0, 1] == 3
