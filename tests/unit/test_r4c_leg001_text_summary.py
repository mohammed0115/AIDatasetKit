"""LEG-001 (R4-C): text-length statistics cover genuine strings only.

The oracle is plain Python: keep the values that are ``str`` instances and take
``len`` of each. ``astype(str)`` used to measure the text form of booleans,
dates, numbers, bytes and numeric categories as if it were text.
"""

from __future__ import annotations

import datetime
import decimal
from typing import Any

import pandas as pd
import pytest

from aidatasetkit.profiling import DataProfiler


def _text(values: Any) -> Any:
    frame = pd.DataFrame({"c": values, "k": range(len(values))})
    return DataProfiler().profile(frame).column("c").text


def _oracle(values: list[Any]) -> tuple[int | None, int | None, float | None, int]:
    strings = [value for value in values if isinstance(value, str)]
    if not strings:
        return (None, None, None, 0)
    lengths = [len(value) for value in strings]
    return (min(lengths), max(lengths), sum(lengths) / len(lengths), lengths.count(0))


def _summary(text: Any) -> tuple[int | None, int | None, float | None, int]:
    return (text.min_length, text.max_length, text.mean_length, text.empty_string_count)


CASES = {
    "mixed_int_and_text": [1234, "ab", None, "x"],
    "date_among_text": [datetime.date(2020, 1, 1), "x", "yy"],
    "datetime_among_text": [datetime.datetime(2020, 1, 1, 12), "x", "yy"],
    "decimal_among_text": [decimal.Decimal("1.5"), "abc", "abc"],
    "float_among_text": [3.14159, "abc", "abc"],
    "arabic_emoji_combining": ["مرحبا", "😀", "é", ""],
    "plain_text_with_empty": ["ok", "", "ok", "", "x"],
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_lengths_match_the_plain_python_oracle(name: str) -> None:
    values = CASES[name]
    text = _text(pd.Series(values, dtype=object))
    assert text is not None
    assert _summary(text) == pytest.approx(_oracle(values))


def test_audit_example_mixed_column() -> None:
    # The register's own example: max 2, mean 1.5 (was max 4, mean 2.33).
    text = _text(pd.Series([1234, "ab", None, "x"], dtype=object))
    assert (text.max_length, text.mean_length) == (2, 1.5)


@pytest.mark.parametrize(
    "values",
    [
        pd.Series([True, False, True], dtype=object),
        pd.Series([b"", b"ab", b"c"], dtype=object),
        pd.Categorical([10000, 2, 2]),
    ],
    ids=["booleans", "bytes", "numeric_categories"],
)
def test_columns_without_strings_have_no_length_statistics(values: Any) -> None:
    text = _text(values)
    if text is None:  # not profiled as categorical at all: nothing measured
        return
    assert _summary(text) == (None, None, None, 0)


def test_empty_bytes_is_not_an_empty_string() -> None:
    text = _text(pd.Series([b"", "a", "bb"], dtype=object))
    assert text is not None
    assert text.empty_string_count == 0
    assert (text.min_length, text.max_length) == (1, 2)


def test_string_categories_are_measured() -> None:
    text = _text(pd.Categorical(["a", "bb", "bb"]))
    assert text is not None
    assert _summary(text) == pytest.approx((1, 2, 5 / 3, 0))


def test_string_dtype_column_is_unchanged() -> None:
    values = pd.Series(["a", "", None, "ccc"], dtype="string")
    text = _text(values)
    assert text is not None
    assert _summary(text) == pytest.approx((0, 3, 4 / 3, 1))
