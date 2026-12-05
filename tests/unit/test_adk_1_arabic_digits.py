"""ADK-1: Arabic-Indic digits and counted numeric-coercion failures. Generated data."""

from __future__ import annotations

import pandas as pd
import pytest

from aidatasetkit.core.digits import has_non_ascii_digits, normalize_digits
from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.profiling import DataQualityInspector
from aidatasetkit.transform import (
    apply_transform,
    apply_transform_chunked,
    cast_columns_operation,
)
from aidatasetkit.transform.recipe import operation_from_recipe_step


@pytest.mark.parametrize(
    "text, expected",
    [
        ("١٢٣", "123"),  # Arabic-Indic
        ("۱۲۳", "123"),  # Eastern Arabic-Indic
        ("١٬٢٣٤٫٥", "1234.5"),  # separators
        ("70", "70"),
        ("1,234", "1,234"),  # the ASCII comma is not guessed
    ],
)
def test_normalize_digits(text, expected):
    assert normalize_digits(text) == expected


def test_non_text_is_unchanged():
    assert normalize_digits(5) == 5
    assert normalize_digits(None) is None
    assert not has_non_ascii_digits(123)
    assert has_non_ascii_digits("x٥")


def _frame():
    return pd.DataFrame({"score": ["70", "١٢٣", "88", "absent", None]})


def test_the_reported_case_is_no_longer_silent():
    op = cast_columns_operation([{"column": "score", "to": "number"}], on_error="null")
    result = apply_transform(_frame(), op)
    values = result.frame["score"].tolist()
    assert values[0] == 70.0 and pd.isna(values[1]) and values[2] == 88.0
    assert "cast_non_ascii_digits:score:1" in result.warnings
    assert "cast_failed:score:2" in result.warnings
    assert result.metrics["cast_null_count"] == 2


def test_raise_mode_names_the_digits_and_the_option():
    op = cast_columns_operation([{"column": "score", "to": "number"}])
    with pytest.raises(ValidationError, match="normalize_digits=True"):
        apply_transform(_frame(), op)


def test_normalize_digits_reads_them():
    op = cast_columns_operation(
        [{"column": "score", "to": "number"}], on_error="null", normalize_digits=True
    )
    result = apply_transform(_frame(), op)
    assert result.frame["score"].tolist()[:3] == [70.0, 123.0, 88.0]
    assert result.warnings == ("cast_failed:score:1",)


def test_integer_cast_normalises_too():
    frame = pd.DataFrame({"n": ["۴۲", "7"]})
    op = cast_columns_operation([{"column": "n", "to": "integer"}], normalize_digits=True)
    assert apply_transform(frame, op).frame["n"].tolist() == [42, 7]


def test_warnings_never_quote_values():
    frame = pd.DataFrame({"secret": ["١٢", "s3cr3t-value"]})
    op = cast_columns_operation([{"column": "secret", "to": "number"}], on_error="null")
    for warning in apply_transform(frame, op).warnings:
        assert "s3cr3t" not in warning and "١" not in warning


def test_the_parameter_is_recorded_only_when_on():
    off = cast_columns_operation([{"column": "a", "to": "number"}])
    on = cast_columns_operation([{"column": "a", "to": "number"}], normalize_digits=True)
    assert "normalize_digits" not in off.parameters
    assert on.parameters["normalize_digits"] is True
    with pytest.raises(ValidationError):
        cast_columns_operation([{"column": "a", "to": "number"}], normalize_digits="yes")


def test_chunked_counts_add_up_to_the_whole_frame():
    frame = pd.DataFrame({"v": ["1", "٢", "x", "4", "y", "٦"] * 5})
    op = cast_columns_operation([{"column": "v", "to": "number"}], on_error="null")
    whole = apply_transform(frame, op)
    chunked = apply_transform_chunked(frame, op, chunk_rows=4)
    assert sorted(chunked.warnings) == sorted(whole.warnings)
    assert "cast_failed:v:20" in whole.warnings


def test_a_recipe_step_accepts_the_option():
    op = operation_from_recipe_step(
        0,
        "cast_columns",
        {"casts": [{"column": "a", "to": "number"}], "normalize_digits": True},
    )
    assert op.parameters["normalize_digits"] is True


def test_the_quality_check_counts_arabic_digit_values():
    report = DataQualityInspector().inspect(pd.DataFrame({"s": ["70", "١٢٣", "88"]}))
    (issue,) = report.by_code("possible_numeric_stored_as_text")
    assert issue.details["non_ascii_digit_count"] == 1
    assert "normalize_digits=True" in issue.message
