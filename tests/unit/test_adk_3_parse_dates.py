"""ADK-3: parse_dates never drops values silently; several formats; mixed formats.

Generated data only.
"""

from __future__ import annotations

import pandas as pd
import pytest

from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.transform import (
    apply_transform,
    apply_transform_chunked,
    parse_dates_operation,
)
from aidatasetkit.transform.chunked import chunking_refusal
from aidatasetkit.transform.recipe import operation_from_recipe_step


def _frame():
    return pd.DataFrame({"d": ["2024-01-05", "05/02/2024", "bad", None, "31/12/2024"]})


def test_null_mode_counts_and_warns_failures():
    op = parse_dates_operation(["d"], format="%Y-%m-%d", on_error="null")
    result = apply_transform(_frame(), op)
    assert result.frame["d"].isna().sum() == 4
    assert result.warnings == ("parse_dates_failed:d:3",)


def test_raise_mode_still_raises():
    with pytest.raises(ValidationError, match="could not parse 3"):
        apply_transform(_frame(), parse_dates_operation(["d"], format="%Y-%m-%d"))


def test_several_formats_are_tried_in_order_and_mixing_is_reported():
    op = parse_dates_operation(["d"], formats=["%Y-%m-%d", "%d/%m/%Y"], on_error="null")
    result = apply_transform(_frame(), op)
    assert result.frame["d"].tolist()[:2] == [
        pd.Timestamp("2024-01-05"),
        pd.Timestamp("2024-02-05"),
    ]
    assert result.frame["d"].iloc[4] == pd.Timestamp("2024-12-31")
    assert "mixed_date_formats:d:0=1,1=2" in result.warnings
    assert "parse_dates_failed:d:1" in result.warnings


def test_a_single_used_format_is_not_mixed():
    frame = pd.DataFrame({"d": ["2024-01-05", "2024-02-06"]})
    op = parse_dates_operation(["d"], formats=["%Y-%m-%d", "%d/%m/%Y"])
    assert apply_transform(frame, op).warnings == ()


def test_day_month_ambiguity_is_refused_not_guessed():
    frame = pd.DataFrame({"d": ["05/02/2024", "31/12/2024"]})
    op = parse_dates_operation(["d"], formats=["%d/%m/%Y", "%m/%d/%Y"])
    with pytest.raises(ValidationError, match="more than one of the declared formats"):
        apply_transform(frame, op)
    lenient = parse_dates_operation(["d"], formats=["%d/%m/%Y", "%m/%d/%Y"], on_error="null")
    result = apply_transform(frame, lenient)
    assert result.frame["d"].iloc[0] == pd.Timestamp("2024-02-05")  # first format's reading
    assert "ambiguous_dates:d:1" in result.warnings


def test_warnings_never_quote_values():
    frame = pd.DataFrame({"d": ["2024-01-05", "private-note-123"]})
    op = parse_dates_operation(["d"], format="%Y-%m-%d", on_error="null")
    assert all("private" not in w for w in apply_transform(frame, op).warnings)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"format": "%Y", "formats": ["%Y"]},
        {"formats": []},
        {"formats": "%Y"},
        {"formats": ["%Y", "%Y"]},
        {"formats": ["%Y", ""]},
    ],
)
def test_exactly_one_valid_format_source(kwargs):
    with pytest.raises(ValidationError):
        parse_dates_operation(["d"], **kwargs)


def test_single_format_parameters_keep_their_shape():
    op = parse_dates_operation(["d"], format="%Y-%m-%d")
    assert set(op.parameters) == {"columns", "format", "on_error", "utc"}
    op = parse_dates_operation(["d"], formats=["%Y-%m-%d"])
    assert op.parameters["formats"] == ("%Y-%m-%d",)


def test_chunked_single_format_totals_match_and_several_formats_are_not_chunked():
    frame = pd.DataFrame({"d": ["2024-01-05", "x", "2024-02-01", "y"] * 6})
    op = parse_dates_operation(["d"], format="%Y-%m-%d", on_error="null")
    assert apply_transform_chunked(frame, op, chunk_rows=5).warnings == ("parse_dates_failed:d:12",)
    several = parse_dates_operation(["d"], formats=["%Y-%m-%d", "%d/%m/%Y"], on_error="null")
    assert chunking_refusal(several) is not None
    assert chunking_refusal(parse_dates_operation(["d"], formats=["%Y"])) is None


def test_a_recipe_step_accepts_formats():
    op = operation_from_recipe_step(
        0, "parse_dates", {"columns": ["d"], "formats": ["%Y-%m-%d", "%d/%m/%Y"]}
    )
    assert op.parameters["formats"] == ("%Y-%m-%d", "%d/%m/%Y")
