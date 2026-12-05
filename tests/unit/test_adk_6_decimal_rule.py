"""ADK-6: one rule for decimal.Decimal columns in every layer.

Kind NUMERIC; measurements in float64 with a precision finding; exact sum, min
and max; JSON numbers when float64 holds the value exactly. Generated data only.
"""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core import detect_column_kinds
from aidatasetkit.core.decimals import float_holds_exactly, inexact_decimal_count, is_decimal_column
from aidatasetkit.core.exceptions import SerializationError
from aidatasetkit.core.serialization import json_scalar
from aidatasetkit.core.types import ColumnKind
from aidatasetkit.evidence import AuditBuilder, canonical_json
from aidatasetkit.profiling import DataProfiler, DataQualityInspector
from aidatasetkit.transform import apply_transform, group_aggregate_operation


def _frame(extra: list[Decimal] | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(4)
    amounts = [Decimal(f"{value:.2f}") for value in rng.normal(100.0, 20.0, 40)]
    amounts[3] = None
    if extra:
        amounts[: len(extra)] = extra
    return pd.DataFrame(
        {
            "amount": pd.Series(amounts, dtype=object),
            "group": ["a", "b"] * 20,
            "t": pd.date_range("2024-01-01", periods=40, freq="D"),
        }
    )


def test_a_decimal_column_is_numeric():
    frame = _frame()
    assert detect_column_kinds(frame).mapping["amount"] is ColumnKind.NUMERIC
    profile = DataProfiler().profile(frame).column("amount")
    assert profile.detected_kind is ColumnKind.NUMERIC
    present = [float(v) for v in frame["amount"].dropna()]
    assert profile.numeric.mean == pytest.approx(float(np.mean(present)))
    assert profile.numeric.minimum == pytest.approx(min(present))


def test_it_is_not_reported_as_numbers_stored_as_text():
    codes = DataQualityInspector().inspect(_frame()).codes
    assert "possible_numeric_stored_as_text" not in codes
    assert "decimal_precision_loss" not in codes


def test_mixed_decimal_and_other_numbers_is_numeric_but_text_is_not():
    assert is_decimal_column(pd.Series([Decimal("1.5"), 2, 3.25, None], dtype=object))
    assert not is_decimal_column(pd.Series([Decimal("1.5"), "x"], dtype=object))
    assert not is_decimal_column(pd.Series([Decimal("1.5"), True], dtype=object))
    assert not is_decimal_column(pd.Series([1, 2], dtype=object))  # no Decimal: unchanged
    assert not is_decimal_column(pd.Series([None, None], dtype=object))


def test_digits_beyond_float64_are_reported_not_hidden():
    frame = _frame([Decimal("12345678901234567.89"), Decimal("0.1000000000000000055511151231")])
    issues = DataQualityInspector().inspect(frame).by_code("decimal_precision_loss")
    assert len(issues) == 1
    assert issues[0].details["inexact_count"] == 2
    assert inexact_decimal_count(frame["amount"]) == 2


@pytest.mark.parametrize(
    ("value", "exact"),
    [
        (Decimal("0.10"), True),
        (Decimal("1234567890.12"), True),
        (Decimal("12345678901234567.89"), False),
        (Decimal("NaN"), True),
        (Decimal("-Infinity"), True),
        (Decimal("1E+400"), False),
    ],
)
def test_float_holds_exactly(value, exact):
    assert float_holds_exactly(value) is exact


def test_sum_min_max_stay_exact_and_mean_is_a_float():
    frame = _frame([Decimal("0.10"), Decimal("0.20")])
    out = apply_transform(
        frame,
        group_aggregate_operation(
            ["group"],
            [
                {"column": "amount", "fn": "sum", "name": "total"},
                {"column": "amount", "fn": "min", "name": "low"},
                {"column": "amount", "fn": "mean", "name": "average"},
            ],
        ),
    ).frame
    present = frame.dropna(subset=["amount"])
    expected = present[present["group"] == "a"]["amount"].sum()
    total = out.loc[out["group"] == "a", "total"].iloc[0]
    assert isinstance(total, Decimal) and total == expected
    assert isinstance(out.loc[out["group"] == "a", "low"].iloc[0], Decimal)
    assert isinstance(out.loc[out["group"] == "a", "average"].iloc[0], float)


def test_json_writes_exact_numbers_and_refuses_lost_digits():
    assert (
        canonical_json({"a": Decimal("1.20"), "b": Decimal("NaN")}, indent=None)
        == '{"a":1.2,"b":null}'
    )
    with pytest.raises(SerializationError, match="Decimal"):
        canonical_json({"a": Decimal("12345678901234567.89")})
    with pytest.raises(SerializationError, match="infinity"):
        canonical_json({"a": Decimal("Infinity")})
    # Result-table cells keep the exact text (unchanged since R5-B).
    assert json_scalar(Decimal("1.20")) == "1.20"
    assert json_scalar(Decimal("12345678901234567.89")) == "12345678901234567.89"


def test_an_audit_of_a_decimal_frame_is_written():
    frame = _frame([Decimal("12345678901234567.89")])
    profile = DataProfiler().profile(frame)
    quality = DataQualityInspector().inspect(frame, profile=profile)
    text = canonical_json(AuditBuilder().build(frame, profile=profile, quality=quality).to_dict())
    assert "decimal_precision_loss" in text


def test_statistics_measure_in_float64():
    from aidatasetkit.statistics.guards import to_numeric_strict

    values = to_numeric_strict(
        pd.Series([Decimal("0.10"), None, Decimal("2.5")], dtype=object), "x"
    )
    assert values.dtype == "float64"
    assert values.iloc[0] == 0.1 and np.isnan(values.iloc[1])
