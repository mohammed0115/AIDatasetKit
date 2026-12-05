"""ADK-7: phone-like values (a '+' and 8 to 15 digits) are never read as numbers.

Generated data only; the numbers below are fictitious.
"""

from __future__ import annotations

import pandas as pd
import pytest

from aidatasetkit.core.digits import PHONE_LIKE
from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.ingestion import load_table
from aidatasetkit.ingestion.text_values import is_code_token
from aidatasetkit.profiling import DataQualityInspector
from aidatasetkit.transform import apply_transform, cast_columns_operation


@pytest.mark.parametrize(
    "token, expected",
    [
        ("+966500000001", True),
        ("+12025550100", True),
        (" +4930123456 ", True),
        ("+1234567", False),  # 7 digits: a signed quantity, not a phone
        ("+1234567890123456", False),  # 16 digits: beyond E.164
        ("966500000001", False),
        ("+96650000.1", False),
    ],
)
def test_the_phone_pattern(token, expected):
    assert (PHONE_LIKE.fullmatch(token) is not None) is expected


def test_phone_tokens_are_code_tokens():
    assert is_code_token("+966500000001", float_column=False)
    assert not is_code_token("+12", float_column=False)


def test_a_csv_phone_column_stays_text_with_a_note(tmp_path):
    path = tmp_path / "phones.csv"
    path.write_text(
        "phone,qty\n+966500000001,1\n+966500000002,2\n+12025550100,3\n", encoding="utf-8"
    )
    loaded = load_table(path)
    assert loaded.frame["phone"].tolist() == ["+966500000001", "+966500000002", "+12025550100"]
    assert pd.api.types.is_integer_dtype(loaded.frame["qty"])
    assert any("'phone'" in note and "phone numbers" in note for note in loaded.metadata.warnings)


def test_a_plain_signed_integer_column_is_still_numeric(tmp_path):
    path = tmp_path / "signed.csv"
    path.write_text("delta,n\n+5,1\n-3,2\n+120,3\n", encoding="utf-8")
    loaded = load_table(path)
    assert pd.api.types.is_integer_dtype(loaded.frame["delta"])
    assert loaded.metadata.warnings == ()


def test_casting_phones_to_number_is_refused():
    frame = pd.DataFrame({"phone": ["+966500000001", "+12025550100"]})
    with pytest.raises(ValidationError, match="phone numbers"):
        apply_transform(frame, cast_columns_operation([{"column": "phone", "to": "number"}]))


def test_casting_phones_with_on_error_null_warns_and_never_strips_the_plus():
    frame = pd.DataFrame({"phone": ["+966500000001", "42", None]})
    result = apply_transform(
        frame,
        cast_columns_operation([{"column": "phone", "to": "integer"}], on_error="null"),
    )
    values = result.frame["phone"].tolist()
    assert pd.isna(values[0]) and values[1] == 42 and pd.isna(values[2])
    assert "cast_phone_like:phone:1" in result.warnings
    assert all("966500000001" not in warning for warning in result.warnings)


def test_the_quality_check_does_not_suggest_converting_phones():
    frame = pd.DataFrame({"phone": ["+966500000001", "+966500000002", "+12025550100", "n/a"]})
    report = DataQualityInspector().inspect(frame)
    assert not report.by_code("possible_numeric_stored_as_text")
