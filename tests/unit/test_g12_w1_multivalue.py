"""G12-04: multi-value text split / explode / frequencies.

Expected values are counted by hand from the fixtures, not produced by the code
under test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from aidatasetkit.core.exceptions import (
    LibraryResourceLimitError,
    TransformResourceLimitError,
    ValidationError,
)
from aidatasetkit.transform.multivalue import (
    MultiValueLimits,
    MultiValuePolicy,
    multi_value_frequencies,
    split_multi_value,
)


@pytest.fixture
def jobs() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "job_id": ["J1", "J2", "J3", "J4", "J5", "J6"],
            "category": ["data", "data", "web", "web", None, "data"],
            "skills": [
                "Python, SQL, Excel",
                "python;SQL , SQL",
                "JavaScript, , CSS",
                None,
                "SQL",
                "  ",
            ],
        },
        index=[10, 11, 12, 13, 14, 15],
    )


def test_split_exact_rows_and_provenance(jobs: pd.DataFrame) -> None:
    before = jobs.copy(deep=True)
    result = split_multi_value(
        jobs, "skills", id_column="job_id", policy=MultiValuePolicy(delimiters=(",", ";"))
    )
    assert result.values.to_dict(orient="list") == {
        "source_row": [0, 0, 0, 1, 1, 2, 2, 4],
        "source_index": [10, 10, 10, 11, 11, 12, 12, 14],
        "job_id": ["J1", "J1", "J1", "J2", "J2", "J3", "J3", "J5"],
        "position": [0, 1, 2, 0, 1, 0, 1, 0],
        "value": ["Python", "SQL", "Excel", "python", "SQL", "JavaScript", "CSS", "SQL"],
    }
    assert result.row_count == 6
    assert result.missing_rows == 1  # J4
    assert result.rows_without_values == 1  # J6 is whitespace only
    assert result.rows_with_values == 4
    assert result.value_count == 8
    # "J3: ' '" between commas and J6's single blank piece
    assert result.empty_values_dropped == 2
    assert result.duplicates_removed == 1  # second SQL in J2
    assert result.distinct_value_count == 6
    pd.testing.assert_frame_equal(jobs, before)


def test_casefold_merges_case_variants(jobs: pd.DataFrame) -> None:
    policy = MultiValuePolicy(delimiters=(",", ";"), casefold=True)
    freq = multi_value_frequencies(jobs, "skills", policy=policy)
    assert freq.to_records() == [
        {"value": "sql", "occurrences": 3, "rows": 3, "row_share": 3 / 4},
        {"value": "python", "occurrences": 2, "rows": 2, "row_share": 2 / 4},
        {"value": "css", "occurrences": 1, "rows": 1, "row_share": 1 / 4},
        {"value": "excel", "occurrences": 1, "rows": 1, "row_share": 1 / 4},
        {"value": "javascript", "occurrences": 1, "rows": 1, "row_share": 1 / 4},
    ]


def test_case_sensitive_by_default_is_disclosed(jobs: pd.DataFrame) -> None:
    freq = multi_value_frequencies(jobs, "skills", policy=MultiValuePolicy(delimiters=(",", ";")))
    values = freq.table["value"].tolist()
    assert "Python" in values and "python" in values
    assert any("Case-sensitive" in item for item in freq.split.limitations)


def test_grouped_frequencies_and_missing_group(jobs: pd.DataFrame) -> None:
    policy = MultiValuePolicy(delimiters=(",", ";"), casefold=True)
    freq = multi_value_frequencies(jobs, "skills", by="category", policy=policy)
    assert freq.denominators == {"data": 2, "web": 1}
    assert freq.rows_missing_group == 1  # J5 has SQL but no category
    assert freq.to_records() == [
        {"category": "data", "value": "python", "occurrences": 2, "rows": 2, "row_share": 1.0},
        {"category": "data", "value": "sql", "occurrences": 2, "rows": 2, "row_share": 1.0},
        {"category": "data", "value": "excel", "occurrences": 1, "rows": 1, "row_share": 0.5},
        {"category": "web", "value": "css", "occurrences": 1, "rows": 1, "row_share": 1.0},
        {"category": "web", "value": "javascript", "occurrences": 1, "rows": 1, "row_share": 1.0},
    ]


def test_keeping_duplicates_counts_occurrences_separately() -> None:
    frame = pd.DataFrame({"s": ["a,a,b", "a"]})
    policy = MultiValuePolicy(dedupe_within_row=False)
    freq = multi_value_frequencies(frame, "s", policy=policy)
    assert freq.to_records() == [
        {"value": "a", "occurrences": 3, "rows": 2, "row_share": 1.0},
        {"value": "b", "occurrences": 1, "rows": 1, "row_share": 0.5},
    ]
    assert freq.split.duplicates_removed == 0


def test_arabic_and_unicode_normalization() -> None:
    # "é" composed (U+00E9) vs decomposed (e + U+0301) are one value under NFC.
    frame = pd.DataFrame({"s": ["تحليل البيانات، بايثون", "بايثون", "café", "café"]})
    policy = MultiValuePolicy(delimiters=("،",))
    freq = multi_value_frequencies(frame, "s", policy=policy)
    records = {r["value"]: r["rows"] for r in freq.to_records()}
    assert records == {"بايثون": 2, "تحليل البيانات": 1, "café": 2}

    raw = multi_value_frequencies(frame, "s", policy=MultiValuePolicy(delimiters=("،",), unicode_form="none"))
    assert len(raw.table) == 4


def test_top_and_stable_ordering() -> None:
    frame = pd.DataFrame({"s": ["b,a", "a,c", "c,b", "d"]})
    first = multi_value_frequencies(frame, "s", top=3)
    second = multi_value_frequencies(frame.iloc[::-1], "s", top=3)
    # a, b, c each appear in 2 rows -> alphabetical tie-break; d dropped by top.
    assert first.table["value"].tolist() == ["a", "b", "c"]
    assert second.table["value"].tolist() == ["a", "b", "c"]


def test_missing_variants_are_missing_not_values() -> None:
    frame = pd.DataFrame({"s": pd.Series([None, np.nan, pd.NA, "x"], dtype=object)})
    split = split_multi_value(frame, "s")
    assert split.missing_rows == 3
    assert split.values["value"].tolist() == ["x"]


def test_string_dtype_column() -> None:
    frame = pd.DataFrame({"s": pd.array(["a,b", None], dtype="string")})
    split = split_multi_value(frame, "s")
    assert split.values["value"].tolist() == ["a", "b"]
    assert split.missing_rows == 1


def test_non_text_is_refused_not_coerced() -> None:
    with pytest.raises(ValidationError, match="not text"):
        split_multi_value(pd.DataFrame({"s": ["a", 3]}), "s")


def test_delimiter_is_literal_not_regex() -> None:
    split = split_multi_value(pd.DataFrame({"s": ["a.b|c"]}), "s", policy=MultiValuePolicy(delimiters="|"))
    assert split.values["value"].tolist() == ["a.b", "c"]


@pytest.mark.parametrize(
    "kwargs",
    [{"delimiters": ()}, {"delimiters": ("",)}, {"unicode_form": "X"}, {"strip": 1}],
)
def test_invalid_policy(kwargs: dict) -> None:
    with pytest.raises(ValidationError):
        MultiValuePolicy(**kwargs)


def test_unknown_columns_and_bad_arguments(jobs: pd.DataFrame) -> None:
    with pytest.raises(ValidationError):
        split_multi_value(jobs, "nope")
    with pytest.raises(ValidationError):
        multi_value_frequencies(jobs, "skills", by="nope")
    with pytest.raises(ValidationError):
        multi_value_frequencies(jobs, "skills", by="skills")
    with pytest.raises(ValidationError):
        multi_value_frequencies(jobs, "skills", top=0)


@pytest.mark.parametrize(
    ("limits", "frame", "name"),
    [
        (MultiValueLimits(max_rows=1), pd.DataFrame({"s": ["a", "b"]}), "max_rows"),
        (MultiValueLimits(max_values_per_cell=2), pd.DataFrame({"s": ["a,b,c"]}), "max_values_per_cell"),
        (MultiValueLimits(max_total_values=3), pd.DataFrame({"s": ["a,b", "c,d"]}), "max_total_values"),
        (MultiValueLimits(max_cell_length=3), pd.DataFrame({"s": ["a,b,c"]}), "max_cell_length"),
    ],
)
def test_resource_limits(limits: MultiValueLimits, frame: pd.DataFrame, name: str) -> None:
    with pytest.raises(TransformResourceLimitError) as info:
        split_multi_value(frame, "s", limits=limits)
    assert info.value.limit_name == name
    assert isinstance(info.value, LibraryResourceLimitError)


def test_summary_holds_no_source_values(jobs: pd.DataFrame) -> None:
    summary = split_multi_value(jobs, "skills").summary()
    text = repr(summary)
    for secret in ("Python", "SQL", "Excel", "JavaScript", "CSS"):
        assert secret not in text
    assert summary["value_count"] == 8  # ";" is not a delimiter by default
