"""G12-01 / G12-04 / G12-07: structured opportunity and profile records.

Every expected number below is counted by hand from the literal fixtures.
"""

from __future__ import annotations

import copy

import pandas as pd
import pytest
from aidatasetkit import AIDataFacade
from aidatasetkit.core.exceptions import KeyLimitError, MalformedInputError, RecordLimitError
from aidatasetkit.ingestion import FlattenLimits, flatten_records, load_table
from aidatasetkit.profiling.profiler import DataProfiler
from aidatasetkit.transform import (
    MultiValuePolicy,
    apply_transform,
    group_aggregate_operation,
    multi_value_frequencies,
    parse_dates_operation,
)

OPPORTUNITIES = [
    {
        "opportunity_id": "OP-1",
        "category": "Data",
        "status": "open",
        "posted": "2026-01-05",
        "experience": {"min_years": 2, "level": "mid"},
        "skills": ["Python", "SQL"],
    },
    {
        "opportunity_id": "OP-2",
        "category": "Data",
        "status": "closed",
        "posted": "2026-01-20",
        "experience": {"min_years": 5, "level": "senior"},
        "skills": ["Python", "Spark", "SQL"],
    },
    {
        "opportunity_id": "OP-3",
        "category": "تطوير الويب",
        "status": "open",
        "posted": "2026-02-03",
        "experience": {"min_years": 1, "level": "junior"},
        "skills": ["JavaScript", "CSS"],
    },
    {
        "opportunity_id": "OP-4",
        "category": "تطوير الويب",
        "status": "open",
        "posted": "2026-02-10",
        "experience": {"min_years": None, "level": "mid"},
        "skills": [],
    },
    {
        "opportunity_id": "OP-5",
        "category": "Data",
        "status": "open",
        "posted": "2026-02-11",
        "experience": {"min_years": 3, "level": "mid"},
    },
]

PROFILES = [
    {"profile_id": "P1", "headline": "Data analyst", "location": {"city": "Riyadh", "country": "SA"},
     "years_experience": 4, "skills": ["SQL", "Excel", "Power BI"]},
    {"profile_id": "P2", "headline": "مهندس بيانات", "location": {"city": "Jeddah", "country": "SA"},
     "years_experience": 7, "skills": ["Python", "SQL", "Spark"]},
    {"profile_id": "P3", "headline": "Frontend developer", "location": {"city": "Khartoum", "country": "SD"},
     "years_experience": 2, "skills": ["JavaScript", "CSS", "SQL"]},
]


def test_flatten_is_exact_and_keeps_grain() -> None:
    before = copy.deepcopy(OPPORTUNITIES)
    flat = flatten_records(OPPORTUNITIES)
    assert len(flat.records) == 5
    assert flat.columns == (
        "opportunity_id", "category", "status", "posted",
        "experience.min_years", "experience.level", "skills",
    )
    assert flat.nested_columns == ("experience",)
    assert flat.list_columns == ("skills",)
    assert flat.records[1] == {
        "opportunity_id": "OP-2", "category": "Data", "status": "closed",
        "posted": "2026-01-20", "experience.min_years": 5, "experience.level": "senior",
        "skills": ["Python", "Spark", "SQL"],
    }
    assert "skills" not in flat.records[4]
    assert OPPORTUNITIES == before
    assert "OP-1" not in repr(flat.summary())


def test_opportunity_pipeline_end_to_end() -> None:
    flat = flatten_records(OPPORTUNITIES, list_join="|")
    loaded = load_table(list(flat.records))
    frame = loaded.frame
    assert frame.shape == (5, 7)
    assert frame["skills"].tolist()[:4] == ["Python|SQL", "Python|Spark|SQL", "JavaScript|CSS", ""]
    assert pd.isna(frame["skills"].iloc[4])
    assert any("1 of 5 records" in note for note in loaded.metadata.warnings)

    # Profiling works on the joined encoding (lists themselves are refused).
    profile = DataProfiler().profile(frame)
    skills_profile = {c.name: c for c in profile.column_profiles}["skills"]
    assert skills_profile.missing_count == 1

    dated = apply_transform(frame, parse_dates_operation(["posted"], format="%Y-%m-%d")).frame
    assert str(dated["posted"].dtype).startswith("datetime64")

    by_category = apply_transform(
        dated,
        group_aggregate_operation(
            ["category", "status"],
            [
                {"column": "opportunity_id", "fn": "count", "name": "opportunities"},
                {"column": "experience.min_years", "fn": "mean", "name": "mean_min_years"},
            ],
        ),
    ).frame
    rows = {
        (r["category"], r["status"]): (r["opportunities"], r["mean_min_years"])
        for r in by_category.to_dict(orient="records")
    }
    assert rows[("Data", "open")] == (2, 2.5)  # OP-1 (2), OP-5 (3)
    assert rows[("Data", "closed")] == (1, 5.0)
    count, mean = rows[("تطوير الويب", "open")]
    assert count == 2 and mean == 1.0  # OP-4 has no min_years

    freq = multi_value_frequencies(
        frame, "skills", by="category", policy=MultiValuePolicy(delimiters="|")
    )
    assert freq.denominators == {"Data": 2, "تطوير الويب": 1}
    assert freq.split.missing_rows == 1  # OP-5 has no skills field
    assert freq.split.rows_without_values == 1  # OP-4 has an empty list
    assert freq.to_records() == [
        {"category": "Data", "value": "Python", "occurrences": 2, "rows": 2, "row_share": 1.0},
        {"category": "Data", "value": "SQL", "occurrences": 2, "rows": 2, "row_share": 1.0},
        {"category": "Data", "value": "Spark", "occurrences": 1, "rows": 1, "row_share": 0.5},
        {"category": "تطوير الويب", "value": "CSS", "occurrences": 1, "rows": 1, "row_share": 1.0},
        {"category": "تطوير الويب", "value": "JavaScript", "occurrences": 1, "rows": 1, "row_share": 1.0},
    ]


def test_list_cells_split_directly_without_joining() -> None:
    frame = load_table(list(flatten_records(OPPORTUNITIES).records)).frame
    freq = multi_value_frequencies(frame, "skills")
    counts = {r["value"]: r["rows"] for r in freq.to_records()}
    assert counts == {"Python": 2, "SQL": 2, "CSS": 1, "JavaScript": 1, "Spark": 1}


def test_profiles_through_facade() -> None:
    facade = AIDataFacade(target="years_experience")
    flat = facade.flatten_records(PROFILES, list_join="|")
    frame = load_table(list(flat.records)).frame
    assert list(frame.columns) == [
        "profile_id", "headline", "location.city", "location.country", "years_experience", "skills",
    ]
    assert frame["years_experience"].sum() == 13
    freq = facade.multi_value_frequencies(
        frame, "skills", by="location.country", policy=MultiValuePolicy(delimiters="|")
    )
    sql = [r for r in freq.to_records() if r["value"] == "SQL"]
    assert sql == [
        {"location.country": "SA", "value": "SQL", "occurrences": 2, "rows": 2, "row_share": 1.0},
        {"location.country": "SD", "value": "SQL", "occurrences": 1, "rows": 1, "row_share": 1.0},
    ]
    split = facade.split_multi_value(frame, "skills", id_column="profile_id",
                                     policy=MultiValuePolicy(delimiters="|"))
    assert split.values["profile_id"].tolist() == ["P1"] * 3 + ["P2"] * 3 + ["P3"] * 3


@pytest.mark.parametrize(
    ("records", "kwargs", "message"),
    [
        ([{"a": [{"b": 1}]}], {}, "grain"),
        ([{"a.b": 1}], {}, "separator"),
        (["not a mapping"], {}, "not a mapping"),
        ([{"a": {"b": 1}, "a.b": 2}], {"separator": "_"}, None),
        ([{"a": object()}], {}, "unsupported"),
        ([{"s": ["x|y"]}], {"list_join": "|"}, "lossy"),
        ([{"s": [""]}], {"list_join": "|"}, "losslessly"),
        ([{"s": [1]}], {"list_join": "|"}, "text lists only"),
        ([{1: "x"}], {}, "non-text"),
    ],
)
def test_flatten_refusals(records: list, kwargs: dict, message: str | None) -> None:
    if message is None:
        # "a_b" from nesting does not collide with the literal key "a.b".
        assert flatten_records(records, **kwargs).columns == ("a_b", "a.b")
        return
    with pytest.raises(MalformedInputError, match=message):
        flatten_records(records, **kwargs)


def test_flatten_collision_is_prevented_by_separator_rule() -> None:
    # A literal key containing the separator could collide with a nested path,
    # so it is refused up front.
    with pytest.raises(MalformedInputError, match="separator"):
        flatten_records([{"a": {"b": 1}, "a_b": 2}], separator="_")


def test_flatten_limits() -> None:
    with pytest.raises(RecordLimitError):
        flatten_records([{"a": 1}, {"a": 2}], limits=FlattenLimits(max_records=1))
    with pytest.raises(KeyLimitError):
        flatten_records([{"a": 1, "b": 2}], limits=FlattenLimits(max_keys_per_record=1))
    with pytest.raises(KeyLimitError):
        flatten_records([{"a": [1, 2]}], limits=FlattenLimits(max_list_length=1))
    with pytest.raises(MalformedInputError, match="max_depth"):
        flatten_records([{"a": {"b": {"c": 1}}}], limits=FlattenLimits(max_depth=2))


def test_generator_input_is_consumed_once() -> None:
    flat = flatten_records(({"i": i} for i in range(3)))
    assert [r["i"] for r in flat.records] == [0, 1, 2]
