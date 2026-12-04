"""PERF-005 (R5-B): ``multi_value_frequencies`` is faster and changes no result.

The oracle is the pre-R5-B implementation (``7fdb45f``), copied verbatim below
with only the three function names prefixed ``_old_``: ``_is_missing``,
``split_multi_value`` and ``multi_value_frequencies``. The helpers it calls and
that R5-B did not change (``_cell_pieces``, ``_normalise``, the dataclasses) are
taken from the module; ``_cell_pieces`` calls the new ``_is_missing``, which is
itself checked against ``_old_is_missing`` here.

Every comparison is on the full observable output: the frequency table (values,
Python types and dtypes), ``to_dict()`` (denominators and their order),
``to_records()``, the exploded split frame and ``summary()``, or the exception
type and message.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Hashable
from typing import Any

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.arguments import require_instance, require_label
from aidatasetkit.core.exceptions import (
    SerializationError,
    TransformResourceLimitError,
    ValidationError,
)
from aidatasetkit.statistics.frequency import bool_number_overlap
from aidatasetkit.transform import multivalue
from aidatasetkit.transform.multivalue import (
    MultiValueFrequencies,
    MultiValueLimits,
    MultiValuePolicy,
    MultiValueSplit,
    _cell_pieces,
    _normalise,
    multi_value_frequencies,
)

# --------------------------------------------------------------------------- #
# Verbatim pre-R5-B implementation (oracle).
# --------------------------------------------------------------------------- #


def _old_is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (list, tuple, dict)):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _old_split_multi_value(
    frame: pd.DataFrame,
    column: str,
    *,
    policy: MultiValuePolicy | None = None,
    id_column: str | None = None,
    limits: MultiValueLimits | None = None,
) -> MultiValueSplit:
    """Explode one multi-value text column into one row per value.

    Missing cells (``None``/``NaN``/``pd.NA``) produce no values and are
    counted in ``missing_rows``. A present cell that yields no value after the
    policy (for example ``""`` or ``" , "``) is counted in
    ``rows_without_values``. A list or tuple of text (as produced by structured
    records) is taken as already split. Other non-text cells are refused with
    :class:`ValidationError` rather than silently converted.

    Raises:
        ValidationError: unknown column, duplicate columns, non-text cells.
        TransformResourceLimitError: a configured limit is exceeded.
    """
    policy = (
        MultiValuePolicy()
        if policy is None
        else require_instance(policy, MultiValuePolicy, name="policy")
    )
    limits = (
        MultiValueLimits()
        if limits is None
        else require_instance(limits, MultiValueLimits, name="limits")
    )
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError("split_multi_value requires a pandas DataFrame.")
    if frame.columns.duplicated().any():
        raise ValidationError("split_multi_value requires unique column names.")
    require_label(column, name="column")
    for name in (column, id_column):
        if name is not None and require_label(name, name="column") not in frame.columns:
            raise ValidationError(f"Column {name!r} is not in the frame.")
    rows = len(frame)
    if rows > limits.max_rows:
        raise TransformResourceLimitError(
            f"Frame exceeds the multi-value row limit ({rows} > {limits.max_rows}).",
            limit_name="max_rows",
            configured_limit=limits.max_rows,
            observed_value=rows,
        )

    source_rows: list[int] = []
    source_index: list[Any] = []
    ids: list[Any] = []
    positions: list[int] = []
    values: list[str] = []
    missing = without = empty_dropped = duplicates = 0
    id_values = frame[id_column].tolist() if id_column is not None else None

    for row_number, (label, cell) in enumerate(frame[column].items()):
        if _old_is_missing(cell):
            missing += 1
            continue
        pieces = _cell_pieces(cell, column, row_number, policy, limits)
        seen: set[str] = set()
        kept: list[str] = []
        for raw in pieces:
            value = _normalise(raw, policy)
            if value == "" and policy.drop_empty:
                empty_dropped += 1
                continue
            if policy.dedupe_within_row:
                if value in seen:
                    duplicates += 1
                    continue
                seen.add(value)
            kept.append(value)
        if len(kept) > limits.max_values_per_cell:
            raise TransformResourceLimitError(
                f"Row {row_number} yields more values than allowed.",
                limit_name="max_values_per_cell",
                configured_limit=limits.max_values_per_cell,
                observed_value=len(kept),
            )
        if not kept:
            without += 1
            continue
        if len(values) + len(kept) > limits.max_total_values:
            raise TransformResourceLimitError(
                "Exploded value count exceeds the configured total.",
                limit_name="max_total_values",
                configured_limit=limits.max_total_values,
                observed_value=len(values) + len(kept),
            )
        for position, value in enumerate(kept):
            source_rows.append(row_number)
            source_index.append(label)
            if id_values is not None:
                ids.append(id_values[row_number])
            positions.append(position)
            values.append(value)

    data: dict[str, Any] = {"source_row": source_rows, "source_index": source_index}
    if id_column is not None:
        data[id_column] = ids
    data["position"] = positions
    data["value"] = values
    exploded = pd.DataFrame(data)
    exploded["source_row"] = exploded["source_row"].astype("int64")
    exploded["position"] = exploded["position"].astype("int64")
    exploded["value"] = exploded["value"].astype(object)

    limitations = [
        "Values are split on literal delimiters only; no semantic matching or synonym merging.",
    ]
    if not policy.casefold:
        limitations.append("Case-sensitive: values differing only in case are distinct.")
    return MultiValueSplit(
        column=column,
        policy=policy,
        values=exploded,
        row_count=rows,
        missing_rows=missing,
        rows_without_values=without,
        value_count=len(values),
        empty_values_dropped=empty_dropped,
        duplicates_removed=duplicates,
        distinct_value_count=len(set(values)),
        limitations=tuple(limitations),
    )


def _old_multi_value_frequencies(
    frame: pd.DataFrame,
    column: str,
    *,
    by: str | None = None,
    policy: MultiValuePolicy | None = None,
    limits: MultiValueLimits | None = None,
    top: int | None = None,
) -> MultiValueFrequencies:
    """Count values of a multi-value column, overall or within groups of ``by``.

    Rows whose ``by`` value is missing form no group: they are excluded from
    grouped counts and their number is reported in ``rows_missing_group``. ``top`` keeps the first ``top`` values per group
    after deterministic ordering.
    """
    if by is not None and require_label(by, name="by") not in frame.columns:
        raise ValidationError(f"Column {by!r} is not in the frame.")
    if by is not None and by == column:
        raise ValidationError("The grouping column must differ from the value column.")
    if top is not None and (type(top) is not int or top < 1):
        raise ValidationError("top must be a positive integer.")
    split = _old_split_multi_value(frame, column, policy=policy, limits=limits)
    exploded = split.values

    groups: list[Any]
    missing_group_rows: set[int] = set()
    if by is None:
        groups = [None] * len(exploded)
        rows_per_group: dict[Hashable, set[int]] = {None: set(exploded["source_row"])}
    else:
        group_values = frame[by].tolist()
        groups = [group_values[row] for row in exploded["source_row"]]
        rows_per_group = {}
        for row, group in zip(exploded["source_row"], groups):
            if _old_is_missing(group):
                missing_group_rows.add(int(row))
                continue
            rows_per_group.setdefault(group, set()).add(int(row))

    occurrences: Counter[tuple[Any, str]] = Counter()
    containing: dict[tuple[Any, str], set[int]] = {}
    for row, group, value in zip(exploded["source_row"], groups, exploded["value"]):
        if by is not None and _old_is_missing(group):
            continue
        key = (group, value)
        occurrences[key] += 1
        containing.setdefault(key, set()).add(int(row))

    denominators = {group: len(rows) for group, rows in rows_per_group.items()}
    records = [
        {
            "group": group,
            "value": value,
            "occurrences": count,
            "rows": len(containing[(group, value)]),
            "row_share": len(containing[(group, value)]) / denominators[group],
        }
        for (group, value), count in occurrences.items()
    ]
    records.sort(key=lambda r: (str(r["group"]), -r["rows"], r["value"]))
    if top is not None:
        kept: list[dict[str, Any]] = []
        per_group: Counter[Any] = Counter()
        for record in records:
            if per_group[record["group"]] < top:
                kept.append(record)
                per_group[record["group"]] += 1
        records = kept
    columns = ["group", "value", "occurrences", "rows", "row_share"]
    table = pd.DataFrame(records, columns=columns)
    if by is None:
        table = table.drop(columns="group")
    else:
        table = table.rename(columns={"group": by})
    table = table.reset_index(drop=True)
    return MultiValueFrequencies(
        split=split,
        group_column=by,
        table=table,
        denominators=denominators,
        rows_missing_group=len(missing_group_rows),
    )


# --------------------------------------------------------------------------- #
# Differential tests.
# --------------------------------------------------------------------------- #


class _Text(str):
    """A ``str`` subclass: must never be served from the normalisation cache."""


_ATOMS: list[Any] = [
    "a", "A", "b", " b ", "e\u0301", "\u00e9", "\ufb01", "", " ", "Py", "py",
    "x;y", _Text("a"), _Text(" z"),
]
_GROUPS: list[Any] = ["g1", "g2", 1, 1.0, True, None, float("nan"), pd.NA, "1", 0, False]


def _cell(rng: random.Random) -> Any:
    draw = rng.random()
    if draw < 0.01:
        return 5
    if draw < 0.015:
        return [1]
    if draw < 0.08:
        return None
    if draw < 0.12:
        return float("nan")
    if draw < 0.2:
        return [rng.choice([*_ATOMS, None]) for _ in range(rng.randint(0, 4))]
    return rng.choice([",", ";", ", "]).join(
        rng.choice(_ATOMS) for _ in range(rng.randint(0, 5))
    )


def _typed(frame: pd.DataFrame) -> list[list[tuple[str, str]]]:
    return [
        [(type(value).__name__, repr(value)) for value in row]
        for row in frame.itertuples(index=False, name=None)
    ]


def _observe(function: Any, frame: pd.DataFrame, kwargs: dict[str, Any]) -> Any:
    try:
        result = function(frame, "s", **kwargs)
    except Exception as error:  # noqa: BLE001 - the oracle comparison covers errors too
        return ("error", type(error).__name__, str(error))
    table, split = result.table, result.split.values
    return (
        _evidence(result),
        [(str(c), str(table[c].dtype)) for c in table.columns],
        _typed(table),
        repr(result.to_records()),
        [(str(c), str(split[c].dtype)) for c in split.columns],
        _typed(split),
        repr(result.split.summary()),
    )


def _evidence(result: Any) -> str:
    """``to_dict()``, or the refusal R5-B added for denominators sharing a text form.

    The sweep after PERF-005 made ``to_dict`` refuse groups such as ``1`` and
    ``"1"`` (which the old implementation merged into one JSON key). So a
    refusal on either side is normalised to the same marker exactly when two
    denominator keys share a text form; every other ``to_dict`` must be equal.
    """
    texts = [str(key) for key in result.denominators]
    collides = len(set(texts)) != len(texts)
    try:
        payload = result.to_dict()
    except SerializationError:
        assert collides
        return "refused: denominators share a text form"
    if collides:  # only the old implementation gets here
        return "refused: denominators share a text form"
    return repr(payload)


_POLICIES: list[dict[str, Any]] = [
    {},
    {"by": "g"},
    {"by": "g", "top": 2},
    {"by": "g", "policy": MultiValuePolicy(
        delimiters=(",", ";"), casefold=True, unicode_form="NFKC")},
    {"policy": MultiValuePolicy(
        strip=False, drop_empty=False, dedupe_within_row=False, unicode_form="none")},
    {"by": "g", "policy": MultiValuePolicy(dedupe_within_row=False)},
    {"by": "g", "limits": MultiValueLimits(
        max_values_per_cell=3, max_total_values=30, max_cell_length=12)},
]


@pytest.mark.parametrize("seed", range(4))
def test_frequencies_identical_to_the_pre_r5b_implementation(seed: int) -> None:
    rng = random.Random(seed)
    compared = errors = 0
    for trial in range(60):
        rows = rng.randint(0, 40)
        cells = [_cell(rng) for _ in range(rows)]
        frame = pd.DataFrame({
            "s": pd.Series(cells, dtype=object),
            "g": pd.Series([rng.choice(_GROUPS) for _ in range(rows)], dtype=object),
        })
        if trial % 5 == 0 and rows:
            text_only = frame["s"].map(lambda c: c if isinstance(c, str) else None)
            frame["s"] = text_only.astype("string")
        for kwargs in _POLICIES:
            expected = _observe(_old_multi_value_frequencies, frame, kwargs)
            observed = _observe(multi_value_frequencies, frame, kwargs)
            compared += 1
            if "by" in kwargs and bool_number_overlap(frame["g"]):
                # R5-C (D-064, NEW-R5B-001): True and 1 (False and 0) as groups
                # are refused before splitting; the old code merged them.
                assert observed[:2] == ("error", "ValidationError"), (seed, trial)
                assert "boolean and a number equal to it" in observed[2]
                continue
            assert observed == expected, (seed, trial)
            errors += expected[0] == "error"
    assert compared == 60 * len(_POLICIES)
    assert 0 < errors < compared  # both paths are exercised


def test_frequencies_identical_on_the_perf005_workload() -> None:
    """The measured workload (``t13_sqlite_context_perf.py``), at test size."""
    rng = np.random.default_rng(1)
    skills = np.array(["py", "sql", "ml", "bi", "r", "go"])
    rows = 3_000
    cells = [",".join(rng.choice(skills, size=3, replace=False)) for _ in range(rows)]
    frame = pd.DataFrame({"s": cells, "g": rng.choice(["a", "b", "c"], size=rows)})
    for kwargs in ({}, {"by": "g"}, {"by": "g", "top": 3}):
        assert _observe(multi_value_frequencies, frame, kwargs) == _observe(
            _old_multi_value_frequencies, frame, kwargs
        )


def test_empty_and_all_missing_frames_keep_their_denominators() -> None:
    for cells in ([], [None, float("nan")], ["", " , "]):
        frame = pd.DataFrame({"s": pd.Series(cells, dtype=object),
                              "g": pd.Series(["a"] * len(cells), dtype=object)})
        for kwargs in ({}, {"by": "g"}):
            new = multi_value_frequencies(frame, "s", **kwargs).to_dict()
            assert new == _old_multi_value_frequencies(frame, "s", **kwargs).to_dict()
    # Ungrouped, the single group exists even with no values (as before R5-B).
    empty = pd.DataFrame({"s": pd.Series([], dtype=object)})
    assert multi_value_frequencies(empty, "s").denominators == {None: 0}


def test_is_missing_identical_to_the_pre_r5b_helper() -> None:
    values: list[Any] = [
        None, float("nan"), np.nan, np.float32("nan"), pd.NA, pd.NaT, "", "x", _Text("y"),
        0, 1.5, True, np.int64(3), [], [None], (), {}, {"a": 1}, np.array([1.0]),
        np.array([np.nan]), np.array([1, 2]), pd.Timestamp("2024-01-01"), b"x", object(),
    ]
    for value in values:
        assert multivalue._is_missing(value) == _old_is_missing(value), repr(value)


def test_str_subclass_values_keep_their_type() -> None:
    frame = pd.DataFrame({"s": pd.Series([[_Text("a")], ["a"], [_Text("a")]], dtype=object)})
    policy = MultiValuePolicy(unicode_form="none", strip=False)
    new = multivalue.split_multi_value(frame, "s", policy=policy).values["value"].tolist()
    old = _old_split_multi_value(frame, "s", policy=policy).values["value"].tolist()
    assert [type(v) for v in new] == [type(v) for v in old]
    # At the helper itself (before pandas builds a column): no cache crossing.
    cache: dict[str, str] = {}
    out = multivalue._normalise_all([_Text("a"), "a", _Text("a")], policy, cache)
    assert [type(v) for v in out] == [_Text, str, _Text]
    assert cache == {"a": "a"}


def test_hand_checked_counts() -> None:
    """Independent of both implementations: counted by hand."""
    frame = pd.DataFrame({
        "s": ["a,b", "a", None, "b,b,c", "a"],
        "g": ["x", "x", "x", "y", None],
    })
    result = multi_value_frequencies(frame, "s", by="g")
    assert result.to_records() == [
        {"g": "x", "value": "a", "occurrences": 2, "rows": 2, "row_share": 1.0},
        {"g": "x", "value": "b", "occurrences": 1, "rows": 1, "row_share": 0.5},
        {"g": "y", "value": "b", "occurrences": 1, "rows": 1, "row_share": 1.0},
        {"g": "y", "value": "c", "occurrences": 1, "rows": 1, "row_share": 1.0},
    ]
    assert result.denominators == {"x": 2, "y": 1}
    assert result.rows_missing_group == 1
    assert result.split.duplicates_removed == 1

