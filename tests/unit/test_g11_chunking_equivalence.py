"""G11-07 chunking contract: chunked output equals whole-frame output exactly.

Every chunkable operation is run whole and in chunks over adversarial frames
(nulls, duplicates, empty strings, Unicode, mixed types, high cardinality,
an all-null chunk) at chunk sizes from one row to more than the frame. Frame
values, dtypes, index, metrics, warnings and fingerprints must all match --
exact comparison, no tolerance, because every chunkable operation is
row-local. Operations that are not row-local must be refused, not
approximated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from aidatasetkit.core.exceptions import ConfigurationError, TransformResourceLimitError
from aidatasetkit.transform import (
    apply_transform,
    apply_transform_chunked,
    cast_columns_operation,
    clean_numeric_operation,
    drop_columns_operation,
    drop_missing_operation,
    fill_missing_operation,
    group_aggregate_operation,
    is_chunkable_operation,
    map_categories_operation,
    normalize_text_operation,
    parse_dates_operation,
    rename_columns_operation,
    reorder_columns_operation,
    replace_values_operation,
    select_columns_operation,
    sort_rows_operation,
)
from aidatasetkit.transform.chunked import chunking_refusal
from aidatasetkit.transform.types import TransformLimits

TEXT = [" Alpha", "beta ", "", None, "ÄPFEL", "ﬁle", "مرحبا", "Straße", "beta", "Ωmega"]


def _frame(seed: int, rows: int = 37) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    numbers = rng.normal(0, 1, rows)
    numbers[rng.random(rows) < 0.3] = np.nan
    numbers[rng.integers(0, rows)] = np.inf
    text = np.array(TEXT, dtype=object)[rng.integers(0, len(TEXT), rows)]
    text[:5] = None  # an all-null first chunk when chunk_rows <= 5
    categories = np.array(["a", "b", "c", None, "z"], dtype=object)[rng.integers(0, 5, rows)]
    numeric_text = np.array(["1", "2.5", " 3 ", "x", "", "4", None], dtype=object)[
        rng.integers(0, 7, rows)
    ]
    dates = np.array(["2020-01-01", "2020-02-30", "2021-12-31", None, "bad"], dtype=object)[
        rng.integers(0, 5, rows)
    ]
    return pd.DataFrame(
        {
            "t": text,
            "c": categories,
            "n": numbers,
            "s": numeric_text,
            "d": dates,
            "i": rng.integers(0, 3, rows),  # duplicates
            "u": [f"id-{k}" for k in rng.permutation(rows)],  # high cardinality
            "m": pd.Series([1, "one", 2.0, None, True] * rows, dtype=object)[:rows].to_numpy(),
        },
        index=pd.Index(rng.permutation(rows) * 3, name="row"),
    )


CHUNKABLE = {
    "normalize_text": normalize_text_operation(
        ["t"], strip=True, case="lower", unicode_form="NFKC", empty_to_null=True
    ),
    "normalize_text_plain": normalize_text_operation(["u"], case="upper"),
    "select_columns": select_columns_operation(["t", "n", "u"]),
    "drop_columns": drop_columns_operation(["s", "m"]),
    "rename_columns": rename_columns_operation({"t": "text"}),
    "reorder_columns": reorder_columns_operation(["u", "i", "t", "c", "n", "s", "d", "m"]),
    "map_categories_keep": map_categories_operation(
        ["c"], mapping={"a": "A", "b": "B"}, unknown="keep"
    ),
    "map_categories_null": map_categories_operation(
        ["c"], mapping={"a": "A", "b": "B"}, unknown="null"
    ),
    "drop_missing_any": drop_missing_operation(["n", "c"], how="any"),
    "drop_missing_all": drop_missing_operation(["n", "c"], how="all"),
    "fill_missing_constant": fill_missing_operation(["n"], strategy="constant", value=0.0),
    "replace_values": replace_values_operation(["s"], sentinels=["x", ""]),
    "cast_number": cast_columns_operation([{"column": "s", "to": "number"}], on_error="null"),
    "cast_text": cast_columns_operation([{"column": "i", "to": "text"}]),
    "cast_integer": cast_columns_operation([{"column": "i", "to": "integer"}]),
    "clean_numeric": clean_numeric_operation(["n"], infinite_to_null=True),
    "parse_dates": parse_dates_operation(["d"], format="%Y-%m-%d", on_error="null"),
}

NOT_ROW_LOCAL = {
    "fill_missing_mean": fill_missing_operation(["n"], strategy="mean"),
    "fill_missing_median": fill_missing_operation(["n"], strategy="median"),
    "fill_missing_mode": fill_missing_operation(["c"], strategy="mode"),
    "fill_missing_ffill": fill_missing_operation(["n"], strategy="ffill"),
    "fill_missing_bfill_grouped": fill_missing_operation(["n"], strategy="bfill", group_by="c"),
    "cast_date": cast_columns_operation([{"column": "d", "to": "date"}], on_error="null"),
    "sort_rows": sort_rows_operation(["i"]),
    "group_aggregate": group_aggregate_operation(
        ["c"], [{"column": "n", "fn": "mean", "name": "n_mean"}]
    ),
}


def _assert_same(chunked, whole) -> None:
    assert chunked.frame.equals(whole.frame)
    assert list(chunked.frame.dtypes) == list(whole.frame.dtypes)
    assert list(chunked.frame.columns) == list(whole.frame.columns)
    assert chunked.frame.index.equals(whole.frame.index)
    assert dict(chunked.metrics) == dict(whole.metrics)
    assert chunked.output_fingerprint == whole.output_fingerprint
    assert chunked.input_fingerprint == whole.input_fingerprint
    assert chunked.output_schema_fingerprint == whole.output_schema_fingerprint
    assert (chunked.output_row_count, chunked.output_column_count) == (
        whole.output_row_count,
        whole.output_column_count,
    )


@pytest.mark.parametrize("name", sorted(CHUNKABLE))
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("chunk_rows", [1, 2, 3, 5, 7, 36, 37, 38])
def test_chunked_equals_whole_frame(name: str, seed: int, chunk_rows: int) -> None:
    frame = _frame(seed)
    operation = CHUNKABLE[name]
    assert is_chunkable_operation(operation)
    whole = apply_transform(frame, operation)
    chunked = apply_transform_chunked(frame, operation, chunk_rows=chunk_rows)
    _assert_same(chunked, whole)
    fallback = [w for w in chunked.warnings if w.startswith("chunked_fallback:")]
    assert [w for w in chunked.warnings if w not in fallback] == list(whole.warnings)


def test_an_all_missing_chunk_makes_the_whole_frame_be_used() -> None:
    """Per-chunk type inference on an all-missing text chunk differs from the whole frame.

    pandas 3: that chunk comes back ``object`` while the others are ``string``.
    pandas 2: all are ``object``, but the chunk holds ``nan`` where the whole
    frame holds ``pd.NA``. Either way the whole frame is transformed in one pass.
    """
    frame = _frame(0)
    operation = CHUNKABLE["normalize_text"]
    chunked = apply_transform_chunked(frame, operation, chunk_rows=5)
    assert {"chunked_fallback:dtype:t", "chunked_fallback:missing:t"} & set(chunked.warnings)
    _assert_same(chunked, apply_transform(frame, operation))


def test_large_frame_without_fallback_is_really_chunked() -> None:
    rng = np.random.default_rng(5)
    frame = pd.DataFrame(
        {"t": np.array(TEXT[:3] + TEXT[4:], dtype=object)[rng.integers(0, 9, 20_000)]}
    )
    operation = normalize_text_operation(["t"], strip=True, case="lower")
    chunked = apply_transform_chunked(frame, operation, chunk_rows=3_000)
    assert not [w for w in chunked.warnings if w.startswith("chunked_fallback")]
    _assert_same(chunked, apply_transform(frame, operation))


@pytest.mark.parametrize("name", sorted(NOT_ROW_LOCAL))
def test_operations_that_are_not_row_local_are_refused(name: str) -> None:
    operation = NOT_ROW_LOCAL[name]
    assert not is_chunkable_operation(operation)
    assert chunking_refusal(operation)
    with pytest.raises(ConfigurationError, match="cannot be chunked exactly"):
        apply_transform_chunked(_frame(0), operation, chunk_rows=4)


def test_chunks_with_different_missing_markers_fall_back() -> None:
    from aidatasetkit.transform.chunked import _missing_markers_disagree

    assert _missing_markers_disagree([pd.Series(["a", None], dtype=object), pd.Series([np.nan, "b"], dtype=object)])
    assert _missing_markers_disagree([pd.Series(["a", pd.NA], dtype=object), pd.Series([None, None], dtype=object)])
    assert not _missing_markers_disagree([pd.Series(["a", None], dtype=object), pd.Series([None, "b"], dtype=object)])
    assert not _missing_markers_disagree([pd.Series(["a", "c"], dtype=object), pd.Series([pd.NA, "b"], dtype=object)])


def test_chunked_mean_would_have_been_wrong() -> None:
    """Why fill_missing 'mean' is refused: per-chunk means differ from the column mean."""
    frame = pd.DataFrame({"n": [1.0, np.nan, 100.0, np.nan]})
    whole = apply_transform(frame, fill_missing_operation(["n"], strategy="mean")).frame
    first = apply_transform(frame.iloc[:2], fill_missing_operation(["n"], strategy="mean")).frame
    assert whole["n"].iloc[1] == 50.5
    assert first["n"].iloc[1] == 1.0


def test_oversized_input_is_refused_before_any_chunk_runs(monkeypatch) -> None:
    frame = _frame(0, rows=40)
    calls = []
    import aidatasetkit.transform.chunked as chunked_module

    monkeypatch.setattr(
        chunked_module, "apply_transform", lambda *a, **k: calls.append(1)  # never reached
    )
    with pytest.raises(TransformResourceLimitError) as caught:
        apply_transform_chunked(
            frame, CHUNKABLE["select_columns"], chunk_rows=10, limits=TransformLimits(max_rows=20)
        )
    assert caught.value.limit_name == "max_rows"
    assert calls == []


def test_no_empty_chunk_and_order_kept_at_exact_multiples() -> None:
    frame = pd.DataFrame({"t": ["b", "a"] * 10}, index=range(100, 120))
    operation = normalize_text_operation(["t"], case="upper")
    chunked = apply_transform_chunked(frame, operation, chunk_rows=5)
    assert list(chunked.frame.index) == list(range(100, 120))
    assert list(chunked.frame["t"]) == ["B", "A"] * 10


def test_failure_in_a_chunk_raises_the_whole_frame_error_type() -> None:
    frame = pd.DataFrame({"s": ["1", "2", "3", "x", "5", "6"]})
    operation = cast_columns_operation([{"column": "s", "to": "number"}], on_error="raise")
    with pytest.raises(Exception) as whole_error:
        apply_transform(frame, operation)
    with pytest.raises(type(whole_error.value)):
        apply_transform_chunked(frame, operation, chunk_rows=2)


def test_input_is_not_modified() -> None:
    frame = _frame(1)
    before = frame.copy()
    apply_transform_chunked(frame, CHUNKABLE["normalize_text"], chunk_rows=3)
    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "10"])
def test_chunk_rows_must_be_a_positive_integer(bad) -> None:
    with pytest.raises(ValueError):
        apply_transform_chunked(_frame(0), CHUNKABLE["select_columns"], chunk_rows=bad)
