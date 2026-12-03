"""R1-C / SEC-003: pivot keeps observed index combinations only and projects before allocating.

Oracles: ``groupby`` over the observed (index..., column) combinations built in
plain Python, and hand counts. Allocation is proven not to happen for refused
pivots by replacing pandas' reshaping entry points with spies.
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.exceptions import TransformResourceLimitError
from aidatasetkit.core.timeout import OperationTimeoutError
from aidatasetkit.transform import TransformLimits, apply_transform, pivot_operation
from aidatasetkit.transform import reshape as reshape_module


def _oracle_cells(frame: pd.DataFrame, index: list[str], column: str, values: str,
                  *, keep_missing: bool) -> dict[tuple, dict[str, float]]:
    """Observed (index tuple) -> {column label: sum}, computed in pure Python."""
    cells: dict[tuple, dict[str, float]] = defaultdict(dict)
    for row in frame[[*index, column, values]].itertuples(index=False, name=None):
        *keys, label, value = row
        keys = tuple(None if pd.isna(k) else k for k in keys)
        if pd.isna(label) or any(k is None for k in keys):
            if not keep_missing:
                continue
        label = "" if pd.isna(label) else str(label)
        cell = cells[keys]
        if not pd.isna(value):
            cell[label] = cell.get(label, 0.0) + float(value)
        else:
            cell.setdefault(label, 0.0)
    return dict(cells)


def _result_cells(out: pd.DataFrame, index: list[str]) -> dict[tuple, dict[str, float]]:
    labels = [c for c in out.columns if c not in index]
    cells: dict[tuple, dict[str, float]] = {}
    for _, row in out.iterrows():
        key = tuple(None if pd.isna(row[c]) else row[c] for c in index)
        assert key not in cells, "duplicate output row for one index combination"
        cells[key] = {lab: float(row[lab]) for lab in labels if not pd.isna(row[lab])}
    return cells


def _paired(n: int) -> pd.DataFrame:
    return pd.DataFrame({"a": np.arange(n), "b": np.arange(n), "c": ["x"] * n, "v": np.ones(n)})


@pytest.mark.parametrize("n", [3, 200])
def test_paired_multi_index_returns_observed_rows_only(n):
    """t07_pivot_join: n=3 gave (9, 3) and n=900 gave 810,000 rows (n**2)."""
    frame = _paired(n)
    result = apply_transform(frame, pivot_operation(index=("a", "b"), columns="c", values="v"))
    out = result.frame
    assert out.shape == (n, 3)
    assert int(out["x"].isna().sum()) == 0
    assert result.metrics["index_group_count"] == n
    oracle = pd.pivot_table(frame, index=["a", "b"], columns="c", values="v", aggfunc="sum",
                            dropna=True)
    assert len(out) == len(oracle)


def test_sparse_observed_combinations_match_oracle():
    frame = pd.DataFrame({
        "region": ["n", "n", "s", "s", "e", "w", "n"],
        "branch": ["b1", "b2", "b1", "b3", "b9", "b1", "b1"],
        "product": ["tea", "tea", "coffee", "tea", "cake", "tea", "coffee"],
        "qty": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
    })
    out = apply_transform(
        frame, pivot_operation(index=("region", "branch"), columns="product", values="qty")
    ).frame
    expected = _oracle_cells(frame, ["region", "branch"], "product", "qty", keep_missing=False)
    assert _result_cells(out, ["region", "branch"]) == expected
    # 6 observed (region, branch) combinations out of 4 x 4 = 16 possible
    assert len(out) == 6
    assert set(out.columns) == {"region", "branch", "tea", "coffee", "cake"}
    # a cell is present iff its (index, label) combination was observed
    observed_cells = sum(len(v) for v in expected.values())
    assert int(out[["tea", "coffee", "cake"]].notna().sum().sum()) == observed_cells


def test_categorical_groups_do_not_fabricate_unused_categories():
    frame = pd.DataFrame({
        "a": pd.Categorical(["p", "q", "p"], categories=["p", "q", "r", "s"]),
        "b": pd.Categorical([1, 2, 2], categories=[1, 2, 3]),
        "c": pd.Categorical(["x", "y", "y"], categories=["x", "y", "z"]),
        "v": [1.0, 2.0, 3.0],
    })
    out = apply_transform(frame, pivot_operation(index=("a", "b"), columns="c", values="v")).frame
    assert len(out) == 3
    assert list(out.columns) == ["a", "b", "x", "y"]
    expected = _oracle_cells(frame, ["a", "b"], "c", "v", keep_missing=False)
    assert _result_cells(out, ["a", "b"]) == expected


def test_missing_groups_keep_preserves_null_index_row():
    frame = pd.DataFrame({
        "a": ["p", None, "p", "q"],
        "b": [1, 1, 2, None],
        "c": ["x", "x", "y", "x"],
        "v": [1.0, 10.0, 2.0, 100.0],
    })
    out = apply_transform(
        frame, pivot_operation(index=("a", "b"), columns="c", values="v", missing_groups="keep")
    ).frame
    expected = _oracle_cells(frame, ["a", "b"], "c", "v", keep_missing=True)
    got = _result_cells(out, ["a", "b"])
    # normalise float index values for comparison
    norm = lambda d: {tuple(float(k) if isinstance(k, (int, float)) else k for k in key): v
                      for key, v in d.items()}
    assert norm(got) == norm(expected)
    assert float(out[["x", "y"]].sum().sum()) == 113.0


def test_single_index_behaviour_unchanged():
    frame = pd.DataFrame({"a": [3, 1, 3, 2], "c": ["x", "y", "y", "x"], "v": [1.0, 2.0, 3.0, 4.0]})
    out = apply_transform(frame, pivot_operation(index=("a",), columns="c", values="v")).frame
    legacy = pd.pivot_table(frame, index=["a"], columns="c", values="v", aggfunc="sum",
                            dropna=False, sort=False).reset_index()
    legacy.columns = [str(c) for c in legacy.columns]
    pd.testing.assert_frame_equal(out.reset_index(drop=True), legacy, check_names=False)


class _NoAllocation:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        raise AssertionError("reshape allocation ran although the pivot should be refused first")


@pytest.fixture
def no_allocation(monkeypatch: pytest.MonkeyPatch) -> _NoAllocation:
    spy = _NoAllocation()
    monkeypatch.setattr(pd, "pivot_table", spy)
    monkeypatch.setattr(pd.DataFrame, "pivot_table", spy)
    monkeypatch.setattr(pd.DataFrame, "pivot", spy)
    monkeypatch.setattr(pd.DataFrame, "unstack", spy)
    monkeypatch.setattr(pd.Series, "unstack", spy)
    return spy


@pytest.mark.parametrize(
    ("limits", "limit_name"),
    [
        (TransformLimits(max_rows=49), "max_rows"),
        (TransformLimits(max_columns=22), "max_columns"),
        (TransformLimits(max_cells=50 * 23 - 1), "max_cells"),
    ],
)
def test_oversized_projection_refused_before_allocation(limits, limit_name, no_allocation):
    # 50 observed (a, b) rows x 20 labels -> 50 rows, 2 + 20 = 22 columns ... plus one
    frame = pd.DataFrame({
        "a": np.repeat(np.arange(50), 21),
        "b": np.repeat(np.arange(50), 21),
        "c": np.tile([f"l{i}" for i in range(21)], 50),
        "v": np.ones(50 * 21),
    })
    with pytest.raises(TransformResourceLimitError) as info:
        apply_transform(frame, pivot_operation(index=("a", "b"), columns="c", values="v"),
                        limits=limits)
    assert info.value.limit_name == limit_name
    assert no_allocation.calls == 0


def test_cooperative_deadline_observed_before_allocation(monkeypatch, no_allocation):
    original = reshape_module._enforce_projected_limits

    def slow_projection(**kwargs: Any) -> None:
        original(**kwargs)
        time.sleep(0.2)

    monkeypatch.setattr(reshape_module, "_enforce_projected_limits", slow_projection)
    with pytest.raises(OperationTimeoutError):
        apply_transform(_paired(10), pivot_operation(index=("a", "b"), columns="c", values="v"),
                        timeout_seconds=0.05)
    assert no_allocation.calls == 0


def test_large_paired_pivot_completes_linearly():
    """The frozen runtime built an n*n grid here (n=3000 raised a raw MemoryError)."""
    n = 1000
    out = apply_transform(_paired(n), pivot_operation(index=("a", "b"), columns="c", values="v")).frame
    assert out.shape == (n, 3)
