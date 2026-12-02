"""G11-07 chunking equivalence and G11-09 cooperative timeout semantics."""

from __future__ import annotations

import time

import pandas as pd
import pytest

from aidatasetkit.core.timeout import (
    OperationTimeoutError,
    check_deadline,
    operation_deadline,
    remaining_seconds,
)
from aidatasetkit.transform import (
    apply_transform,
    apply_transform_chunked,
    is_chunkable_operation,
    map_categories_operation,
    normalize_text_operation,
    select_columns_operation,
    sort_rows_operation,
)


def test_chunkable_ops_match_full_frame() -> None:
    frame = pd.DataFrame(
        {
            "a": [" Alpha ", "Beta", None, "GAMMA", ""],
            "b": [1, 2, 3, 4, 5],
            "c": ["x", "y", "x", None, "z"],
        }
    )
    ops = [
        normalize_text_operation(["a"], strip=True, case="lower"),
        select_columns_operation(["a", "b"]),
        map_categories_operation(["c"], mapping={"x": "X"}, unknown="keep"),
    ]
    for operation in ops:
        assert is_chunkable_operation(operation.operation_id)
        full = apply_transform(frame, operation)
        chunked = apply_transform_chunked(frame, operation, chunk_rows=2)
        assert chunked.frame.reset_index(drop=True).equals(
            full.frame.reset_index(drop=True)
        )


def test_non_chunkable_ops_are_refused() -> None:
    frame = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    with pytest.raises(Exception):
        apply_transform_chunked(frame, sort_rows_operation(["a"]), chunk_rows=1)


def test_timeout_invalid_values() -> None:
    with pytest.raises(ValueError):
        with operation_deadline(0):
            pass
    with pytest.raises(ValueError):
        with operation_deadline(-1):
            pass


def test_cooperative_timeout_expires_without_partial_success() -> None:
    with operation_deadline(0.05):
        time.sleep(0.08)
        with pytest.raises(OperationTimeoutError) as caught:
            check_deadline()
        assert caught.value.code == "OPERATION_TIMEOUT"
        assert remaining_seconds() is not None and remaining_seconds() <= 0


def test_apply_transform_timeout_cooperative(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = pd.DataFrame({"a": ["x"] * 20, "b": list(range(20))})
    clock = {"now": 0.0}

    def fake_monotonic() -> float:
        return clock["now"]

    monkeypatch.setattr("aidatasetkit.core.timeout.time.monotonic", fake_monotonic)

    def advancing_check() -> None:
        clock["now"] = 5.0
        check_deadline()

    monkeypatch.setattr("aidatasetkit.core.timeout.check_deadline", advancing_check)
    with pytest.raises(OperationTimeoutError):
        apply_transform(
            frame,
            normalize_text_operation(["a"], case="lower"),
            timeout_seconds=1.0,
        )
