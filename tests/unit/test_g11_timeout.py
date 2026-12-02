"""G11-09 cooperative deadlines: contract, supported operations, cleanup.

Expiry is simulated with a controllable clock wherever possible, so these
tests do not depend on runner speed. One test measures the real overrun of a
long walk-forward to show that a stop happens at the next safe point.
"""

from __future__ import annotations

import contextvars
import math
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from aidatasetkit.contracts import discover_relationships
from aidatasetkit.core.exceptions import LibraryResourceLimitError
from aidatasetkit.core.resource import is_resource_limit_error
from aidatasetkit.core.timeout import (
    OperationTimeoutError,
    check_deadline,
    deadline_steps,
    operation_deadline,
    remaining_seconds,
)
from aidatasetkit.profiling import DataProfiler
from aidatasetkit.profiling.chunked import profile_delimited_chunks
from aidatasetkit.profiling.quality import DataQualityInspector
from aidatasetkit.transform import (
    apply_transform,
    apply_transform_chunked,
    normalize_text_operation,
)
from aidatasetkit.trends import backtest_forecast


class Clock:
    """A monotonic clock the test advances by hand."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture()
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    fake = Clock()
    monkeypatch.setattr("aidatasetkit.core.timeout.time.monotonic", fake)
    return fake


def _history(rows: int = 400) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "t": pd.date_range("2000-01-01", periods=rows, freq="D"),
            "v": np.linspace(1.0, 2.0, rows),
        }
    )


# --------------------------------------------------------------------- contract


@pytest.mark.parametrize("bad", [0, -1, -0.5, math.nan, math.inf, -math.inf, True, "1", None])
def test_invalid_timeouts_are_refused_before_work(bad) -> None:
    if bad is None:  # None means "no deadline", not an error
        with operation_deadline(None) as deadline:
            assert deadline is None
        return
    with pytest.raises(ValueError):
        with operation_deadline(bad):
            pass


def test_default_is_no_deadline() -> None:
    assert remaining_seconds() is None
    check_deadline()  # never raises without a deadline


def test_expiry_raises_a_resource_limit_refusal(clock: Clock) -> None:
    with operation_deadline(2.0):
        clock.now += 2.5
        with pytest.raises(OperationTimeoutError) as caught:
            check_deadline()
    error = caught.value
    assert isinstance(error, LibraryResourceLimitError)
    assert is_resource_limit_error(error)
    assert error.code == "OPERATION_TIMEOUT"
    assert error.limit_name == "timeout_seconds"
    assert error.configured_limit == 2.0
    assert error.observed_value == pytest.approx(2.5)


def test_a_nested_deadline_never_extends_the_outer_one(clock: Clock) -> None:
    with operation_deadline(1.0):
        with operation_deadline(60.0) as inner:
            assert inner is not None and inner.timeout_seconds == 1.0
            clock.now += 1.5
            with pytest.raises(OperationTimeoutError):
                check_deadline()


def test_a_nested_deadline_can_shorten_and_is_restored(clock: Clock) -> None:
    with operation_deadline(60.0):
        with operation_deadline(1.0):
            clock.now += 2.0
            with pytest.raises(OperationTimeoutError):
                check_deadline()
        check_deadline()  # the outer 60 s deadline is back
        assert remaining_seconds() == pytest.approx(58.0)
    assert remaining_seconds() is None


def test_deadline_is_removed_even_when_the_body_raises(clock: Clock) -> None:
    with pytest.raises(RuntimeError):
        with operation_deadline(1.0):
            raise RuntimeError("boom")
    assert remaining_seconds() is None


def test_deadline_does_not_leak_into_other_threads(clock: Clock) -> None:
    seen: list[float | None] = []
    with operation_deadline(5.0):
        worker = threading.Thread(target=lambda: seen.append(remaining_seconds()))
        worker.start()
        worker.join()
        copied = contextvars.copy_context().run(remaining_seconds)
    assert seen == [None]  # a plain thread does not inherit the deadline
    assert copied == pytest.approx(5.0)  # a copied context does


def test_deadline_steps_checks_before_each_item(clock: Clock) -> None:
    taken = []
    with operation_deadline(1.0):
        with pytest.raises(OperationTimeoutError):
            for item in deadline_steps(range(10)):
                taken.append(item)
                if item == 2:
                    clock.now += 5.0
    assert taken == [0, 1, 2]


# ------------------------------------------------------------ supported operations


def _expire_after(clock: Clock, monkeypatch: pytest.MonkeyPatch, module: str, steps: int) -> None:
    """Advance the fake clock past any deadline after ``steps`` safe points."""
    import importlib

    target = importlib.import_module(module)
    real = target.check_deadline if hasattr(target, "check_deadline") else None
    counter = {"n": 0}

    def advancing() -> None:
        counter["n"] += 1
        if counter["n"] > steps:
            clock.now += 10_000.0
        check_deadline()

    if real is not None:
        monkeypatch.setattr(target, "check_deadline", advancing)
    monkeypatch.setattr("aidatasetkit.core.timeout.check_deadline", advancing)


def test_backtest_stops_between_origins(clock: Clock, monkeypatch) -> None:
    history = _history()
    _expire_after(clock, monkeypatch, "aidatasetkit.trends.forecast", steps=3)
    with pytest.raises(OperationTimeoutError):
        with operation_deadline(30.0):
            backtest_forecast(
                history, value_column="v", order_by="t", method="naive", horizon=2,
                frequency="day", min_train=100, step=10,
            )


def test_profile_quality_discovery_and_chunked_transform_stop(clock: Clock) -> None:
    frame = pd.DataFrame({"a": range(50), "b": ["x"] * 50, "c": np.linspace(0, 1, 50)})
    operations = [
        lambda: DataProfiler().profile(frame),
        lambda: DataQualityInspector().inspect(frame),
        lambda: discover_relationships({"l": frame, "r": frame.copy()}),
        lambda: apply_transform_chunked(
            frame, normalize_text_operation(["b"], case="upper"), chunk_rows=5
        ),
        lambda: apply_transform(frame, normalize_text_operation(["b"], case="upper")),
    ]
    for run in operations:
        with operation_deadline(1.0):
            clock.now += 2.0  # already expired at the first safe point
            with pytest.raises(OperationTimeoutError):
                run()


def test_chunked_file_profile_stops_and_cleans_its_scratch(clock: Clock, monkeypatch) -> None:
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "big.csv"
        pd.DataFrame({"a": range(5000), "b": ["x", "y"] * 2500}).to_csv(source, index=False)
        scratch: list[str] = []
        real_mkdtemp = tempfile.mkdtemp

        def tracked(*args, **kwargs):
            path = real_mkdtemp(*args, **kwargs)
            scratch.append(path)
            return path

        monkeypatch.setattr("aidatasetkit.profiling.chunked.tempfile.mkdtemp", tracked)
        with operation_deadline(1.0):
            clock.now += 2.0
            with pytest.raises(OperationTimeoutError):
                profile_delimited_chunks(source, chunk_rows=500)
        assert scratch and not any(Path(p).exists() for p in scratch)
        source.unlink()  # no open handle is left on the source either


def test_no_partial_result_inputs_unchanged_and_library_usable_afterwards(clock: Clock) -> None:
    frame = pd.DataFrame({"b": [" A", "b ", None] * 20})
    before = frame.copy()
    operation = normalize_text_operation(["b"], strip=True, case="lower")
    result = None
    with operation_deadline(1.0):
        clock.now += 2.0
        with pytest.raises(OperationTimeoutError):
            result = apply_transform_chunked(frame, operation, chunk_rows=7)
    assert result is None
    pd.testing.assert_frame_equal(frame, before)
    again = apply_transform_chunked(frame, operation, chunk_rows=7)  # no deadline left over
    assert again.frame["b"].iloc[0] == "a"


def test_timeout_seconds_argument_matches_the_context_manager(clock: Clock, monkeypatch) -> None:
    frame = pd.DataFrame({"b": ["x"] * 30})
    operation = normalize_text_operation(["b"], case="upper")

    def slow_handler_clock() -> None:
        clock.now += 5.0
        check_deadline()

    monkeypatch.setattr("aidatasetkit.core.timeout.check_deadline", slow_handler_clock)
    with pytest.raises(OperationTimeoutError):
        apply_transform(frame, operation, timeout_seconds=1.0)
    with pytest.raises(ValueError):
        apply_transform(frame, operation, timeout_seconds=0)


def test_real_overrun_is_bounded_by_one_safe_point() -> None:
    """A long walk-forward with a 0.2 s budget stops soon after the budget."""
    history = _history(6000)
    start = time.perf_counter()
    with pytest.raises(OperationTimeoutError) as caught:
        with operation_deadline(0.2):
            backtest_forecast(
                history, value_column="v", order_by="t", method="naive", horizon=1,
                frequency="day", min_train=10, step=3, limits=None,
            )
    elapsed = time.perf_counter() - start
    assert caught.value.observed_value is not None and caught.value.observed_value >= 0.2
    # One origin costs milliseconds; a generous bound keeps the test stable on slow runners.
    assert elapsed < 0.2 + 5.0
