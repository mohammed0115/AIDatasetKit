"""CTO-030 gates: RSS non-null, chunking equivalence/memory, timeout, Scenario M."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.benchmark.harness import current_rss_bytes, measure_callable, peak_rss_bytes
from aidatasetkit.core.timeout import (
    OperationTimeoutError,
    check_deadline,
    operation_deadline,
    remaining_seconds,
)
from aidatasetkit.facade import AIDataFacade
from aidatasetkit.transform import (
    apply_transform,
    apply_transform_chunked,
    normalize_text_operation,
    select_columns_operation,
)


def test_gate_b_rss_measurement_non_null_on_windows_or_posix() -> None:
    current = current_rss_bytes()
    peak = peak_rss_bytes()
    assert current is not None and current > 0
    assert peak is not None and peak > 0
    result = measure_callable("sum", lambda: sum(range(50_000)), repeats=3)
    assert result.status == "success"
    assert result.rss_peak_bytes is not None and result.rss_peak_bytes > 0
    assert result.rss_baseline_bytes is not None
    assert result.process_high_water_rss_bytes is not None
    assert result.tracemalloc_peak_bytes is not None


def test_gate_e_chunking_equivalence_and_scope() -> None:
    frame = pd.DataFrame(
        {
            "t": [" Alpha ", "Beta", None, "GAMMA", "delta"] * 200,
            "n": list(range(1000)),
        }
    )
    op = normalize_text_operation(["t"], strip=True, case="lower")
    full = apply_transform(frame, op)
    chunked = apply_transform_chunked(frame, op, chunk_rows=50)
    assert chunked.frame.reset_index(drop=True).equals(full.frame.reset_index(drop=True))


def test_gate_e_chunking_memory_benefit_or_parity() -> None:
    rng = np.random.default_rng(20261202)
    frame = pd.DataFrame(
        {
            "t": rng.choice(["Ab ", "Cd ", "Ef "], 80_000),
            "n": rng.normal(0, 1, 80_000),
        }
    )
    op = normalize_text_operation(["t"], case="lower")
    full = measure_callable(
        "full", lambda: apply_transform(frame, op), repeats=2, trace_python_allocations=True
    )
    chunked = measure_callable(
        "chunked",
        lambda: apply_transform_chunked(frame, op, chunk_rows=10_000),
        repeats=2,
        trace_python_allocations=True,
    )
    assert full.rss_peak_bytes is not None and chunked.rss_peak_bytes is not None
    # Chunking must not explode memory vs full; benefit preferred but parity accepted
    # when the frame is already materialized (documented limitation).
    assert chunked.rss_peak_bytes <= full.rss_peak_bytes * 1.35


def test_gate_f_timeout_nested_and_privacy() -> None:
    with operation_deadline(5.0):
        assert remaining_seconds() is not None and remaining_seconds() > 0
        with operation_deadline(None):
            assert remaining_seconds() is not None
        check_deadline()
    with pytest.raises(ValueError):
        with operation_deadline(0):
            pass
    err = OperationTimeoutError(timeout_seconds=1.0)
    assert err.code == "OPERATION_TIMEOUT"
    assert "password" not in str(err).lower()


def test_gate_h_scenario_m_facade_journey() -> None:
    rng = np.random.default_rng(20261202)
    n = 800
    frame = pd.DataFrame(
        {
            "id": np.arange(n),
            "city": rng.choice(["A", "B"], n),
            "amount": rng.normal(10, 2, n),
            "y": rng.integers(0, 2, n),
        }
    )
    facade = AIDataFacade(target="y", task="classification")
    facade.load(frame)
    facade.profile()
    facade.check_quality()
    facade.transform(frame, select_columns_operation(["id", "amount", "y"]))
    facade.statistics()
    records = facade.operation_records()
    run = facade.run_record().to_dict()
    assert len(records) >= 3
    assert run["schema_version"] == "1.0"
    assert current_rss_bytes() is not None
