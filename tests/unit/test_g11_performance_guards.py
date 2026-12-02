"""G11-21: operation-level regression guards (algorithmic / relative)."""

from __future__ import annotations

import statistics
import sys
import time

import numpy as np
import pandas as pd

from aidatasetkit.core.counting import value_counts
from aidatasetkit.profiling import DataProfiler
from aidatasetkit.transform import apply_transform, normalize_text_operation

SEED = 20261202


def _python_calls(function, *args) -> int:
    calls = 0

    def tracer(frame, event, arg):
        nonlocal calls
        if event == "call":
            calls += 1

    previous = sys.getprofile()
    sys.setprofile(tracer)
    try:
        function(*args)
    finally:
        sys.setprofile(previous)
    return calls


def test_normalize_text_relative_to_pandas_str() -> None:
    """Relative wall-clock guard — both sides share the runner (PERF-G3)."""
    series = pd.Series(["Ab Cd "] * 50_000)
    frame = pd.DataFrame({"t": series})
    op = normalize_text_operation(["t"], strip=True, case="lower")

    def ours():
        return apply_transform(frame, op)

    def baseline():
        return series.str.strip().str.lower()

    ours()
    baseline()
    ours_times = []
    base_times = []
    for _ in range(5):
        start = time.perf_counter()
        baseline()
        base_times.append(time.perf_counter() - start)
        start = time.perf_counter()
        ours()
        ours_times.append(time.perf_counter() - start)
    ratio = statistics.median(ours_times) / max(statistics.median(base_times), 1e-9)
    assert ratio < 40.0


def test_profile_relative_to_value_counts_stays_sane() -> None:
    rng = np.random.default_rng(SEED)
    series = pd.Series(rng.choice(list("abcdefgh"), 50_000))
    frame = pd.DataFrame({"c": series})

    def vc():
        return value_counts(series)

    def profile():
        return DataProfiler().profile(frame)

    vc()
    profile()
    vc_times = []
    profile_times = []
    for _ in range(5):
        start = time.perf_counter()
        vc()
        vc_times.append(time.perf_counter() - start)
        start = time.perf_counter()
        profile()
        profile_times.append(time.perf_counter() - start)
    ratio = statistics.median(profile_times) / max(statistics.median(vc_times), 1e-9)
    assert ratio < 80.0


def test_intentional_call_growth_detector() -> None:
    """Scenario L: growth check detects a controlled per-element Python map."""

    def bad(n: int):
        series = pd.Series(list(range(n)))
        return series.map(lambda value: value + 1)

    small = _python_calls(bad, 500)
    large = _python_calls(bad, 5_000)
    assert large - small > 1_000
