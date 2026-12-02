"""Reproducible performance measurement harness (G11-W1).

This package is a measurement tool. It does not invent SLAs. CI regression
guards remain in ``tests/unit/test_counting_performance.py`` and related
operation-level guards; suite runs produce machine-readable artifacts.
"""

from __future__ import annotations

from aidatasetkit.benchmark.harness import (
    BenchmarkCaseResult,
    BenchmarkEnvironment,
    BenchmarkReport,
    measure_callable,
    process_rss_bytes,
)
from aidatasetkit.benchmark.suite import run_suite

__all__ = [
    "BenchmarkCaseResult",
    "BenchmarkEnvironment",
    "BenchmarkReport",
    "measure_callable",
    "process_rss_bytes",
    "run_suite",
]
