"""Reproducible performance measurement (G11-01/02/06/11).

One harness for every analytical domain: deterministic synthetic inputs
(:mod:`~aidatasetkit.benchmark.cases`), one measuring methodology
(:mod:`~aidatasetkit.benchmark.harness`), isolated or in-process runs
(:mod:`~aidatasetkit.benchmark.suite`), and noise-aware comparison of two
reports (:mod:`~aidatasetkit.benchmark.compare`). It measures; it does not
define service levels. CI regression guards live in the test suite.
"""

from __future__ import annotations

from aidatasetkit.benchmark.cases import CASES, ROW_SIZES, SEED, CaseSpec, make_frame
from aidatasetkit.benchmark.compare import compare_reports
from aidatasetkit.benchmark.harness import (
    BenchmarkCaseResult,
    BenchmarkEnvironment,
    BenchmarkReport,
    current_rss_bytes,
    measure_callable,
    peak_rss_bytes,
    process_rss_bytes,
    stable_digest,
)
from aidatasetkit.benchmark.suite import run_case, run_suite

__all__ = [
    "CASES",
    "BenchmarkCaseResult",
    "BenchmarkEnvironment",
    "BenchmarkReport",
    "CaseSpec",
    "ROW_SIZES",
    "SEED",
    "compare_reports",
    "current_rss_bytes",
    "make_frame",
    "measure_callable",
    "peak_rss_bytes",
    "process_rss_bytes",
    "run_case",
    "run_suite",
    "stable_digest",
]
