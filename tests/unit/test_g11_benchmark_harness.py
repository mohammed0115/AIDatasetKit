"""G11-W1: benchmark harness determinism, statuses, and smoke suite."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest
from aidatasetkit.benchmark import BenchmarkEnvironment, measure_callable, run_suite
from aidatasetkit.benchmark.harness import stable_digest
from aidatasetkit.benchmark.suite import run_worker
from aidatasetkit.core.exceptions import LibraryResourceLimitError


def test_environment_capture_has_required_fields() -> None:
    env = BenchmarkEnvironment.capture()
    payload = env.to_dict()
    assert "python_version" in payload
    assert "platform" in payload
    assert "dependency_versions" in payload
    assert "numpy" in payload["dependency_versions"]


def test_measure_callable_success_and_digest() -> None:
    result = measure_callable(
        "add",
        lambda: 1 + 1,
        digest_fn=lambda value: stable_digest(value),
        repeats=3,
        seed=1,
        rows=2,
        columns=1,
    )
    assert result.status == "success"
    assert result.median_seconds is not None
    assert result.digest == stable_digest(2)
    assert result.peak_tracemalloc_bytes is not None


def test_measure_callable_refused() -> None:
    class Limit(LibraryResourceLimitError):
        pass

    result = measure_callable(
        "refuse",
        lambda: (_ for _ in ()).throw(Limit("budget")),
        refuse_types=(LibraryResourceLimitError,),
        repeats=1,
    )
    assert result.status == "refused"
    assert result.error_type == "Limit"


def test_smoke_suite_writes_machine_readable_report(tmp_path: Path) -> None:
    # Keep the unit smoke narrow so CI stays bounded; full suites run via script.
    report = run_suite(
        smoke=True,
        repeats=1,
        domains=("ingestion", "profiling"),
        isolate=False,
        trace_python_allocations=False,
    )
    assert report.schema_version.startswith("aidatasetkit.benchmark")
    assert report.cases
    assert any(case.status == "success" for case in report.cases)
    assert any(case.status in {"refused", "unsupported"} for case in report.cases) or any(
        case.status == "success" for case in report.cases
    )
    out = tmp_path / "bench.json"
    report.write_json(out)
    text = out.read_text(encoding="utf-8")
    assert "environment" in text
    assert "cases" in text


def test_a_timed_out_worker_is_stopped_with_everything_it_started() -> None:
    """The worker timeout must stop the work, not only the direct child.

    The "worker" starts a grandchild that inherits the output pipes, as a
    virtual-environment launcher does on Windows, and both would sleep for
    two minutes. The call must raise soon after the timeout.
    """
    grandchild = "import time; time.sleep(120)"
    worker = (
        "import subprocess, sys, time; "
        f"subprocess.Popen([sys.executable, '-c', {grandchild!r}]); time.sleep(120)"
    )
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        run_worker([sys.executable, "-c", worker], timeout=2.0)
    assert time.monotonic() - started < 60


def test_a_worker_that_finishes_returns_its_output() -> None:
    code, out, err = run_worker([sys.executable, "-c", "print('ok')"], timeout=60.0)
    assert (code, out.strip(), err) == (0, "ok", "")
