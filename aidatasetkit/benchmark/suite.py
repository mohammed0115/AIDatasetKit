"""Run the G11 benchmark cases and collect one machine-readable report.

Recorded evidence runs every (case, size) in a fresh child process
(``isolate=True``): cold timings then include first-call costs, and the
memory figures belong to that case alone. ``isolate=False`` runs in this
process; the CI smoke run and the unit tests use it because it is faster.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from collections.abc import Iterable, Sequence
from typing import Any

from aidatasetkit.benchmark.cases import (
    CASES,
    REFUSALS,
    ROW_SIZES,
    SEED,
    SMOKE_SIZES,
    CaseSpec,
    input_schema,
)
from aidatasetkit.benchmark.harness import (
    BenchmarkCaseResult,
    BenchmarkEnvironment,
    BenchmarkReport,
    UnsupportedWorkload,
    available_memory_bytes,
    measure_callable,
)

__all__ = [
    "DEFAULT_REPEATS",
    "REPORT_SCHEMA",
    "ROW_SIZES",
    "SEED",
    "run_case",
    "run_suite",
    "select_cases",
]

REPORT_SCHEMA = "aidatasetkit.benchmark.report.v2"
RESULT_PREFIX = "AIDATASETKIT_BENCHMARK_RESULT "
#: Timed repeats per size when the caller does not fix one number for all sizes.
DEFAULT_REPEATS = {1_000: 7, 10_000: 5, 100_000: 3, 1_000_000: 2}
WORKER_TIMEOUT_SECONDS = 3600


def _repeats_for(rows: int, repeats: int | None) -> int:
    if repeats is not None:
        return max(1, int(repeats))
    return DEFAULT_REPEATS.get(rows, 3)


def run_case(
    spec: CaseSpec,
    rows: int,
    *,
    seed: int = SEED,
    repeats: int | None = None,
    trace_python_allocations: bool = True,
    single_call: bool = False,
) -> BenchmarkCaseResult:
    """Build and measure one case at one size in this process."""
    count = _repeats_for(rows, repeats)
    ids = {"capability_ids": list(spec.capability_ids)}
    if rows in spec.unsupported:
        return BenchmarkCaseResult(
            name=spec.name,
            status="unsupported",
            domain=spec.domain,
            seed=seed,
            rows=rows,
            parameters=ids,
            error_message=spec.unsupported[rows],
        )
    try:
        workload = spec.build(rows, seed)
    except UnsupportedWorkload as error:
        return BenchmarkCaseResult(
            name=spec.name,
            status="unsupported",
            domain=spec.domain,
            seed=seed,
            rows=rows,
            parameters=ids,
            error_message=str(error),
        )
    except Exception as error:  # noqa: BLE001 -- a build failure is a failed case
        return BenchmarkCaseResult(
            name=spec.name,
            status="failed",
            domain=spec.domain,
            seed=seed,
            rows=rows,
            parameters=ids,
            error_type=type(error).__name__,
            error_message=f"building the workload failed: {error}"[:500],
        )
    try:
        schema = input_schema(workload.inputs)
        available = available_memory_bytes()
        result = measure_callable(
            spec.name,
            workload.run,
            digest_fn=workload.digest,
            summary_fn=workload.summary,
            repeats=count,
            seed=seed,
            rows=workload.rows,
            columns=workload.columns,
            parameters={**dict(workload.parameters), **ids},
            input_schema=schema,
            refuse_types=REFUSALS,
            expected=workload.expected,
            domain=spec.domain,
            trace_python_allocations=trace_python_allocations,
            single_call=single_call,
        )
        result.ram_available_at_start_bytes = available
        return result
    finally:
        if workload.cleanup is not None:
            workload.cleanup()


def _run_isolated(
    spec: CaseSpec,
    rows: int,
    *,
    seed: int,
    repeats: int | None,
    trace: bool,
    single_call: bool,
    timeout: float,
) -> BenchmarkCaseResult:
    command = [
        sys.executable,
        "-m",
        "aidatasetkit.benchmark.worker",
        "--case",
        spec.name,
        "--rows",
        str(rows),
        "--seed",
        str(seed),
        "--repeats",
        str(_repeats_for(rows, repeats)),
    ]
    if not trace:
        command.append("--no-trace")
    if single_call:
        command.append("--single-call")
    env = dict(os.environ, PYTHONHASHSEED="0")
    try:
        returncode, stdout, stderr = run_worker(command, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return BenchmarkCaseResult(
            name=spec.name,
            status="failed",
            domain=spec.domain,
            seed=seed,
            rows=rows,
            error_type="WorkerTimeout",
            error_message=f"the worker did not finish within {timeout:g} s",
            parameters={"single_call": single_call},
            isolated_process=True,
        )
    for line in reversed(stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            result = BenchmarkCaseResult.from_dict(json.loads(line[len(RESULT_PREFIX) :]))
            result.isolated_process = True
            return result
    return BenchmarkCaseResult(
        name=spec.name,
        status="failed",
        domain=spec.domain,
        seed=seed,
        rows=rows,
        error_type="WorkerExit",
        error_message=f"worker exited {returncode}: {stderr[-400:]}",
        isolated_process=True,
    )


def run_worker(
    command: Sequence[str], *, timeout: float, env: dict[str, str] | None = None
) -> tuple[int, str, str]:
    """Run a worker; on timeout stop it *and every process it started*, then re-raise.

    ``subprocess.run(timeout=...)`` kills only the direct child. On Windows a
    virtual-environment ``python.exe`` is a launcher that starts the real
    interpreter as a second process, which keeps running and keeps the output
    pipes open, so the timeout neither stops the work nor returns. A timed-out
    measurement that keeps running in the background would also slow every
    case measured after it. The whole process tree is therefore stopped:
    ``taskkill /T`` on Windows, the worker's own process group elsewhere.
    """
    if sys.platform == "win32":
        process = subprocess.Popen(
            list(command), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", env=env,
        )
    else:
        process = subprocess.Popen(
            list(command), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", env=env, start_new_session=True,
        )
    with process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _stop_tree(process)
            process.communicate()
            raise
    return process.returncode, stdout, stderr


def _stop_tree(process: subprocess.Popen[str]) -> None:
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(process.pid)],
            capture_output=True, check=False,
        )
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.kill()


def select_cases(
    names: Iterable[str] | None = None, domains: Iterable[str] | None = None
) -> list[CaseSpec]:
    wanted = set(names or ())
    areas = set(domains or ())
    unknown = wanted - {spec.name for spec in CASES}
    if unknown:
        raise KeyError(f"unknown benchmark cases: {sorted(unknown)}")
    return [
        spec
        for spec in CASES
        if (not wanted or spec.name in wanted) and (not areas or spec.domain in areas)
    ]


def run_suite(
    *,
    sizes: Sequence[int] | None = None,
    repeats: int | None = None,
    include_1m: bool = False,
    smoke: bool = False,
    isolate: bool = False,
    cases: Iterable[str] | None = None,
    domains: Iterable[str] | None = None,
    seed: int = SEED,
    trace_python_allocations: bool = True,
    declared_source_sha: str | None = None,
    progress: Any = None,
    single_call: Iterable[str] = (),
    worker_timeout: float = WORKER_TIMEOUT_SECONDS,
) -> BenchmarkReport:
    """Run the selected cases at the selected sizes.

    ``sizes`` defaults to 1k/10k/100k (plus 1M with ``include_1m``); ``smoke``
    restricts to 1k/10k. A case only runs the sizes it declares; others are
    skipped, and sizes it declares unsupported are reported with the reason.
    """
    if smoke:
        chosen = tuple(SMOKE_SIZES)
    elif sizes is not None:
        chosen = tuple(sizes)
    else:
        chosen = tuple(size for size in ROW_SIZES if size < 1_000_000)
    if include_1m and 1_000_000 not in chosen:
        chosen = (*chosen, 1_000_000)
    results: list[BenchmarkCaseResult] = []
    single = set(single_call)
    for spec in select_cases(cases, domains):
        for rows in spec.all_sizes():
            if rows not in chosen:
                continue
            if isolate:
                result = _run_isolated(
                    spec,
                    rows,
                    seed=seed,
                    repeats=repeats,
                    trace=trace_python_allocations,
                    single_call=spec.name in single,
                    timeout=worker_timeout,
                )
            else:
                result = run_case(
                    spec,
                    rows,
                    seed=seed,
                    repeats=repeats,
                    trace_python_allocations=trace_python_allocations,
                    single_call=spec.name in single,
                )
            results.append(result)
            if progress is not None:
                progress(result)
    return BenchmarkReport(
        schema_version=REPORT_SCHEMA,
        environment=BenchmarkEnvironment.capture(declared_source_sha=declared_source_sha),
        cases=results,
        run_parameters={
            "seed": seed,
            "sizes": list(chosen),
            "repeats": repeats if repeats is not None else {str(k): v for k, v in DEFAULT_REPEATS.items()},
            "isolated_processes": isolate,
            "python_hash_seed": "0" if isolate else os.environ.get("PYTHONHASHSEED"),
            "trace_python_allocations": trace_python_allocations,
            "cases": sorted({spec.name for spec in select_cases(cases, domains)}),
            "single_call_cases": sorted(single),
            "worker_timeout_seconds": worker_timeout if isolate else None,
        },
    )
