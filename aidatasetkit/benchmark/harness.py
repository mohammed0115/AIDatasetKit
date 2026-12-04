"""Measurement primitives for the G11 benchmark suite (G11-01/02/06/11).

One coherent methodology, used by every case in :mod:`aidatasetkit.benchmark.cases`:

* **Cold** -- the first call of the workload in the measuring process, after the
  library is imported and the input is built. When the suite runs isolated
  (the default for recorded evidence) that process is fresh, so cold includes
  lazy imports and first-touch allocation inside the operation.
* **Warm** -- one discarded warm-up call, then ``repeats`` timed calls. The
  median, minimum, maximum and standard deviation are recorded; nothing else
  runs in the timed section (no digest, no sampler, no tracemalloc).
* **Memory** -- one further call while a background thread samples the
  process's *current* resident set. The report keeps the RSS before the call
  (baseline), the highest sample (absolute peak) and their difference
  (incremental peak). The operating system's lifetime high-water mark is kept
  separately; it also counts input generation, so it is an upper bound only.
* **Python allocations** -- one further call under :mod:`tracemalloc`. This is
  the peak of Python-tracked allocations (numpy reports its buffers to it). It
  is not process memory and is never added to or compared with RSS.
* **Correctness** -- a digest of the cold result and of the last warm result.
  They must match; a mismatch is reported as non-determinism.

``single_call=True`` is for workloads too slow to repeat (used only to record
how slow a pre-optimisation version was): one cold call is timed while the
RSS sampler runs, and nothing is repeated. It is labelled in the result.

Statuses: ``success``, ``refused`` (a resource limit refused the workload),
``unsupported`` (the environment or the library version cannot run it), and
``failed`` (anything else). A case also states what it *expects*; a refusal
probe expects ``refused``. Nothing here defines a service level.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
import tracemalloc
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "BenchmarkCaseResult",
    "BenchmarkEnvironment",
    "BenchmarkReport",
    "RssSampler",
    "UnsupportedWorkload",
    "current_rss_bytes",
    "measure_callable",
    "peak_rss_bytes",
    "process_rss_bytes",
    "stable_digest",
]

STATUSES = ("success", "refused", "unsupported", "failed")

LIMITATIONS = (
    "Figures are measurements on the recorded machine; they are not service levels.",
    "RSS is resident memory of the measuring process only; child processes are not counted.",
    "Incremental RSS is sampled; a peak shorter than the sampling interval can be missed.",
    "The process high-water mark includes input generation and is an upper bound only.",
    "tracemalloc counts Python-tracked allocations only; it is not process memory.",
    "Cold is the first call in the measuring process, not a cold operating-system cache.",
)


class UnsupportedWorkload(Exception):
    """Raised by a case builder when the environment or library cannot run it."""


# --------------------------------------------------------------------------- memory


def _windows_counters() -> tuple[int, int] | None:
    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(ProcessMemoryCounters)
    windll = getattr(ctypes, "windll")  # noqa: B009 -- absent off Windows
    kernel32 = windll.kernel32
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = windll.psapi
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ProcessMemoryCounters),
        wintypes.DWORD,
    ]
    if not psapi.GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    ):
        return None
    return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)


def _macos_resident() -> int | None:
    import ctypes
    import ctypes.util

    class ProcTaskInfo(ctypes.Structure):
        _fields_ = [
            ("pti_virtual_size", ctypes.c_uint64),
            ("pti_resident_size", ctypes.c_uint64),
            ("pti_total_user", ctypes.c_uint64),
            ("pti_total_system", ctypes.c_uint64),
            ("pti_threads_user", ctypes.c_uint64),
            ("pti_threads_system", ctypes.c_uint64),
        ] + [
            (name, ctypes.c_int32)
            for name in (
                "pti_policy",
                "pti_faults",
                "pti_pageins",
                "pti_cow_faults",
                "pti_messages_sent",
                "pti_messages_received",
                "pti_syscalls_mach",
                "pti_syscalls_unix",
                "pti_csw",
                "pti_threadnum",
                "pti_numrunning",
                "pti_priority",
            )
        ]

    path = ctypes.util.find_library("proc") or "/usr/lib/libproc.dylib"
    libproc = ctypes.CDLL(path)
    info = ProcTaskInfo()
    size = ctypes.sizeof(info)
    written = libproc.proc_pidinfo(os.getpid(), 4, ctypes.c_uint64(0), ctypes.byref(info), size)
    if written != size:
        return None
    return int(info.pti_resident_size)


def current_rss_bytes() -> int | None:
    """Current resident set size of this process, or ``None`` if unavailable."""
    try:
        if sys.platform.startswith("win"):
            counters = _windows_counters()
            return None if counters is None else counters[0]
        if sys.platform.startswith("linux"):
            with open("/proc/self/statm", encoding="ascii") as handle:
                resident_pages = int(handle.read().split()[1])
            return resident_pages * os.sysconf("SC_PAGE_SIZE")
        if sys.platform == "darwin":
            return _macos_resident()
    except Exception:  # noqa: BLE001 -- best effort; absence is reported, not guessed
        return None
    return None


def peak_rss_bytes() -> int | None:
    """Lifetime resident high-water mark of this process, or ``None``."""
    try:
        if sys.platform.startswith("win"):
            counters = _windows_counters()
            return None if counters is None else counters[1]
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB; macOS reports bytes.
        return int(usage) if sys.platform == "darwin" else int(usage) * 1024
    except Exception:  # noqa: BLE001
        return None


def process_rss_bytes() -> int | None:
    """Backward-compatible name for :func:`peak_rss_bytes` (lifetime high-water mark)."""
    return peak_rss_bytes()


class RssSampler:
    """Sample current RSS on a background thread; keep the highest value seen."""

    def __init__(self, interval_seconds: float = 0.002) -> None:
        self.interval_seconds = interval_seconds
        self.peak: int | None = None
        self.samples = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="rss-sampler", daemon=True)

    def _observe(self) -> None:
        value = current_rss_bytes()
        if value is not None:
            self.samples += 1
            if self.peak is None or value > self.peak:
                self.peak = value

    def _run(self) -> None:
        while not self._stop.is_set():
            self._observe()
            self._stop.wait(self.interval_seconds)

    def __enter__(self) -> RssSampler:
        self._observe()
        self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._stop.set()
        self._thread.join()
        self._observe()


# ---------------------------------------------------------------------- environment


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
            cwd=Path(__file__).resolve().parents[2],
        )
    except Exception:  # noqa: BLE001
        return None
    return out.stdout.strip()


def _cpu_model() -> str | None:
    try:
        if sys.platform.startswith("win"):
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            with key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    if line.lower().startswith(("model name", "hardware", "cpu model")):
                        return line.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
            return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None
    return platform.processor() or None


def available_memory_bytes() -> int | None:
    """Physical memory available now, in bytes; ``None`` where unknown."""
    return _memory_totals()[1]


def _memory_totals() -> tuple[int | None, int | None]:
    """(total, available) physical memory in bytes; ``None`` where unknown."""
    try:
        if sys.platform.startswith("win"):
            import ctypes

            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatusEx()
            status.dwLength = ctypes.sizeof(MemoryStatusEx)
            windll = getattr(ctypes, "windll")  # noqa: B009
            if windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys), int(status.ullAvailPhys)
            return None, None
        if sys.platform.startswith("linux"):
            values: dict[str, int] = {}
            with open("/proc/meminfo", encoding="ascii") as handle:
                for line in handle:
                    name, _, rest = line.partition(":")
                    values[name] = int(rest.split()[0]) * 1024
            return values.get("MemTotal"), values.get("MemAvailable")
        if sys.platform == "darwin":
            out = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
            return int(out.stdout.strip()), None
    except Exception:  # noqa: BLE001
        return None, None
    return None, None


_DEPENDENCIES = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "pyarrow",
    "matplotlib",
    "openpyxl",
)


def _dependency_versions() -> dict[str, str]:
    from importlib import metadata

    versions: dict[str, str] = {}
    for name in _DEPENDENCIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


@dataclass(frozen=True)
class BenchmarkEnvironment:
    """Where a report was measured. Unknown values are ``None``, never guessed."""

    git_sha: str | None
    git_dirty: bool | None
    library_version: str
    python_version: str
    python_implementation: str
    os_name: str
    os_release: str
    platform: str
    machine: str
    cpu_model: str | None
    cpu_count: int | None
    ram_total_bytes: int | None
    ram_available_bytes: int | None
    dependency_versions: dict[str, str]
    declared_source_sha: str | None = None

    @classmethod
    def capture(cls, *, declared_source_sha: str | None = None) -> BenchmarkEnvironment:
        from aidatasetkit import __version__

        total, available = _memory_totals()
        sha = _git("rev-parse", "HEAD")
        porcelain = _git("status", "--porcelain", "--untracked-files=no")
        return cls(
            git_sha=sha or None,
            git_dirty=None if porcelain is None else bool(porcelain),
            library_version=__version__,
            python_version=platform.python_version(),
            python_implementation=platform.python_implementation(),
            os_name=platform.system(),
            os_release=platform.release(),
            platform=platform.platform(),
            machine=platform.machine(),
            cpu_model=_cpu_model(),
            cpu_count=os.cpu_count(),
            ram_total_bytes=total,
            ram_available_bytes=available,
            dependency_versions=_dependency_versions(),
            declared_source_sha=declared_source_sha,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- results


@dataclass
class BenchmarkCaseResult:
    """One case at one size. Every figure the harness did not measure is ``None``."""

    name: str
    status: str
    domain: str = ""
    expected: str = "success"
    seed: int | None = None
    rows: int | None = None
    columns: int | None = None
    parameters: dict[str, Any] = field(default_factory=dict)
    input_schema: dict[str, Any] = field(default_factory=dict)
    output_summary: dict[str, Any] = field(default_factory=dict)
    warm_up: str = "one discarded call after the cold call"
    repeats: int = 0
    cold_seconds: float | None = None
    warm_seconds: list[float] = field(default_factory=list)
    median_seconds: float | None = None
    min_seconds: float | None = None
    max_seconds: float | None = None
    stdev_seconds: float | None = None
    rss_baseline_bytes: int | None = None
    rss_peak_bytes: int | None = None
    rss_incremental_peak_bytes: int | None = None
    rss_samples: int = 0
    rss_sample_interval_seconds: float | None = None
    process_high_water_rss_bytes: int | None = None
    tracemalloc_peak_bytes: int | None = None
    # Physical memory available just before this case was measured. Under memory
    # pressure the OS trims working sets, so timings and RSS are not comparable;
    # this field lets a reader see that instead of guessing.
    ram_available_at_start_bytes: int | None = None
    digest: str | None = None
    deterministic: bool | None = None
    isolated_process: bool = False
    error_type: str | None = None
    error_message: str | None = None
    error_code: str | None = None
    limit_name: str | None = None
    notes: tuple[str, ...] = ()

    @property
    def expectation_met(self) -> bool:
        return self.status == self.expected or (
            self.status == "unsupported" and self.expected != "failed"
        )

    @property
    def peak_tracemalloc_bytes(self) -> int | None:
        """Backward-compatible alias of :attr:`tracemalloc_peak_bytes`."""
        return self.tracemalloc_peak_bytes

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["notes"] = list(self.notes)
        payload["expectation_met"] = self.expectation_met
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> BenchmarkCaseResult:
        known = {name for name in cls.__dataclass_fields__}
        values = {key: value for key, value in payload.items() if key in known}
        values["notes"] = tuple(values.get("notes", ()))
        return cls(**values)


@dataclass
class BenchmarkReport:
    schema_version: str
    environment: BenchmarkEnvironment
    cases: list[BenchmarkCaseResult]
    limitations: tuple[str, ...] = LIMITATIONS
    run_parameters: dict[str, Any] = field(default_factory=dict)

    def counts(self) -> dict[str, int]:
        tally = {status: 0 for status in STATUSES}
        for case in self.cases:
            tally[case.status] = tally.get(case.status, 0) + 1
        tally["unexpected"] = sum(1 for case in self.cases if not case.expectation_met)
        return tally

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "environment": self.environment.to_dict(),
            "run_parameters": dict(self.run_parameters),
            "counts": self.counts(),
            "cases": [case.to_dict() for case in self.cases],
            "limitations": list(self.limitations),
        }

    def write_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.to_dict(), indent=2, sort_keys=True, default=repr) + "\n"
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)


# --------------------------------------------------------------------------- digests


def stable_digest(payload: Any) -> str:
    """A short SHA-256 of a canonical JSON rendering of ``payload``."""
    text = json.dumps(payload, sort_keys=True, default=repr, allow_nan=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# ------------------------------------------------------------------------ measuring


def _error_fields(error: BaseException) -> dict[str, Any]:
    return {
        "error_type": type(error).__name__,
        "error_message": str(error)[:500],
        "error_code": getattr(error, "code", None),
        "limit_name": getattr(error, "limit_name", None),
    }


def _sampled_call(
    function: Callable[[], Any], interval: float
) -> tuple[int | None, int | None, int, BaseException | None]:
    gc.collect()
    baseline = current_rss_bytes()
    error: BaseException | None = None
    with RssSampler(interval) as sampler:
        try:
            function()
        except Exception as caught:  # noqa: BLE001 -- returned to the caller
            error = caught
    return baseline, sampler.peak, sampler.samples, error


def measure_callable(
    name: str,
    function: Callable[[], Any],
    *,
    digest_fn: Callable[[Any], str] | None = None,
    summary_fn: Callable[[Any], Mapping[str, Any]] | None = None,
    repeats: int = 5,
    seed: int | None = None,
    rows: int | None = None,
    columns: int | None = None,
    parameters: Mapping[str, Any] | None = None,
    input_schema: Mapping[str, Any] | None = None,
    refuse_types: tuple[type[BaseException], ...] = (),
    expected: str = "success",
    domain: str = "",
    sample_interval_seconds: float = 0.002,
    trace_python_allocations: bool = True,
    single_call: bool = False,
) -> BenchmarkCaseResult:
    """Measure ``function`` with the methodology in the module docstring."""
    if single_call:
        return _single_call(
            name,
            function,
            digest_fn=digest_fn,
            summary_fn=summary_fn,
            seed=seed,
            rows=rows,
            columns=columns,
            parameters=parameters,
            input_schema=input_schema,
            refuse_types=refuse_types,
            expected=expected,
            domain=domain,
            interval=sample_interval_seconds,
        )
    base = BenchmarkCaseResult(
        name=name,
        status="failed",
        domain=domain,
        expected=expected,
        seed=seed,
        rows=rows,
        columns=columns,
        parameters=dict(parameters or {}),
        input_schema=dict(input_schema or {}),
        repeats=max(1, int(repeats)),
        rss_sample_interval_seconds=sample_interval_seconds,
    )

    # Cold call: nothing else running in the timed section.
    gc.collect()
    start = time.perf_counter()
    try:
        result = function()
    except refuse_types as error:
        elapsed = time.perf_counter() - start
        return _refused(base, function, error, elapsed, sample_interval_seconds)
    except UnsupportedWorkload as error:
        base.status = "unsupported"
        base.error_message = str(error)
        return base
    except Exception as error:  # noqa: BLE001 -- the harness classifies failures
        base.cold_seconds = time.perf_counter() - start
        for key, value in _error_fields(error).items():
            setattr(base, key, value)
        return base
    base.cold_seconds = time.perf_counter() - start

    try:
        cold_digest = digest_fn(result) if digest_fn is not None else None
        if summary_fn is not None:
            base.output_summary = dict(summary_fn(result))
        del result
        function()  # warm-up, discarded
        samples: list[float] = []
        last: Any = None
        for _ in range(base.repeats):
            last = None
            gc.collect()
            start = time.perf_counter()
            last = function()
            samples.append(time.perf_counter() - start)
        warm_digest = digest_fn(last) if digest_fn is not None else None
        del last

        rss_base, rss_peak, rss_count, rss_error = _sampled_call(
            function, sample_interval_seconds
        )
        if rss_error is not None:
            raise rss_error

        trace_peak: int | None = None
        if trace_python_allocations:
            gc.collect()
            tracemalloc.start()
            try:
                function()
                trace_peak = int(tracemalloc.get_traced_memory()[1])
            finally:
                tracemalloc.stop()
    except Exception as error:  # noqa: BLE001
        for key, value in _error_fields(error).items():
            setattr(base, key, value)
        base.notes = ("failed after a successful cold call",)
        return base

    _record_success(
        base,
        samples,
        rss=(rss_base, rss_peak, rss_count),
        trace_peak=trace_peak,
        digests=(cold_digest, warm_digest),
        digested=digest_fn is not None,
    )
    return base


def _record_success(
    base: BenchmarkCaseResult,
    samples: list[float],
    *,
    rss: tuple[int | None, int | None, int],
    trace_peak: int | None,
    digests: tuple[str | None, str | None],
    digested: bool,
) -> None:
    """Fill a successful result; extracted unchanged from measure_callable (ARCH-010)."""
    rss_base, rss_peak, rss_count = rss
    cold_digest, warm_digest = digests
    base.status = "success"
    base.warm_seconds = samples
    base.median_seconds = statistics.median(samples)
    base.min_seconds = min(samples)
    base.max_seconds = max(samples)
    base.stdev_seconds = statistics.stdev(samples) if len(samples) > 1 else 0.0
    base.rss_baseline_bytes = rss_base
    base.rss_peak_bytes = rss_peak
    base.rss_incremental_peak_bytes = (
        None if rss_base is None or rss_peak is None else max(0, rss_peak - rss_base)
    )
    base.rss_samples = rss_count
    base.process_high_water_rss_bytes = peak_rss_bytes()
    base.tracemalloc_peak_bytes = trace_peak
    base.digest = cold_digest
    base.deterministic = None if not digested else cold_digest == warm_digest


def _refused(
    base: BenchmarkCaseResult,
    function: Callable[[], Any],
    error: BaseException,
    elapsed: float,
    interval: float,
) -> BenchmarkCaseResult:
    """A refusal: record how long it took and how much memory grew before it."""
    base.status = "refused"
    base.cold_seconds = elapsed
    for key, value in _error_fields(error).items():
        setattr(base, key, value)
    rss_base, rss_peak, rss_count, _ = _sampled_call(function, interval)
    base.rss_baseline_bytes = rss_base
    base.rss_peak_bytes = rss_peak
    base.rss_incremental_peak_bytes = (
        None if rss_base is None or rss_peak is None else max(0, rss_peak - rss_base)
    )
    base.rss_samples = rss_count
    base.process_high_water_rss_bytes = peak_rss_bytes()
    return base


def _single_call(
    name: str,
    function: Callable[[], Any],
    *,
    digest_fn: Callable[[Any], str] | None,
    summary_fn: Callable[[Any], Mapping[str, Any]] | None,
    seed: int | None,
    rows: int | None,
    columns: int | None,
    parameters: Mapping[str, Any] | None,
    input_schema: Mapping[str, Any] | None,
    refuse_types: tuple[type[BaseException], ...],
    expected: str,
    domain: str,
    interval: float,
) -> BenchmarkCaseResult:
    result = BenchmarkCaseResult(
        name=name,
        status="failed",
        domain=domain,
        expected=expected,
        seed=seed,
        rows=rows,
        columns=columns,
        parameters=dict(parameters or {}),
        input_schema=dict(input_schema or {}),
        warm_up="none: single cold call with the RSS sampler running",
        repeats=0,
        rss_sample_interval_seconds=interval,
        notes=("single_call protocol: no warm repeats, no tracemalloc run",),
    )
    gc.collect()
    baseline = current_rss_bytes()
    value: Any = None
    error: BaseException | None = None
    with RssSampler(interval) as sampler:
        start = time.perf_counter()
        try:
            value = function()
        except Exception as caught:  # noqa: BLE001
            error = caught
        result.cold_seconds = time.perf_counter() - start
    result.rss_baseline_bytes = baseline
    result.rss_peak_bytes = sampler.peak
    result.rss_samples = sampler.samples
    if baseline is not None and sampler.peak is not None:
        result.rss_incremental_peak_bytes = max(0, sampler.peak - baseline)
    result.process_high_water_rss_bytes = peak_rss_bytes()
    if error is not None:
        if isinstance(error, refuse_types):
            result.status = "refused"
        elif isinstance(error, UnsupportedWorkload):
            result.status = "unsupported"
        for key, item in _error_fields(error).items():
            setattr(result, key, item)
        return result
    result.status = "success"
    result.digest = digest_fn(value) if digest_fn is not None else None
    if summary_fn is not None:
        result.output_summary = dict(summary_fn(value))
    return result


def finite_or_none(value: float | None) -> float | None:
    """JSON-safe float: ``None`` for NaN or infinity."""
    if value is None or not math.isfinite(value):
        return None
    return value
