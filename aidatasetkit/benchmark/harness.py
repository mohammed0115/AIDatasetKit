"""Environment capture and timed measurement primitives (G11-01/02/06/11)."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import tracemalloc
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

__all__ = [
    "BenchmarkCaseResult",
    "BenchmarkEnvironment",
    "BenchmarkReport",
    "measure_callable",
    "process_rss_bytes",
]


def process_rss_bytes() -> int | None:
    """Best-effort current process RSS in bytes.

    Returns ``None`` when the platform does not expose RSS. This is absolute
    process RSS, not incremental and not equivalent to ``tracemalloc``.
    Child-process memory is not included.
    """
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux: KiB; macOS: bytes.
        if sys.platform == "darwin":
            return int(usage)
        return int(usage) * 1024
    except Exception:
        pass
    if sys.platform.startswith("win"):
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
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

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            ):
                return int(counters.WorkingSetSize)
        except Exception:
            return None
    return None


def _git_sha() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            cwd=Path(__file__).resolve().parents[2],
        )
        return out.strip() or None
    except Exception:
        return None


def _dep_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in ("numpy", "pandas", "scipy", "sklearn"):
        try:
            mod = __import__(name if name != "sklearn" else "sklearn")
            versions[name] = getattr(mod, "__version__", "unknown")
        except Exception:
            versions[name] = "missing"
    return versions


@dataclass(frozen=True)
class BenchmarkEnvironment:
    git_sha: str | None
    python_version: str
    platform: str
    machine: str
    processor: str
    cpu_count: int | None
    ram_bytes: int | None
    dependency_versions: dict[str, str]

    @classmethod
    def capture(cls) -> BenchmarkEnvironment:
        ram: int | None
        try:
            import psutil  # type: ignore

            ram = int(psutil.virtual_memory().total)
        except Exception:
            ram = None
            if hasattr(os, "sysconf"):
                try:
                    ram = int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
                except Exception:
                    ram = None
        return cls(
            git_sha=_git_sha(),
            python_version=sys.version.split()[0],
            platform=platform.platform(),
            machine=platform.machine(),
            processor=platform.processor() or platform.machine(),
            cpu_count=os.cpu_count(),
            ram_bytes=ram,
            dependency_versions=_dep_versions(),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BenchmarkCaseResult:
    name: str
    status: str  # success | refused | unsupported | failed
    seed: int | None = None
    rows: int | None = None
    columns: int | None = None
    parameters: dict[str, Any] = field(default_factory=dict)
    warm_up: str = "one discarded invocation"
    cold_seconds: float | None = None
    warm_seconds: list[float] = field(default_factory=list)
    median_seconds: float | None = None
    stdev_seconds: float | None = None
    peak_rss_bytes: int | None = None
    peak_tracemalloc_bytes: int | None = None
    digest: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["notes"] = list(self.notes)
        return payload


@dataclass
class BenchmarkReport:
    schema_version: str
    environment: BenchmarkEnvironment
    cases: list[BenchmarkCaseResult]
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "environment": self.environment.to_dict(),
            "cases": [case.to_dict() for case in self.cases],
            "limitations": list(self.limitations),
        }

    def write_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")


def measure_callable(
    name: str,
    function: Callable[[], Any],
    *,
    digest_fn: Callable[[Any], str] | None = None,
    repeats: int = 5,
    seed: int | None = None,
    rows: int | None = None,
    columns: int | None = None,
    parameters: dict[str, Any] | None = None,
    refuse_types: tuple[type[BaseException], ...] = (),
) -> BenchmarkCaseResult:
    """Time ``function`` with warm-up, cold, warm repeats, RSS and tracemalloc.

    Distinguishes success, resource refusal, and failure. Does not invent SLAs.
    """
    params = dict(parameters or {})
    notes: list[str] = [
        "peak_rss is absolute process RSS when available; not incremental.",
        "tracemalloc measures Python-allocated bytes only; not total RSS.",
        "Child-process memory is not accounted.",
    ]
    try:
        rss_before = process_rss_bytes()
        cold_start = time.perf_counter()
        cold_result = function()
        cold_seconds = time.perf_counter() - cold_start

        # Discarded warm-up after cold measurement already exercised the path.
        _ = function()
        samples: list[float] = []
        result = cold_result
        for _ in range(max(1, repeats)):
            start = time.perf_counter()
            result = function()
            samples.append(time.perf_counter() - start)

        tracemalloc.start()
        _ = function()
        peak_trace = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        rss_after = process_rss_bytes()

        digest = digest_fn(result) if digest_fn is not None else None
        return BenchmarkCaseResult(
            name=name,
            status="success",
            seed=seed,
            rows=rows,
            columns=columns,
            parameters=params,
            cold_seconds=cold_seconds,
            warm_seconds=samples,
            median_seconds=statistics.median(samples),
            stdev_seconds=statistics.stdev(samples) if len(samples) > 1 else 0.0,
            peak_rss_bytes=rss_after,
            peak_tracemalloc_bytes=int(peak_trace),
            digest=digest,
            notes=tuple(
                notes
                + (
                    []
                    if rss_before is None or rss_after is None
                    else [f"rss_delta_bytes={rss_after - rss_before}"]
                )
            ),
        )
    except refuse_types as error:
        return BenchmarkCaseResult(
            name=name,
            status="refused",
            seed=seed,
            rows=rows,
            columns=columns,
            parameters=params,
            error_type=type(error).__name__,
            error_message=str(error),
            notes=tuple(notes),
        )
    except Exception as error:  # noqa: BLE001 — harness must classify failures
        return BenchmarkCaseResult(
            name=name,
            status="failed",
            seed=seed,
            rows=rows,
            columns=columns,
            parameters=params,
            error_type=type(error).__name__,
            error_message=str(error),
            notes=tuple(notes),
        )


def stable_digest(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, default=repr)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
