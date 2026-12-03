"""Run a Python snippet in a child process with a memory ceiling, on every CI platform.

The R1-A resource tests need to show that an adversarial file is refused before it
is inflated. They run the load in a child process and compare the child's peak
memory before and after the call.

* POSIX: the child caps its own address space (``RLIMIT_AS``) before running the
  snippet. A failure to set the cap (for example on macOS, where ``RLIMIT_AS`` is
  not enforced) is tolerated. The peak-memory comparison still applies.
* Windows: there is no ``setrlimit``. The peak working set is read with
  ``GetProcessMemoryInfo`` through ``ctypes`` (standard library, no new dependency).

The snippet reads the peak through ``peak_mb()``, which this module injects. Values
are mebibytes on every platform. ``ru_maxrss`` is KiB on Linux and bytes on macOS.

No shell is involved, so this works without ``bash``. On Windows runners, ``bash``
resolves to the WSL launcher, which fails when no distribution is installed.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

ADDRESS_SPACE_LIMIT = 1_500_000 * 1024  # bytes; same ceiling as `ulimit -v 1500000`

_PRELUDE = textwrap.dedent(
    """
    import sys
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class _Counters(ctypes.Structure):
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

        _psapi = ctypes.WinDLL("psapi")
        _kernel = ctypes.WinDLL("kernel32")
        _kernel.GetCurrentProcess.restype = wintypes.HANDLE
        _psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD
        ]

        def peak_mb():
            counters = _Counters()
            counters.cb = ctypes.sizeof(_Counters)
            if not _psapi.GetProcessMemoryInfo(
                _kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb
            ):
                raise OSError("GetProcessMemoryInfo failed")
            return counters.PeakWorkingSetSize // (1024 * 1024)
    else:
        import resource
        try:
            resource.setrlimit(resource.RLIMIT_AS, (__AS_LIMIT__, __AS_LIMIT__))
        except (ValueError, OSError):
            pass  # not enforceable here (e.g. macOS); the peak comparison still runs
        _unit = 1 if sys.platform == "darwin" else 1024  # ru_maxrss: bytes vs KiB

        def peak_mb():
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * _unit // (1024 * 1024)
    """
)


def run_bounded(snippet: str, *args: str, timeout: float = 120) -> dict:
    """Run ``snippet`` in a fresh interpreter and return the JSON object it prints last."""
    root = Path(__file__).resolve().parents[2]
    code = _PRELUDE.replace("__AS_LIMIT__", str(ADDRESS_SPACE_LIMIT)) + textwrap.dedent(snippet)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    done = subprocess.run(
        [sys.executable, "-c", code, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])
