"""The G11 benchmark suite: one harness for every analytical domain.

    python scripts/benchmark_suite.py [--smoke] [--sizes 1000,10000,...] [--include-1m]
        [--case NAME ...] [--domain NAME ...] [--repeats N] [--isolate]
        [--single-call NAME ...] [--worker-timeout SECONDS] [--no-trace]
        [--source-sha SHA] [--out PATH]
    python scripts/benchmark_suite.py --list
    python scripts/benchmark_suite.py --compare BEFORE.json AFTER.json [--markdown PATH]

Recorded evidence uses ``--isolate`` (each case and size in a fresh process).
``--smoke`` runs every case at 1k/10k in this process: that is the CI smoke
run. Every report records its machine profile (PERF-007, R5-B) under
``run_parameters.machine_profile``: OS, CPU model and count, total RAM, Python,
pandas and numpy versions, an ``id`` digest of those fields and an optional
``--machine-profile`` label, plus the 1-minute load average before and after the
run (other processes skew timings). Figures from reports whose profile ``id``
differs were measured on different machines or stacks and are not compared. The exit status is non-zero if any case failed, or if a case did not end
the way it expects (a refusal probe that was not refused, for example).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from aidatasetkit.benchmark import CASES, run_suite
from aidatasetkit.benchmark.compare import (
    comparable_environments,
    compare_reports,
    report_to_markdown,
    to_markdown,
)
from aidatasetkit.benchmark.harness import stable_digest

#: Environment fields that define where figures were measured (PERF-007).
_PROFILE_FIELDS = (
    "os_name",
    "os_release",
    "machine",
    "cpu_model",
    "cpu_count",
    "ram_total_bytes",
    "python_implementation",
    "python_version",
)
_PROFILE_PACKAGES = ("pandas", "numpy")


def machine_profile(environment: Mapping[str, Any], label: str | None = None) -> dict[str, Any]:
    """The machine and stack a report was measured on, with a comparable ``id``.

    Missing fields (older reports) stay ``None``; nothing is guessed.
    """
    fields: dict[str, Any] = {name: environment.get(name) for name in _PROFILE_FIELDS}
    versions = environment.get("dependency_versions") or {}
    for package in _PROFILE_PACKAGES:
        fields[f"{package}_version"] = versions.get(package)
    return {"label": label, "id": stable_digest(fields), "fields": fields}


def describe_profile(profile: Mapping[str, Any]) -> str:
    """One line naming the machine profile, for tables and the run summary."""
    fields = profile.get("fields") or {}

    def text(name: str) -> str:
        value = fields.get(name)
        return "unknown" if value is None else str(value)

    ram = fields.get("ram_total_bytes")
    ram_text = "unknown" if ram is None else f"{ram / 2**30:.1f} GiB"
    label = f" ({profile['label']})" if profile.get("label") else ""
    return (
        f"Machine profile {profile.get('id')}{label}: {text('os_name')} {text('os_release')} "
        f"{text('machine')}, CPU {text('cpu_model')} x{text('cpu_count')}, RAM {ram_text}, "
        f"{text('python_implementation')} {text('python_version')}, "
        f"pandas {text('pandas_version')}, numpy {text('numpy_version')}"
    )


def _load_average() -> list[float] | None:
    """The 1/5/15-minute load averages, or ``None`` where the OS has none."""
    try:
        return [round(value, 2) for value in os.getloadavg()]
    except (AttributeError, OSError):
        return None


def _sizes(text: str) -> tuple[int, ...]:
    return tuple(int(part.replace("_", "")) for part in text.split(",") if part.strip())


def _progress(result) -> None:  # type: ignore[no-untyped-def]
    median = "—" if result.median_seconds is None else f"{result.median_seconds:.4f}s"
    cold = "—" if result.cold_seconds is None else f"{result.cold_seconds:.4f}s"
    print(
        f"{result.name:32s} {result.rows!s:>9} {result.status:11s} "
        f"median={median} cold={cold} {result.limit_name or ''}",
        flush=True,
    )


def _domains(args: argparse.Namespace) -> list[str] | None:
    chosen = list(args.domain or [])
    if args.domains:
        chosen.extend(part.strip() for part in args.domains.split(",") if part.strip())
    return chosen or None


def main(argv: list[str] | None = None) -> int:
    # A console code page that lacks a character (cp1252, cp1256, ...) must not
    # crash the run; files are always written as UTF-8.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="every case at 1k/10k, in-process")
    parser.add_argument("--sizes", type=_sizes, default=None)
    parser.add_argument("--include-1m", action="store_true")
    parser.add_argument("--case", action="append", default=None)
    parser.add_argument("--domain", action="append", default=None, help="repeatable")
    parser.add_argument("--domains", default=None, help="comma-separated domains")
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--isolate", action="store_true")
    parser.add_argument("--single-call", action="append", default=[])
    parser.add_argument("--worker-timeout", type=float, default=3600.0)
    parser.add_argument("--no-trace", action="store_true")
    parser.add_argument("--source-sha", default=None)
    parser.add_argument(
        "--machine-profile", default=None, help="label recorded with the machine profile"
    )
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--out", type=Path, default=Path("docs/evidence/artifacts/g11_benchmark_report.json")
    )
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("BEFORE", "AFTER"))
    parser.add_argument("--markdown", type=Path, default=None)
    parser.add_argument("--table", type=Path, metavar="REPORT", help="render one report as markdown")
    args = parser.parse_args(argv)

    if args.list:
        for spec in CASES:
            print(f"{spec.name:34s} {spec.domain:14s} {','.join(map(str, spec.all_sizes()))}")
        return 0

    if args.table:
        loaded = json.loads(args.table.read_text(encoding="utf-8"))
        recorded = (loaded.get("run_parameters") or {}).get("machine_profile") or {}
        profile = machine_profile(loaded.get("environment") or {}, recorded.get("label"))
        text = describe_profile(profile) + "\n\n" + report_to_markdown(loaded) + "\n"
        if args.markdown:
            with open(args.markdown, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
        print(text)
        return 0

    if args.compare:
        before = json.loads(args.compare[0].read_text(encoding="utf-8"))
        after = json.loads(args.compare[1].read_text(encoding="utf-8"))
        differing = comparable_environments(before, after)
        table = to_markdown(compare_reports(before, after))
        header = (
            "Environments comparable."
            if not differing
            else f"Environments differ in: {', '.join(differing)}."
        )
        profiles = "\n".join(
            f"{side}: " + describe_profile(machine_profile(report.get("environment") or {}))
            for side, report in (("Before", before), ("After", after))
        )
        text = header + "\n" + profiles + "\n\n" + table + "\n"
        if args.markdown:
            with open(args.markdown, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
        print(text)
        return 0

    load_at_start = _load_average()
    report = run_suite(
        sizes=args.sizes,
        repeats=args.repeats,
        include_1m=args.include_1m,
        smoke=args.smoke,
        isolate=args.isolate,
        cases=args.case,
        domains=_domains(args),
        trace_python_allocations=not args.no_trace,
        declared_source_sha=args.source_sha,
        progress=None if args.quiet else _progress,
        single_call=args.single_call,
        worker_timeout=args.worker_timeout,
    )
    profile = machine_profile(report.environment.to_dict(), args.machine_profile)
    report.run_parameters["machine_profile"] = profile
    report.run_parameters["load_average_at_start"] = load_at_start
    report.run_parameters["load_average_at_end"] = _load_average()
    report.write_json(args.out)
    counts = report.counts()
    print(describe_profile(profile))
    print(
        f"wrote {args.out} cases={len(report.cases)} "
        + " ".join(f"{key}={value}" for key, value in counts.items())
        + f" sha={report.environment.git_sha or report.environment.declared_source_sha}"
    )
    return 1 if counts["failed"] or counts["unexpected"] else 0


if __name__ == "__main__":
    sys.exit(main())
