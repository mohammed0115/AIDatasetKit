"""The G11 benchmark suite: one harness for every analytical domain.

    python scripts/benchmark_suite.py [--smoke] [--sizes 1000,10000,...] [--include-1m]
        [--case NAME ...] [--domain NAME ...] [--repeats N] [--isolate]
        [--single-call NAME ...] [--worker-timeout SECONDS] [--no-trace]
        [--source-sha SHA] [--out PATH]
    python scripts/benchmark_suite.py --list
    python scripts/benchmark_suite.py --compare BEFORE.json AFTER.json [--markdown PATH]

Recorded evidence uses ``--isolate`` (each case and size in a fresh process).
``--smoke`` runs every case at 1k/10k in this process: that is the CI smoke
run. The exit status is non-zero if any case failed, or if a case did not end
the way it expects (a refusal probe that was not refused, for example).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from aidatasetkit.benchmark import CASES, run_suite
from aidatasetkit.benchmark.compare import (
    comparable_environments,
    compare_reports,
    report_to_markdown,
    to_markdown,
)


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
        text = report_to_markdown(json.loads(args.table.read_text(encoding="utf-8"))) + "\n"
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
        text = header + "\n\n" + table + "\n"
        if args.markdown:
            with open(args.markdown, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
        print(text)
        return 0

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
    report.write_json(args.out)
    counts = report.counts()
    print(
        f"wrote {args.out} cases={len(report.cases)} "
        + " ".join(f"{key}={value}" for key, value in counts.items())
        + f" sha={report.environment.git_sha or report.environment.declared_source_sha}"
    )
    return 1 if counts["failed"] or counts["unexpected"] else 0


if __name__ == "__main__":
    sys.exit(main())
