"""Unified G11 benchmark suite CLI.

    python scripts/benchmark_suite.py [--smoke] [--include-1m] [--repeats N] [--out PATH]

Reuses the library harness in ``aidatasetkit.benchmark``. Existing
``benchmark_profiling.py`` / ``benchmark_ingestion.py`` remain valid probes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from aidatasetkit.benchmark import run_suite


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="CI-safe short cases only")
    parser.add_argument("--include-1m", action="store_true", help="Include bounded 1M-row cases")
    parser.add_argument("--isolate", action="store_true", help="Run each case in a child process")
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument(
        "--domains",
        default="",
        help="Comma-separated domain filter (empty = all)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/evidence/artifacts/g11_benchmark_report.json"),
    )
    args = parser.parse_args()
    domains = tuple(part.strip() for part in args.domains.split(",") if part.strip()) or None
    report = run_suite(
        repeats=args.repeats if args.repeats is not None else (1 if args.smoke else None),
        smoke=args.smoke,
        include_1m=args.include_1m,
        isolate=args.isolate,
        domains=domains,
        trace_python_allocations=not args.smoke,
    )
    report.write_json(args.out)
    success = sum(1 for c in report.cases if c.status == "success")
    refused = sum(1 for c in report.cases if c.status == "refused")
    failed = sum(1 for c in report.cases if c.status == "failed")
    unsupported = sum(1 for c in report.cases if c.status == "unsupported")
    print(
        f"wrote {args.out} cases={len(report.cases)} "
        f"success={success} refused={refused} unsupported={unsupported} failed={failed} "
        f"sha={report.environment.git_sha}"
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
