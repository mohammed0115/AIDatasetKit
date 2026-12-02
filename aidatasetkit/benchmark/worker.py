"""Child-process entry point: measure one case at one size and print the result.

    python -m aidatasetkit.benchmark.worker --case NAME --rows N [--seed S] [--repeats R]

Used by :func:`aidatasetkit.benchmark.run_suite` with ``isolate=True``.
"""

from __future__ import annotations

import argparse
import json

from aidatasetkit.benchmark.cases import SEED, case_by_name
from aidatasetkit.benchmark.suite import RESULT_PREFIX, run_case


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--no-trace", action="store_true")
    parser.add_argument("--single-call", action="store_true")
    args = parser.parse_args(argv)
    result = run_case(
        case_by_name(args.case),
        args.rows,
        seed=args.seed,
        repeats=args.repeats,
        trace_python_allocations=not args.no_trace,
        single_call=args.single_call,
    )
    print(RESULT_PREFIX + json.dumps(result.to_dict(), sort_keys=True, default=repr), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
