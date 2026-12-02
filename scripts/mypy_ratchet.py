"""Whole-package mypy with a ratchet (G11-20).

Runs mypy over ``aidatasetkit`` using ``[tool.mypy]`` in pyproject.toml and
compares the errors with ``scripts/mypy_baseline.txt``, the committed list of
known type debt. Nothing is ignored or hidden: every error mypy reports is
either listed in the baseline or fails this check.

* A new error (not in the baseline, or more often than listed) fails.
* A listed error that no longer occurs also fails, so the baseline only
  shrinks; refresh it with ``--update`` after fixing errors.

Errors are compared by file, error code and message, without line numbers, so
unrelated edits do not churn the baseline.

    python scripts/mypy_ratchet.py            # check
    python scripts/mypy_ratchet.py --update   # rewrite the baseline
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "scripts" / "mypy_baseline.txt"
ERROR = re.compile(r"^(?P<path>[^:]+):\d+(?::\d+)?: error: (?P<message>.*?)\s+\[(?P<code>[a-z-]+)\]$")


def _normalize_message(message: str) -> str:
    """Keep baseline matching stable across Unicode micro-sign / mojibake variants."""
    text = unicodedata.normalize("NFKC", message)
    text = text.replace("µ", "u").replace("μ", "u")
    # Drop non-ASCII residue from stub encodings (e.g. mojibake before ``us``).
    return "".join(ch for ch in text if ord(ch) < 128)


def run_mypy() -> tuple[Counter[str], str]:
    completed = subprocess.run(
        [sys.executable, "-m", "mypy", "--no-error-summary", "--no-pretty", "--show-error-codes"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    output = completed.stdout + completed.stderr
    errors: Counter[str] = Counter()
    for line in output.splitlines():
        match = ERROR.match(line.strip())
        if match:
            path = match["path"].replace("\\", "/")
            errors[f"{path}: [{match['code']}] {_normalize_message(match['message'])}"] += 1
    if completed.returncode not in (0, 1) or (completed.returncode == 1 and not errors):
        raise SystemExit(f"mypy did not run cleanly (exit {completed.returncode}):\n{output}")
    return errors, output


def read_baseline() -> Counter[str]:
    if not BASELINE.exists():
        return Counter()
    lines = BASELINE.read_text(encoding="utf-8").splitlines()
    return Counter(
        _normalize_message(line) if ": [" in line else line
        for line in lines
        if line and not line.startswith("#")
    )


def write_baseline(errors: Counter[str]) -> None:
    header = (
        "# Known mypy errors, compared by scripts/mypy_ratchet.py (file, code, message).\n"
        f"# {sum(errors.values())} errors in {len({e.split(':')[0] for e in errors})} files. "
        "Fix errors and run `python scripts/mypy_ratchet.py --update`; never add lines by hand.\n"
    )
    body = "".join(f"{line}\n" for line in sorted(errors.elements()))
    with open(BASELINE, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(header + body)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--update", action="store_true", help="rewrite the baseline")
    args = parser.parse_args(argv)

    errors, _ = run_mypy()
    if args.update:
        write_baseline(errors)
        print(f"baseline updated: {sum(errors.values())} errors")
        return 0

    baseline = read_baseline()
    new = errors - baseline
    fixed = baseline - errors
    files = {e.split(":")[0] for e in errors}
    print(f"mypy: {sum(errors.values())} errors in {len(files)} files; baseline {sum(baseline.values())}")
    if new:
        print(f"\n{sum(new.values())} new error(s) not in the baseline:")
        for line in sorted(new.elements()):
            print(f"  {line}")
    if fixed:
        print(f"\n{sum(fixed.values())} baseline error(s) no longer occur; run with --update:")
        for line in sorted(fixed.elements()):
            print(f"  {line}")
    return 1 if new or fixed else 0


if __name__ == "__main__":
    raise SystemExit(main())
