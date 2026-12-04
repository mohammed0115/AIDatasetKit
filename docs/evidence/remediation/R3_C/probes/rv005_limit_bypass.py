"""RV-005 severity: can the ingestion limits be bypassed before the refusal?

Swaps the CSV after validation for one with a 50M-character field, under
max_source_bytes=1000 and max_field_length=10, and reports what pandas was
asked to parse, the outcome, and the growth of peak RSS. Linux (ru_maxrss KiB).
Usage: PYTHONPATH=<tree> python rv005_limit_bypass.py <scratch-dir>
"""
from __future__ import annotations

import resource
import sys
from pathlib import Path

import pandas as pd

from aidatasetkit.ingestion import loader
from aidatasetkit.ingestion.loader import load_table
from aidatasetkit.ingestion.types import IngestionLimits

work = Path(sys.argv[1])
work.mkdir(parents=True, exist_ok=True)
path = work / "rv005.csv"
path.write_bytes(b"h\nok\n")
FIELD = 50_000_000
seen = []
real_plan, real_csv = loader.plan_delimited, pd.read_csv


def plan_then_swap(*args, **kwargs):
    plan = real_plan(*args, **kwargs)
    chunk = b"Z" * 1_000_000  # written in chunks: the probe itself stays small
    with open(path, "wb") as handle:
        handle.write(b"h\n")
        for _ in range(FIELD // len(chunk)):
            handle.write(chunk)
        handle.write(b"\n")
    return plan


def spy(source, *args, **kwargs):
    seen.append("path" if isinstance(source, (str, Path)) else f"buffer:{len(source.getvalue())}B")
    return real_csv(source, *args, **kwargs)


loader.plan_delimited = plan_then_swap
loader.pd.read_csv = spy
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
try:
    load_table(path, limits=IngestionLimits(max_source_bytes=1000, max_field_length=10))
    outcome = "LOADED"
except Exception as error:  # noqa: BLE001
    outcome = type(error).__name__
after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
print("pandas_parsed:", seen)
print("outcome:", outcome)
print(f"peak_rss_growth_mb: {after - before}  (swapped file {FIELD // 1_000_000} MB; limit 1000 B)")
path.unlink()
