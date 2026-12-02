"""Bounded old/new single-call backtest timings for CTO-030/031.

Measures ``backtest_forecast`` only. Old code is loaded from a file extracted
from certified main; new code is the importable package. Calls that exceed the
budget are hard-interrupted via a worker process and recorded as censored —
never assigned an invented duration.

    PYTHONPATH=<candidate> python scripts/g11_backtest_before_after.py \\
        --old-forecast PATH --out docs/evidence/artifacts/g11_backtest_before_after.json
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import multiprocessing as mp
import statistics
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from aidatasetkit.benchmark.harness import BenchmarkEnvironment, current_rss_bytes, peak_rss_bytes
from aidatasetkit.trends.types import TemporalLimits

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "docs" / "evidence" / "artifacts" / "g11_backtest_before_after.json"
SEED = 20261202
REPEATS = 3
OLD_BUDGET_SECONDS = 60.0
NEW_BUDGET_SECONDS = 60.0
# Bounded: same origin count for old and new so the comparison is fair.
LIMITS = TemporalLimits(max_backtest_origins=50, max_backtest_evaluations=400)
# min_train chosen so each case has ~40 origins (comparable old/new work).
WORKLOADS = (
    {"name": "naive_daily_400", "n": 400, "method": "naive", "horizon": 3, "step": 5, "min_train": 200, "pandas_freq": "D", "frequency": "day"},
    {"name": "seasonal_weekly_260", "n": 260, "method": "seasonal_naive", "horizon": 4, "step": 4, "min_train": 120, "pandas_freq": "W-MON", "frequency": "week", "seasonal_period": 12},
    {"name": "naive_daily_2000", "n": 2000, "method": "naive", "horizon": 3, "step": 10, "min_train": 1600, "pandas_freq": "D", "frequency": "day"},
)


def _load_old(path: Path):
    spec = importlib.util.spec_from_file_location("old_forecast_cto031", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load old forecast from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["old_forecast_cto031"] = module
    spec.loader.exec_module(module)
    return module


def _frame(n: int, pandas_freq: str) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    values = rng.normal(100.0, 5.0, n)
    stamps = pd.date_range("2020-01-01", periods=n, freq=pandas_freq)
    return pd.DataFrame({"t": stamps, "v": values})


def _kwargs(workload: dict) -> dict:
    kwargs = {
        "value_column": "v",
        "order_by": "t",
        "method": workload["method"],
        "horizon": workload["horizon"],
        "step": workload["step"],
        "frequency": workload["frequency"],
        "missing_target": "drop",
        "limits": LIMITS,
    }
    if "seasonal_period" in workload:
        kwargs["seasonal_period"] = workload["seasonal_period"]
    if "min_train" in workload:
        kwargs["min_train"] = workload["min_train"]
    return kwargs


def _worker(kind: str, old_path: str, workload: dict, frame_dict: dict, conn) -> None:
    """Child process: run one backtest and return elapsed + digest or error."""
    try:
        frame = pd.DataFrame(frame_dict)
        if kind == "old":
            module = _load_old(Path(old_path))
        else:
            module = importlib.import_module("aidatasetkit.trends.forecast")
        t0 = time.perf_counter()
        result = module.backtest_forecast(frame, **_kwargs(workload))
        elapsed = time.perf_counter() - t0
        digest = str(sorted(result.to_dict().items()))
        conn.send({"status": "ok", "elapsed": elapsed, "digest": digest, "rss_peak": peak_rss_bytes()})
    except Exception as exc:  # noqa: BLE001
        conn.send(
            {
                "status": "error",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "traceback": traceback.format_exc(limit=5),
            }
        )
    finally:
        conn.close()


def _timed_call(kind: str, old_path: Path, workload: dict, frame: pd.DataFrame, budget: float) -> dict:
    parent, child = mp.Pipe(duplex=False)
    proc = mp.Process(
        target=_worker,
        args=(kind, str(old_path), workload, frame.to_dict(orient="list"), child),
    )
    proc.start()
    child.close()
    proc.join(budget)
    if proc.is_alive():
        proc.terminate()
        proc.join(5)
        if proc.is_alive():
            proc.kill()
            proc.join(5)
        return {
            "status": "censored",
            "censor_reason": f"hard timeout after {budget}s",
            "budget_seconds": budget,
        }
    if parent.poll(1):
        payload = parent.recv()
        parent.close()
        payload["budget_seconds"] = budget
        return payload
    parent.close()
    return {
        "status": "error",
        "error_type": "WorkerExit",
        "error_message": f"worker exited {proc.exitcode} without a result",
        "budget_seconds": budget,
    }


def _measure(kind: str, old_path: Path, frame: pd.DataFrame, workload: dict, budget: float) -> dict:
    warm: list[float] = []
    digests: list[str] = []
    rss_peaks: list[int | None] = []
    print(f"  {kind} {workload['name']} warm-up...", flush=True)
    first = _timed_call(kind, old_path, workload, frame, budget)
    if first.get("status") != "ok":
        first["label"] = kind
        first["warm_seconds"] = []
        return first
    digests.append(first["digest"])
    for i in range(REPEATS):
        print(f"  {kind} {workload['name']} rep {i+1}/{REPEATS}...", flush=True)
        baseline = current_rss_bytes()
        result = _timed_call(kind, old_path, workload, frame, budget)
        if result.get("status") == "censored":
            result["label"] = kind
            result["warm_seconds"] = warm
            result["median_seconds"] = statistics.median(warm) if warm else None
            return result
        if result.get("status") != "ok":
            result["label"] = kind
            result["warm_seconds"] = warm
            return result
        warm.append(result["elapsed"])
        digests.append(result["digest"])
        peak = result.get("rss_peak")
        rss_peaks.append(None if peak is None or baseline is None else max(0, int(peak) - int(baseline)))
    return {
        "label": kind,
        "status": "ok",
        "budget_seconds": budget,
        "warm_seconds": warm,
        "median_seconds": statistics.median(warm),
        "min_seconds": min(warm),
        "max_seconds": max(warm),
        "rss_incremental_peaks_bytes": rss_peaks,
        "rss_peak_bytes_process": peak_rss_bytes(),
        "digest_stable": len(set(digests)) <= 1,
        "digest_count": len(set(digests)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--old-forecast", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--old-budget", type=float, default=OLD_BUDGET_SECONDS)
    parser.add_argument("--new-budget", type=float, default=NEW_BUDGET_SECONDS)
    args = parser.parse_args(argv)

    # Import once in parent so PYTHONPATH/cwd issues surface early.
    new = importlib.import_module("aidatasetkit.trends.forecast")
    env = BenchmarkEnvironment.capture()
    cases = []
    for workload in WORKLOADS:
        print(f"workload {workload['name']}", flush=True)
        frame = _frame(workload["n"], workload["pandas_freq"])
        before = _measure("before", args.old_forecast.resolve(), frame, workload, args.old_budget)
        after = _measure("after", args.old_forecast.resolve(), frame, workload, args.new_budget)
        speedup = None
        if (
            before.get("status") == "ok"
            and after.get("status") == "ok"
            and before.get("median_seconds")
            and after.get("median_seconds")
            and after["median_seconds"] > 0
        ):
            speedup = before["median_seconds"] / after["median_seconds"]
        cases.append(
            {
                "workload": {k: v for k, v in workload.items()},
                "limits": {"max_backtest_origins": LIMITS.max_backtest_origins, "max_backtest_evaluations": LIMITS.max_backtest_evaluations},
                "before": before,
                "after": after,
                "speedup_median": speedup,
                "new_module": str(Path(new.__file__).resolve()),
            }
        )

    report = {
        "schema_version": "g11.backtest_before_after.2",
        "environment": env.to_dict(),
        "old_forecast_path": str(args.old_forecast.resolve()),
        "repeats": REPEATS,
        "cases": cases,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(args.out),
                "cases": [
                    {
                        "name": c["workload"]["name"],
                        "before": c["before"].get("status"),
                        "after": c["after"].get("status"),
                        "speedup": c["speedup_median"],
                        "before_median": c["before"].get("median_seconds"),
                        "after_median": c["after"].get("median_seconds"),
                        "censor": c["before"].get("censor_reason") or c["after"].get("censor_reason"),
                    }
                    for c in cases
                ],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
