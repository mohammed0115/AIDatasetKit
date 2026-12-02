"""CTO-030 targeted evidence: 1M, RSS, multi-rep, chunking memory, Scenario M.

    python scripts/g11_cto030_evidence.py

Writes machine-readable JSON under docs/evidence/artifacts/.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from aidatasetkit.benchmark.harness import (
    BenchmarkEnvironment,
    current_rss_bytes,
    measure_callable,
    peak_rss_bytes,
    stable_digest,
)
from aidatasetkit.contracts import discover_relationships
from aidatasetkit.contracts.discovery import DiscoveryLimits
from aidatasetkit.core.exceptions import LibraryResourceLimitError
from aidatasetkit.evidence import AuditBuilder, build_analytical_context
from aidatasetkit.facade import AIDataFacade
from aidatasetkit.ingestion import load_table
from aidatasetkit.ingestion.types import IngestionLimits
from aidatasetkit.profiling import DataProfiler
from aidatasetkit.profiling.quality import DataQualityInspector
from aidatasetkit.transform import (
    apply_transform,
    apply_transform_chunked,
    normalize_text_operation,
    select_columns_operation,
)
from aidatasetkit.transform.join import apply_join, join_tables_operation
from aidatasetkit.transform.types import TransformLimits
from aidatasetkit.trends import backtest_forecast
from aidatasetkit.trends.types import TemporalLimits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "evidence" / "artifacts"
SEED = 20261202
REPEATS = 3


def _frame(rows: int, cols: int = 9) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    half = max(1, cols // 2)
    data = {f"n{i}": rng.normal(0, 1, rows) for i in range(half)}
    data |= {
        f"c{i}": rng.choice(["alpha", "beta", "gamma", "delta"], rows)
        for i in range(cols - half - 2)
    }
    data["y"] = rng.integers(0, 2, rows)
    data["id"] = np.arange(rows)
    return pd.DataFrame(data)


def _digest_frame(obj) -> str:
    if hasattr(obj, "frame") and hasattr(obj.frame, "shape"):
        frame = obj.frame
        return stable_digest({"shape": list(frame.shape), "cols": list(map(str, frame.columns))})
    if hasattr(obj, "to_dict"):
        return stable_digest(obj.to_dict())
    if isinstance(obj, pd.DataFrame):
        return stable_digest({"shape": list(obj.shape), "head": obj.head(2).to_dict(orient="list")})
    if hasattr(obj, "output") or hasattr(obj, "frame"):
        frame = getattr(obj, "frame", None)
        if frame is not None:
            return stable_digest({"shape": list(frame.shape)})
    return stable_digest(type(obj).__name__)


def run_large_1m() -> dict:
    rows = 1_000_000
    frame = _frame(rows, cols=9)
    cases = []
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "bench_1m.csv"
        frame.to_csv(path, index=False)
        source_bytes = path.stat().st_size
        cases.append(
            measure_callable(
                "ingest_csv_1m_default_limits",
                lambda: load_table(path),
                repeats=1,
                seed=SEED,
                rows=rows,
                columns=frame.shape[1],
                parameters={
                    "source_bytes": source_bytes,
                    "limits": "default",
                    "expect": "refused_or_success",
                },
                refuse_types=(LibraryResourceLimitError,),
                digest_fn=_digest_frame,
            ).to_dict()
        )
        cases.append(
            measure_callable(
                "ingest_csv_1m_raised_bytes",
                lambda: load_table(
                    path,
                    limits=IngestionLimits(
                        max_source_bytes=max(source_bytes + 1024, 256 * 1024 * 1024),
                        max_cells=20_000_000,
                        max_rows=1_000_000,
                    ),
                ),
                repeats=REPEATS,
                seed=SEED,
                rows=rows,
                columns=frame.shape[1],
                parameters={"source_bytes": source_bytes, "limits": "raised_bytes_cells"},
                refuse_types=(LibraryResourceLimitError,),
                digest_fn=_digest_frame,
            ).to_dict()
        )

    cases.append(
        measure_callable(
            "select_columns_1m",
            lambda: apply_transform(frame, select_columns_operation(["id", "y", "n0"])),
            repeats=REPEATS,
            seed=SEED,
            rows=rows,
            columns=frame.shape[1],
            parameters={"operation": "select_columns"},
            refuse_types=(LibraryResourceLimitError,),
            digest_fn=_digest_frame,
        ).to_dict()
    )
    cases.append(
        measure_callable(
            "normalize_text_chunked_1m",
            lambda: apply_transform_chunked(
                frame,
                normalize_text_operation(["c0"], case="lower"),
                chunk_rows=50_000,
            ),
            repeats=REPEATS,
            seed=SEED,
            rows=rows,
            columns=frame.shape[1],
            parameters={"operation": "normalize_text", "chunk_rows": 50_000},
            refuse_types=(LibraryResourceLimitError,),
            digest_fn=_digest_frame,
        ).to_dict()
    )
    # Profiling at 1M is optional/heavy; one attempt with recording.
    cases.append(
        measure_callable(
            "profile_1m",
            lambda: DataProfiler().profile(frame[["n0", "c0", "y"]]),
            repeats=1,
            seed=SEED,
            rows=rows,
            columns=3,
            parameters={"operation": "DataProfiler.profile", "subset_cols": 3},
            refuse_types=(LibraryResourceLimitError,),
            digest_fn=_digest_frame,
            trace_python_allocations=False,
        ).to_dict()
    )
    return {
        "schema": "g11.cto030.large_1m.v1",
        "environment": BenchmarkEnvironment.capture().to_dict(),
        "rss_probe": {
            "current_rss_bytes": current_rss_bytes(),
            "peak_rss_bytes": peak_rss_bytes(),
            "method": "Windows GetProcessMemoryInfo WorkingSetSize/PeakWorkingSetSize; Linux /proc/self/statm + ru_maxrss",
        },
        "cases": cases,
    }


def run_multirep_100k() -> dict:
    rows = 100_000
    frame = _frame(rows, cols=14)
    cases = []
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "bench_100k.csv"
        frame.to_csv(path, index=False)
        cases.append(
            measure_callable(
                "ingest_csv_100k",
                lambda: load_table(path),
                repeats=REPEATS,
                seed=SEED,
                rows=rows,
                columns=14,
                digest_fn=_digest_frame,
                refuse_types=(LibraryResourceLimitError,),
            ).to_dict()
        )
    for name, fn in (
        ("profile_100k", lambda: DataProfiler().profile(frame)),
        ("quality_100k", lambda: DataQualityInspector().inspect(frame, target="y")),
        (
            "normalize_text_100k",
            lambda: apply_transform(frame, normalize_text_operation(["c0"], case="lower")),
        ),
        (
            "select_columns_100k",
            lambda: apply_transform(frame, select_columns_operation(["id", "y", "n0"])),
        ),
    ):
        cases.append(
            measure_callable(
                name,
                fn,
                repeats=REPEATS,
                seed=SEED,
                rows=rows,
                columns=14,
                digest_fn=_digest_frame,
                refuse_types=(LibraryResourceLimitError,),
            ).to_dict()
        )
    hist = pd.DataFrame(
        {
            "t": pd.date_range("2020-01-01", periods=1000, freq="D"),
            "v": np.random.default_rng(SEED).normal(0, 1, 1000),
        }
    )
    cases.append(
        measure_callable(
            "backtest_naive_1k_bounded",
            lambda: backtest_forecast(
                hist,
                value_column="v",
                order_by="t",
                method="naive",
                horizon=1,
                frequency="day",
                step=20,
                limits=TemporalLimits(max_backtest_origins=50, max_backtest_evaluations=50),
            ),
            repeats=REPEATS,
            seed=SEED,
            rows=1000,
            columns=2,
            digest_fn=_digest_frame,
            refuse_types=(LibraryResourceLimitError,),
        ).to_dict()
    )
    return {
        "schema": "g11.cto030.multirep_100k.v1",
        "environment": BenchmarkEnvironment.capture().to_dict(),
        "repetitions": REPEATS,
        "cases": cases,
    }


def run_chunking_memory() -> dict:
    rows = 200_000
    frame = _frame(rows, cols=8)
    op = normalize_text_operation(["c0"], case="lower", strip=True)

    def full():
        return apply_transform(frame, op)

    def chunked():
        return apply_transform_chunked(frame, op, chunk_rows=20_000)

    full_m = measure_callable("normalize_full", full, repeats=REPEATS, seed=SEED, rows=rows, digest_fn=_digest_frame)
    chunk_m = measure_callable(
        "normalize_chunked", chunked, repeats=REPEATS, seed=SEED, rows=rows, digest_fn=_digest_frame
    )
    full_out = full().frame.reset_index(drop=True)
    chunk_out = chunked().frame.reset_index(drop=True)
    equivalent = full_out.equals(chunk_out)
    return {
        "schema": "g11.cto030.chunking_memory.v1",
        "environment": BenchmarkEnvironment.capture().to_dict(),
        "equivalence": equivalent,
        "full": full_m.to_dict(),
        "chunked": chunk_m.to_dict(),
        "memory_benefit": {
            "full_rss_peak_bytes": full_m.rss_peak_bytes,
            "chunked_rss_peak_bytes": chunk_m.rss_peak_bytes,
            "full_tracemalloc_peak_bytes": full_m.tracemalloc_peak_bytes,
            "chunked_tracemalloc_peak_bytes": chunk_m.tracemalloc_peak_bytes,
            "note": "Chunking bounds temporaries on an already-materialized frame; not out-of-core.",
        },
    }


def run_scenario_m() -> dict:
    rng = np.random.default_rng(SEED)
    n = 5_000
    left = pd.DataFrame(
        {
            "id": np.arange(n),
            "city": rng.choice(["Khartoum", "Jeddah", "Oslo"], n),
            "amount": rng.normal(100, 20, n),
            "y": rng.integers(0, 2, n),
            "day": pd.date_range("2021-01-01", periods=n, freq="h"),
        }
    )
    right = pd.DataFrame(
        {
            "id": np.arange(0, n, 2),
            "segment": rng.choice(["A", "B"], n // 2),
        }
    )
    rss0 = current_rss_bytes()
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "biz.csv"
        left.to_csv(path, index=False)
        loaded = load_table(path)
        frame = loaded.frame
    facade = AIDataFacade(target="y", task="classification")
    facade.load(frame)
    profile = facade.profile()
    quality = facade.check_quality()
    facade.transform(frame, select_columns_operation(["id", "city", "amount", "y"]))
    stats = facade.statistics()
    # trends — daily calendar (the journey frame uses hourly stamps for volume only)
    hist = pd.DataFrame(
        {
            "t": pd.date_range("2021-01-01", periods=800, freq="D"),
            "v": frame["amount"].iloc[:800].to_numpy(),
        }
    )
    bt = backtest_forecast(
        hist,
        value_column="v",
        order_by="t",
        method="naive",
        horizon=1,
        frequency="day",
        step=40,
        limits=TemporalLimits(max_backtest_origins=20, max_backtest_evaluations=20),
    )
    discover_relationships(
        {"facts": left[["id", "amount"]], "dims": right},
        limits=DiscoveryLimits(max_candidate_columns=8, max_candidate_relationships=10),
    )
    apply_join(
        left[["id", "amount", "y"]],
        right,
        join_tables_operation(left_on=["id"], right_on=["id"], how="inner"),
        limits=TransformLimits(max_rows=n, max_cells=n * 20),
    )
    artifact = AuditBuilder(redact_values=True).build(frame, profile=profile)
    context = build_analytical_context(audit=artifact.to_dict(), statistics={"n": n})
    records = facade.operation_records()
    run = facade.run_record()
    elapsed = time.perf_counter() - t0
    rss1 = current_rss_bytes()
    return {
        "schema": "g11.cto030.scenario_m.v1",
        "environment": BenchmarkEnvironment.capture().to_dict(),
        "wall_clock_seconds": elapsed,
        "rss_start_bytes": rss0,
        "rss_end_bytes": rss1,
        "rss_delta_bytes": None if rss0 is None or rss1 is None else rss1 - rss0,
        "profile_rows": int(profile.row_count),
        "quality_issues": int(len(getattr(quality, "issues", ()) or ())),
        "stats_columns": len(stats),
        "backtest_origins": getattr(bt, "origin_count", None) or getattr(bt, "n_origins", None),
        "context_schema": getattr(context, "schema_version", None),
        "run_record_schema": run.to_dict().get("schema_version"),
        "operation_record_count": len(records),
        "privacy_redacted": True,
        "digest": stable_digest(
            {
                "rows": n,
                "ops": [getattr(r, "operation", None) for r in records],
                "context": context.schema_version,
            }
        ),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "g11_cto030_multirep_100k.json": run_multirep_100k,
        "g11_cto030_chunking_memory.json": run_chunking_memory,
        "g11_cto030_scenario_m.json": run_scenario_m,
        "g11_cto030_large_1m.json": run_large_1m,
    }
    summary = {"environment": BenchmarkEnvironment.capture().to_dict(), "artifacts": {}}
    for name, fn in artifacts.items():
        print(f"running {name}...")
        payload = fn()
        path = OUT / name
        path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=repr) + "\n", encoding="utf-8")
        summary["artifacts"][name] = {
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "cases": len(payload.get("cases", [])) if "cases" in payload else 1,
        }
        print(f"  wrote {path}")
    (OUT / "g11_cto030_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("done", OUT / "g11_cto030_summary.json")


if __name__ == "__main__":
    main()
