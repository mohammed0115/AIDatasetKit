"""Unified deterministic benchmark suite across analytical domains (G11-W1)."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.benchmark.harness import (
    BenchmarkCaseResult,
    BenchmarkEnvironment,
    BenchmarkReport,
    measure_callable,
    stable_digest,
)
from aidatasetkit.core.exceptions import LibraryResourceLimitError
from aidatasetkit.core.resource import is_resource_limit_error

__all__ = ["run_suite", "SEED", "ROW_SIZES"]

SEED = 20261202
ROW_SIZES = (1_000, 10_000, 100_000, 1_000_000)
REPORT_SCHEMA = "aidatasetkit.benchmark.report.v1"


def _mixed_frame(rows: int, cols: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    half = cols // 2
    data: dict[str, Any] = {
        f"n{i}": rng.normal(0, 1, rows) for i in range(half)
    }
    data |= {
        f"c{i}": rng.choice(["alpha", "beta", "gamma", "delta"], rows)
        for i in range(cols - half)
    }
    data["y"] = rng.integers(0, 2, rows)
    data["id"] = np.arange(rows)
    return pd.DataFrame(data)


def _series_digest(frame_or_obj: Any) -> str:
    if hasattr(frame_or_obj, "to_dict") and callable(frame_or_obj.to_dict):
        return stable_digest(frame_or_obj.to_dict())
    if isinstance(frame_or_obj, pd.DataFrame):
        return stable_digest(
            {
                "shape": list(frame_or_obj.shape),
                "columns": list(map(str, frame_or_obj.columns)),
                "head": frame_or_obj.head(3).to_dict(orient="list"),
            }
        )
    return stable_digest(repr(type(frame_or_obj)))


def run_suite(
    *,
    sizes: tuple[int, ...] = (1_000, 10_000, 100_000),
    repeats: int = 3,
    include_1m: bool = False,
    smoke: bool = False,
) -> BenchmarkReport:
    """Run controlled workloads. ``smoke=True`` keeps CI-safe short cases only."""
    from aidatasetkit.contracts import discover_relationships
    from aidatasetkit.contracts.discovery import DiscoveryLimits
    from aidatasetkit.core.exceptions import LibraryResourceLimitError as LimitError
    from aidatasetkit.evidence import AuditBuilder, build_analytical_context
    from aidatasetkit.ingestion import load_table
    from aidatasetkit.ingestion.types import IngestionLimits
    from aidatasetkit.profiling import DataProfiler
    from aidatasetkit.profiling.quality import DataQualityInspector
    from aidatasetkit.transform import (
        apply_join,
        apply_transform,
        join_tables_operation,
        normalize_text_operation,
        select_columns_operation,
    )
    from aidatasetkit.transform.types import TransformLimits
    from aidatasetkit.trends import backtest_forecast
    from aidatasetkit.trends.types import TemporalLimits

    selected = (1_000, 10_000) if smoke else sizes
    if include_1m and 1_000_000 not in selected:
        selected = tuple(selected) + (1_000_000,)

    cases: list[BenchmarkCaseResult] = []
    refuse = (LibraryResourceLimitError, LimitError)

    for rows in selected:
        # Cap 1M columns/work to stay bounded.
        cols = 8 if rows >= 1_000_000 else 12
        frame = _mixed_frame(rows, cols=cols)

        cases.append(
            measure_callable(
                f"profile_{rows}",
                lambda f=frame: DataProfiler().profile(f),
                digest_fn=_series_digest,
                repeats=repeats,
                seed=SEED,
                rows=rows,
                columns=frame.shape[1],
                parameters={"operation": "DataProfiler.profile"},
            )
        )

        cases.append(
            measure_callable(
                f"quality_{rows}",
                lambda f=frame: DataQualityInspector().inspect(f, target="y"),
                digest_fn=_series_digest,
                repeats=repeats,
                seed=SEED,
                rows=rows,
                columns=frame.shape[1],
                parameters={"operation": "DataQualityInspector.inspect"},
            )
        )

        cases.append(
            measure_callable(
                f"normalize_text_{rows}",
                lambda f=frame: apply_transform(
                    f, normalize_text_operation(["c0"], case="lower")
                ),
                digest_fn=_series_digest,
                repeats=repeats,
                seed=SEED,
                rows=rows,
                columns=frame.shape[1],
                parameters={"operation": "normalize_text"},
                refuse_types=refuse,
            )
        )

        cases.append(
            measure_callable(
                f"select_columns_{rows}",
                lambda f=frame: apply_transform(
                    f, select_columns_operation(["id", "y", "n0"])
                ),
                digest_fn=_series_digest,
                repeats=repeats,
                seed=SEED,
                rows=rows,
                columns=frame.shape[1],
                parameters={"operation": "select_columns"},
                refuse_types=refuse,
            )
        )

        # Ingestion via temporary CSV (skip 1M in smoke; allow when include_1m).
        if rows <= 100_000 or include_1m:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / f"bench_{rows}.csv"
                frame.to_csv(path, index=False)

                def _load(p=path):
                    return load_table(p)

                cases.append(
                    measure_callable(
                        f"ingest_csv_{rows}",
                        _load,
                        digest_fn=lambda t: stable_digest(
                            {
                                "rows": int(len(t.frame)),
                                "cols": int(t.frame.shape[1]),
                                "kind": type(t).__name__,
                            }
                        ),
                        repeats=max(1, repeats - 1),
                        seed=SEED,
                        rows=rows,
                        columns=frame.shape[1],
                        parameters={"operation": "load_table", "format": "csv"},
                        refuse_types=refuse,
                    )
                )

                # Resource refusal probe (tiny byte budget).
                cases.append(
                    measure_callable(
                        f"ingest_refuse_{rows}",
                        lambda p=path: load_table(
                            p, limits=IngestionLimits(max_source_bytes=64)
                        ),
                        repeats=1,
                        seed=SEED,
                        rows=rows,
                        parameters={"operation": "load_table", "expect": "refused"},
                        refuse_types=refuse,
                    )
                )

        # Report / context — use small profile artifact path for larger frames.
        if rows <= 10_000 or smoke:
            profile = DataProfiler().profile(frame)
            cases.append(
                measure_callable(
                    f"audit_build_{rows}",
                    lambda f=frame, p=profile: AuditBuilder(redact_values=True).build(
                        f, profile=p
                    ),
                    digest_fn=_series_digest,
                    repeats=repeats,
                    seed=SEED,
                    rows=rows,
                    columns=frame.shape[1],
                    parameters={"operation": "AuditBuilder.build"},
                )
            )
            artifact = AuditBuilder(redact_values=True).build(frame, profile=profile)
            cases.append(
                measure_callable(
                    f"context_build_{rows}",
                    lambda a=artifact: build_analytical_context(audit=a.to_dict()),
                    digest_fn=_series_digest,
                    repeats=repeats,
                    seed=SEED,
                    rows=rows,
                    parameters={"operation": "build_analytical_context"},
                    refuse_types=refuse,
                )
            )

        # Forecasting / backtesting — bounded histories only.
        if rows <= 5_000:
            hist = pd.DataFrame(
                {
                    "t": pd.date_range("2020-01-01", periods=rows, freq="D"),
                    "v": np.random.default_rng(SEED).normal(0, 1, rows),
                }
            )
            cases.append(
                measure_callable(
                    f"backtest_naive_{rows}",
                    lambda h=hist: backtest_forecast(
                        h,
                        value_column="v",
                        order_by="t",
                        method="naive",
                        horizon=1,
                        frequency="day",
                        step=max(1, rows // 50),
                        limits=TemporalLimits(
                            max_backtest_origins=min(200, max(10, rows // 20)),
                            max_backtest_evaluations=min(200, max(10, rows // 20)),
                        ),
                    ),
                    digest_fn=_series_digest,
                    repeats=repeats,
                    seed=SEED,
                    rows=rows,
                    parameters={
                        "operation": "backtest_forecast",
                        "method": "naive",
                        "bounded": True,
                    },
                    refuse_types=refuse,
                )
            )

        # Discovery / joins — bounded pairs; never uncontrolled Cartesian.
        if rows <= 10_000:
            left = frame[["id", "y", "n0"]].copy()
            right = frame[["id", "c0"]].iloc[::2].copy()
            cases.append(
                measure_callable(
                    f"discover_{rows}",
                    lambda l=left, r=right: discover_relationships(
                        {"left": l, "right": r},
                        limits=DiscoveryLimits(
                            max_candidate_columns=10,
                            max_candidate_relationships=20,
                            max_composite_combinations=5,
                        ),
                    ),
                    digest_fn=_series_digest,
                    repeats=repeats,
                    seed=SEED,
                    rows=rows,
                    parameters={"operation": "discover_relationships", "bounded": True},
                    refuse_types=refuse,
                )
            )
            cases.append(
                measure_callable(
                    f"join_inner_{rows}",
                    lambda l=left, r=right: apply_join(
                        l,
                        r,
                        join_tables_operation(
                            left_on=["id"], right_on=["id"], how="inner"
                        ),
                        limits=TransformLimits(max_rows=max(rows, 1), max_cells=rows * 20),
                    ),
                    digest_fn=_series_digest,
                    repeats=repeats,
                    seed=SEED,
                    rows=rows,
                    parameters={"operation": "apply_join", "how": "inner"},
                    refuse_types=refuse,
                )
            )

    # Classify refusals that used wrong exception base.
    for case in cases:
        if case.status == "failed" and case.error_type and "Limit" in case.error_type:
            if is_resource_limit_error(
                type(case.error_type, (LibraryResourceLimitError,), {})()
            ):
                pass

    env = BenchmarkEnvironment.capture()
    return BenchmarkReport(
        schema_version=REPORT_SCHEMA,
        environment=env,
        cases=cases,
        limitations=(
            "No SLA invented; figures are local measurements only.",
            "1M cases are opt-in via include_1m and remain bounded in columns/work.",
            "Forecast/discovery/join cases use workload-specific raised-or-capped limits.",
            "RSS excludes child processes; tracemalloc ≠ total memory.",
            "Existing scripts/benchmark_profiling.py and benchmark_ingestion.py remain valid probes.",
        ),
    )
