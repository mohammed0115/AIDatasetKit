"""Deterministic workloads for the G11 benchmark suite.

Every case is built from ``(rows, seed)`` alone, so two runs with the same seed
measure the same input. Inputs are synthetic; no customer data is used.

Sizes are 1k / 10k / 100k / 1M rows. A case runs only the sizes that are safe
for it and records the others as ``unsupported`` with the reason, rather than
running an unbounded workload to reach a nominal row count:

* Forecasting uses a daily history whose length is the size. A 1M-day history
  ends after pandas' last representable timestamp (2262), so 1M is recorded as
  unsupported. Backtests are bounded to at most 200 origins.
* Discovery and joins use a fact table of ``rows`` rows and a dimension of
  ``rows // 10`` rows (many-to-one), within the library's default limits.
* At 1M rows a frame has 9 columns (9M cells), inside the default 10M-cell
  transform and temporal budgets. Ingestion of 1M rows exceeds the default
  64 MiB source budget: the default refusal is recorded, and a separate case
  measures the read with the byte and cell budgets raised explicitly.

Refusal probes check that oversized input is refused before it is
materialised: their memory growth is recorded next to the refusal time.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.benchmark.harness import UnsupportedWorkload
from aidatasetkit.core.exceptions import LibraryResourceLimitError

__all__ = [
    "CASES",
    "CaseSpec",
    "ROW_SIZES",
    "SEED",
    "SMOKE_SIZES",
    "Workload",
    "case_by_name",
    "digest_result",
    "make_frame",
]

SEED = 20261202
ROW_SIZES = (1_000, 10_000, 100_000, 1_000_000)
SMOKE_SIZES = (1_000, 10_000)
REFUSALS: tuple[type[BaseException], ...] = (LibraryResourceLimitError,)
# Keys that describe the moment or the process rather than the data, so they
# are left out of result digests. ``memory_usage_bytes`` is
# ``DataFrame.memory_usage(deep=True)``: pandas caches derived data on a string
# column the first time it is used, so the second profile of the same frame
# reports a larger footprint (62,395 -> 66,017 bytes on the 1k standard text
# column) with identical content. Every other profile field is content.
_VOLATILE_KEYS = frozenset(
    {"created_at", "generated_at", "timestamp", "elapsed_seconds", "memory_usage_bytes"}
)
_TEXT_VALUES = np.array(
    ["  Alpha ", "beta", "GAMMA", "Straße", "ÄPFEL", "مرحبا", "ﬁle", "", "delta  ", "Ωmega"],
    dtype=object,
)
_CATEGORIES = np.array(["north", "south", "east", "west", "centre", "online", "export", "other"])


# ------------------------------------------------------------------------- inputs


def make_frame(rows: int, seed: int = SEED) -> pd.DataFrame:
    """The standard 9-column frame: numeric, nullable, categorical, text, dates."""
    rng = np.random.default_rng(seed)
    n2 = rng.normal(10.0, 3.0, rows)
    n2[rng.random(rows) < 0.03] = np.nan
    text = _TEXT_VALUES[rng.integers(0, len(_TEXT_VALUES), rows)].copy()
    text[rng.random(rows) < 0.02] = None
    dates = pd.Series(pd.Timestamp("2015-01-01") + pd.to_timedelta(rng.integers(0, 3650, rows), "D"))
    dates = dates.mask(rng.random(rows) < 0.01)
    return pd.DataFrame(
        {
            "id": np.arange(rows, dtype=np.int64),
            "y": rng.integers(0, 2, rows),
            "n0": rng.normal(0.0, 1.0, rows),
            "n1": rng.gamma(2.0, 50.0, rows),
            "n2": n2,
            "c0": _CATEGORIES[rng.integers(0, len(_CATEGORIES), rows)].astype(object),
            "c1": pd.Series(rng.integers(0, max(rows // 10, 1), rows)).map("k{:07d}".format),
            "t0": text,
            "d0": dates,
        }
    )


def make_orders_customers(rows: int, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A fact table (``rows``) and a dimension (``rows // 10``); ~1% orphans."""
    rng = np.random.default_rng(seed)
    customers_n = max(rows // 10, 1)
    customers = pd.DataFrame(
        {
            "customer_id": np.arange(customers_n, dtype=np.int64),
            "region": _CATEGORIES[rng.integers(0, len(_CATEGORIES), customers_n)].astype(object),
            "tier": rng.integers(1, 4, customers_n),
        }
    )
    key = rng.integers(0, customers_n, rows).astype(np.int64)
    orphan = rng.random(rows) < 0.01
    key[orphan] = customers_n + rng.integers(0, 1000, int(orphan.sum()))
    orders = pd.DataFrame(
        {
            "order_id": np.arange(rows, dtype=np.int64),
            "customer_id": key,
            "amount": rng.gamma(2.0, 40.0, rows).round(2),
            "quantity": rng.integers(1, 10, rows),
        }
    )
    return orders, customers


def make_daily_history(rows: int, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    day = np.arange(rows)
    weekly = 5.0 * np.sin(2 * np.pi * day / 7)
    values = 100.0 + 0.01 * day + weekly + rng.normal(0.0, 2.0, rows)
    return pd.DataFrame(
        {"t": pd.date_range("1990-01-01", periods=rows, freq="D"), "v": values}
    )


def input_schema(frames: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
    """Dtypes, null counts and cardinality of each input column (not timed)."""
    out: dict[str, Any] = {}
    for name, frame in frames.items():
        out[name] = {
            "rows": int(len(frame)),
            "columns": {
                str(column): {
                    "dtype": str(frame[column].dtype),
                    "nulls": int(frame[column].isna().sum()),
                    "distinct": int(frame[column].nunique(dropna=True)),
                }
                for column in frame.columns
            },
        }
    return out


# ------------------------------------------------------------------------ digests


def _strip(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _strip(v) for k, v in value.items() if str(k) not in _VOLATILE_KEYS}
    if isinstance(value, (list, tuple)):
        return [_strip(v) for v in value]
    return value


def _frame_digest(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps([str(c) for c in frame.columns]).encode())
    digest.update(json.dumps([str(t) for t in frame.dtypes]).encode())
    digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return digest.hexdigest()[:16]


def digest_result(result: Any) -> str:
    """Content digest of an analytical result; volatile timestamps excluded."""
    if isinstance(result, pd.DataFrame):
        return _frame_digest(result)
    if isinstance(result, pd.Series):
        return _frame_digest(result.to_frame(name=str(result.name)))
    if isinstance(result, np.ndarray):
        return hashlib.sha256(np.ascontiguousarray(result).tobytes()).hexdigest()[:16]
    parts: list[str] = []
    frame = getattr(result, "frame", None)
    if isinstance(frame, pd.DataFrame):
        parts.append(_frame_digest(frame))
    to_dict = getattr(result, "to_dict", None)
    if callable(to_dict):
        payload: Any = to_dict()
    elif is_dataclass(result) and not isinstance(result, type):
        payload = {
            k: v for k, v in asdict(result).items() if not isinstance(v, (pd.DataFrame, pd.Series))
        }
    elif isinstance(result, (tuple, list)):
        return hashlib.sha256(
            "|".join(digest_result(item) for item in result).encode()
        ).hexdigest()[:16]
    else:
        payload = result
    text = json.dumps(_strip(payload), sort_keys=True, default=repr)
    parts.append(hashlib.sha256(text.encode()).hexdigest()[:16])
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def _shape(result: Any) -> dict[str, Any]:
    frame = result if isinstance(result, pd.DataFrame) else getattr(result, "frame", None)
    if isinstance(frame, pd.DataFrame):
        return {"output_rows": int(len(frame)), "output_columns": int(frame.shape[1])}
    return {"output_type": type(result).__name__}


# ------------------------------------------------------------------------ registry


@dataclass(frozen=True)
class Workload:
    run: Callable[[], Any]
    rows: int
    columns: int
    parameters: Mapping[str, Any]
    inputs: Mapping[str, pd.DataFrame] = field(default_factory=dict)
    expected: str = "success"
    digest: Callable[[Any], str] = digest_result
    summary: Callable[[Any], Mapping[str, Any]] = _shape
    cleanup: Callable[[], None] | None = None


@dataclass(frozen=True)
class CaseSpec:
    name: str
    domain: str
    capability_ids: tuple[str, ...]
    sizes: tuple[int, ...]
    build: Callable[[int, int], Workload]
    description: str
    unsupported: Mapping[int, str] = field(default_factory=dict)

    def all_sizes(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.sizes) | set(self.unsupported)))


CASES: list[CaseSpec] = []


def _case(
    name: str,
    domain: str,
    ids: tuple[str, ...],
    description: str,
    sizes: tuple[int, ...] = ROW_SIZES,
    unsupported: Mapping[int, str] | None = None,
) -> Callable[[Callable[[int, int], Workload]], Callable[[int, int], Workload]]:
    def register(build: Callable[[int, int], Workload]) -> Callable[[int, int], Workload]:
        CASES.append(
            CaseSpec(name, domain, ids, sizes, build, description, dict(unsupported or {}))
        )
        return build

    return register


def case_by_name(name: str) -> CaseSpec:
    for spec in CASES:
        if spec.name == name:
            return spec
    raise KeyError(name)


def _require(module: str, attribute: str) -> Any:
    """Look up an API; a library version without it makes the case unsupported."""
    import importlib

    try:
        return getattr(importlib.import_module(module), attribute)
    except (ImportError, AttributeError) as error:
        raise UnsupportedWorkload(f"{module}.{attribute} is not available: {error}") from None


def _frame_workload(
    rows: int, seed: int, run: Callable[[pd.DataFrame], Any], **parameters: Any
) -> Workload:
    frame = make_frame(rows, seed)
    return Workload(
        run=lambda: run(frame),
        rows=rows,
        columns=int(frame.shape[1]),
        parameters=parameters,
        inputs={"frame": frame},
    )


# ---------------------------------------------------------------------- ingestion


def _csv_workload(rows: int, seed: int, *, raised: bool, expected: str) -> Workload:
    load_table = _require("aidatasetkit.ingestion", "load_table")
    limits_type = _require("aidatasetkit.ingestion", "IngestionLimits")
    frame = make_frame(rows, seed)
    folder = Path(tempfile.mkdtemp(prefix="aidk-bench-"))
    path = folder / f"frame_{rows}.csv"
    frame.to_csv(path, index=False)
    limits = (
        limits_type(max_source_bytes=512 * 1024 * 1024, max_cells=20_000_000)
        if raised
        else None
    )
    return Workload(
        run=lambda: load_table(path, limits=limits),
        rows=rows,
        columns=int(frame.shape[1]),
        parameters={
            "operation": "load_table",
            "format": "csv",
            "source_bytes": path.stat().st_size,
            "limits": "raised: max_source_bytes=512MiB, max_cells=20M" if raised else "default",
        },
        inputs={"frame": frame},
        expected=expected,
        cleanup=lambda: shutil.rmtree(folder, ignore_errors=True),
    )


@_case(
    "ingest_csv",
    "ingestion",
    ("G11-03",),
    "load_table on a CSV of the standard frame with default limits.",
    sizes=(1_000, 10_000, 100_000),
)
def _ingest_csv(rows: int, seed: int) -> Workload:
    return _csv_workload(rows, seed, raised=False, expected="success")


@_case(
    "ingest_csv_default_limits_refusal",
    "ingestion",
    ("G11-03", "G11-09"),
    "1M-row CSV under default limits: refused by the 64 MiB source budget.",
    sizes=(1_000_000,),
)
def _ingest_csv_refused(rows: int, seed: int) -> Workload:
    return _csv_workload(rows, seed, raised=False, expected="refused")


@_case(
    "ingest_csv_raised_limits",
    "ingestion",
    ("G11-03",),
    "1M-row CSV with byte and cell budgets raised explicitly for this case.",
    sizes=(1_000_000,),
)
def _ingest_csv_raised(rows: int, seed: int) -> Workload:
    return _csv_workload(rows, seed, raised=True, expected="success")


@_case(
    "ingest_csv_codes",
    "ingestion",
    ("G11-03", "G1-01"),
    "load_table on a CSV with a leading-zero account code, full-precision floats and "
    "missing-value marker text: the code-protection path (ADK-11). Compare with "
    "read_csv_reference at the same size.",
    sizes=(1_000, 10_000, 100_000),
)
def _ingest_csv_codes(rows: int, seed: int) -> Workload:
    load_table = _require("aidatasetkit.ingestion", "load_table")
    frame = make_frame(rows, seed)
    rng = np.random.default_rng(seed + 1)
    frame["account"] = pd.Series(rng.integers(0, 999_999, rows)).map("{:06d}".format)
    frame["ratio"] = rng.random(rows)
    frame["note"] = np.array(["", "NA", "ok", "None"], dtype=object)[rng.integers(0, 4, rows)]
    folder = Path(tempfile.mkdtemp(prefix="aidk-bench-"))
    path = folder / f"codes_{rows}.csv"
    frame.to_csv(path, index=False)
    return Workload(
        run=lambda: load_table(path),
        rows=rows,
        columns=int(frame.shape[1]),
        parameters={
            "operation": "load_table",
            "format": "csv",
            "source_bytes": path.stat().st_size,
            "limits": "default",
            "shape": "standard frame + account code, ratio, marker text",
        },
        inputs={"frame": frame},
        expected="success",
        cleanup=lambda: shutil.rmtree(folder, ignore_errors=True),
    )


@_case(
    "read_csv_reference",
    "ingestion",
    ("G11-03",),
    "pandas.read_csv on the same file: the reference for load_table's overhead.",
)
def _read_csv_reference(rows: int, seed: int) -> Workload:
    frame = make_frame(rows, seed)
    folder = Path(tempfile.mkdtemp(prefix="aidk-bench-"))
    path = folder / f"frame_{rows}.csv"
    frame.to_csv(path, index=False)
    return Workload(
        run=lambda: pd.read_csv(path),
        rows=rows,
        columns=int(frame.shape[1]),
        parameters={"operation": "pandas.read_csv", "source_bytes": path.stat().st_size},
        inputs={"frame": frame},
        cleanup=lambda: shutil.rmtree(folder, ignore_errors=True),
    )


# ------------------------------------------------- file profiling (G11-07 memory)


_RAISED_FILE_LIMITS = {"max_source_bytes": 512 * 1024 * 1024, "max_cells": 20_000_000}


def _csv_file(rows: int, seed: int) -> tuple[Path, Path, int, int]:
    """Write the standard frame as CSV and drop it, so no source frame stays resident."""
    frame = make_frame(rows, seed)
    folder = Path(tempfile.mkdtemp(prefix="aidk-bench-"))
    path = folder / f"frame_{rows}.csv"
    frame.to_csv(path, index=False)
    columns = int(frame.shape[1])
    del frame
    return folder, path, columns, path.stat().st_size


@_case(
    "profile_file_chunked",
    "profiling",
    ("G11-07",),
    "profile_delimited_chunks on the CSV, 100k-row chunks: bounded-memory file profile. "
    "Compare memory with profile_file_loaded at the same size.",
)
def _profile_file_chunked(rows: int, seed: int) -> Workload:
    chunked = _require("aidatasetkit.profiling", "profile_delimited_chunks")
    limits_type = _require("aidatasetkit.ingestion", "IngestionLimits")
    folder, path, columns, size = _csv_file(rows, seed)
    limits = limits_type(**_RAISED_FILE_LIMITS)
    return Workload(
        run=lambda: chunked(path, chunk_rows=100_000, limits=limits),
        rows=rows,
        columns=columns,
        parameters={
            "operation": "profile_delimited_chunks",
            "chunk_rows": 100_000,
            "source_bytes": size,
            "limits": "raised: max_source_bytes=512MiB, max_cells=20M",
        },
        cleanup=lambda: shutil.rmtree(folder, ignore_errors=True),
    )


@_case(
    "profile_file_loaded",
    "profiling",
    ("G11-07",),
    "load_table then DataProfiler.profile on the same CSV: the in-memory reference "
    "for profile_file_chunked.",
)
def _profile_file_loaded(rows: int, seed: int) -> Workload:
    load_table = _require("aidatasetkit.ingestion", "load_table")
    limits_type = _require("aidatasetkit.ingestion", "IngestionLimits")
    profiler = _require("aidatasetkit.profiling", "DataProfiler")
    folder, path, columns, size = _csv_file(rows, seed)
    limits = limits_type(**_RAISED_FILE_LIMITS)
    return Workload(
        run=lambda: profiler().profile(load_table(path, limits=limits).frame),
        rows=rows,
        columns=columns,
        parameters={
            "operation": "load_table + DataProfiler.profile",
            "source_bytes": size,
            "limits": "raised: max_source_bytes=512MiB, max_cells=20M",
        },
        cleanup=lambda: shutil.rmtree(folder, ignore_errors=True),
    )


# ---------------------------------------------------------------------- profiling


@_case("profile", "profiling", ("G11-04",), "DataProfiler.profile on the standard frame.")
def _profile(rows: int, seed: int) -> Workload:
    profiler = _require("aidatasetkit.profiling", "DataProfiler")
    return _frame_workload(rows, seed, lambda f: profiler().profile(f), operation="profile")


@_case(
    "quality",
    "quality",
    ("G11-04",),
    "DataQualityInspector.inspect with target 'y'.",
)
def _quality(rows: int, seed: int) -> Workload:
    inspector = _require("aidatasetkit.profiling.quality", "DataQualityInspector")
    return _frame_workload(
        rows, seed, lambda f: inspector().inspect(f, target="y"), operation="inspect"
    )


@_case(
    "profile_adversarial",
    "profiling",
    ("G11-04", "G11-21"),
    "The G0.1 hot-path shapes: unique floats, unique strings, tied pairs, NaN/inf.",
    sizes=(100_000,),
)
def _profile_adversarial(rows: int, seed: int) -> Workload:
    profiler = _require("aidatasetkit.profiling", "DataProfiler")
    rng = np.random.default_rng(seed)
    pairs = np.repeat(np.arange(rows // 2), 2)
    rng.shuffle(pairs)
    special = rng.normal(0, 1, rows)
    special[rng.choice(rows, rows // 20, replace=False)] = np.nan
    special[rng.choice(rows, rows // 200, replace=False)] = np.inf
    frame = pd.DataFrame(
        {
            "unique_float": rng.normal(0, 1, rows),
            "unique_text": [f"id-{i:07d}" for i in rng.permutation(rows)],
            "tied_pairs": pairs.astype(np.int64),
            "nan_inf": special,
        }
    )
    return Workload(
        run=lambda: profiler().profile(frame),
        rows=rows,
        columns=4,
        parameters={"operation": "profile", "shape": "adversarial"},
        inputs={"frame": frame},
    )


# ------------------------------------------------------------------ transformations


def _transform(rows: int, seed: int, make_op: Callable[[], Any], label: str) -> Workload:
    apply_transform = _require("aidatasetkit.transform", "apply_transform")
    operation = make_op()
    return _frame_workload(
        rows, seed, lambda f: apply_transform(f, operation), operation=label
    )


@_case("normalize_text", "transform", ("G11-04",), "normalize_text strip+lower+NFKC on t0.")
def _normalize_text(rows: int, seed: int) -> Workload:
    op = _require("aidatasetkit.transform", "normalize_text_operation")
    return _transform(
        rows,
        seed,
        lambda: op(["t0"], strip=True, case="lower", unicode_form="NFKC"),
        "normalize_text",
    )


@_case("map_categories", "transform", ("G11-04",), "map_categories on c0 (keep unknown).")
def _map_categories(rows: int, seed: int) -> Workload:
    op = _require("aidatasetkit.transform", "map_categories_operation")
    mapping = {"north": "N", "south": "S", "east": "E", "west": "W"}
    return _transform(
        rows, seed, lambda: op(["c0"], mapping=mapping, unknown="keep"), "map_categories"
    )


@_case("fill_missing_mean", "transform", ("G11-04",), "fill_missing mean on n2.")
def _fill_missing(rows: int, seed: int) -> Workload:
    op = _require("aidatasetkit.transform", "fill_missing_operation")
    return _transform(rows, seed, lambda: op(["n2"], strategy="mean"), "fill_missing")


@_case("group_aggregate", "transform", ("G11-04",), "group_aggregate mean/sum of n1 by c0.")
def _group_aggregate(rows: int, seed: int) -> Workload:
    op = _require("aidatasetkit.transform", "group_aggregate_operation")
    aggs = [
        {"column": "n1", "fn": "mean", "name": "n1_mean"},
        {"column": "n1", "fn": "sum", "name": "n1_sum"},
    ]
    return _transform(rows, seed, lambda: op(["c0"], aggs), "group_aggregate")


@_case("sort_rows", "transform", ("G11-04",), "sort_rows by c0 then n0.")
def _sort_rows(rows: int, seed: int) -> Workload:
    op = _require("aidatasetkit.transform", "sort_rows_operation")
    return _transform(rows, seed, lambda: op(["c0", "n0"]), "sort_rows")


@_case(
    "normalize_text_chunked",
    "transform",
    ("G11-07",),
    "apply_transform_chunked(normalize_text) with 50k-row chunks; digest must equal the "
    "non-chunked normalize_text case at the same size.",
)
def _normalize_text_chunked(rows: int, seed: int) -> Workload:
    chunked = _require("aidatasetkit.transform", "apply_transform_chunked")
    op = _require("aidatasetkit.transform", "normalize_text_operation")
    operation = op(["t0"], strip=True, case="lower", unicode_form="NFKC")
    return _frame_workload(
        rows,
        seed,
        lambda f: chunked(f, operation, chunk_rows=50_000),
        operation="normalize_text",
        chunk_rows=50_000,
    )


# ------------------------------------------------------------------------ statistics


@_case(
    "statistics_describe",
    "statistics",
    ("G11-04",),
    "StatisticsEngine.describe on n1 (nan_policy='omit' on n2 as well).",
)
def _statistics(rows: int, seed: int) -> Workload:
    engine = _require("aidatasetkit.statistics", "StatisticsEngine")

    def run(frame: pd.DataFrame) -> Any:
        return (
            engine(frame["n1"].to_numpy()).describe(),
            engine(frame["n2"].to_numpy(), nan_policy="omit").describe(),
        )

    return _frame_workload(rows, seed, run, operation="StatisticsEngine.describe")


@_case(
    "multivariate_summary",
    "statistics",
    ("G11-04",),
    "Pearson correlation matrix and VIF over n0, n1, n2.",
)
def _multivariate(rows: int, seed: int) -> Workload:
    summary = _require("aidatasetkit.statistics", "multivariate_summary")
    return _frame_workload(
        rows,
        seed,
        lambda f: summary(f, ["n0", "n1", "n2"]),
        operation="multivariate_summary",
    )


@_case(
    "categorical_association",
    "statistics",
    ("G11-04",),
    "Chi-square / Cramér's V between c0 and y.",
)
def _association(rows: int, seed: int) -> Workload:
    association = _require("aidatasetkit.statistics", "categorical_association")
    return _frame_workload(
        rows, seed, lambda f: association(f, "c0", "y"), operation="categorical_association"
    )


# ------------------------------------------------------------------------ segmentation


@_case(
    "segment_profiles",
    "segmentation",
    ("G11-04",),
    "assign_categorical_segments(c0) then profile_segments over n0, n1.",
)
def _segments(rows: int, seed: int) -> Workload:
    assign = _require("aidatasetkit.segmentation", "assign_categorical_segments")
    profile = _require("aidatasetkit.segmentation", "profile_segments")

    def run(frame: pd.DataFrame) -> Any:
        return profile(assign(frame, "c0"), value_columns=["n0", "n1"])

    return _frame_workload(rows, seed, run, operation="profile_segments")


# ----------------------------------------------------------------- report / context


def _audit_inputs(rows: int, seed: int) -> tuple[pd.DataFrame, Any, Any]:
    profiler = _require("aidatasetkit.profiling", "DataProfiler")
    inspector = _require("aidatasetkit.profiling.quality", "DataQualityInspector")
    frame = make_frame(rows, seed)
    return frame, profiler().profile(frame), inspector().inspect(frame, target="y")


@_case(
    "audit_build",
    "report",
    ("G11-05",),
    "AuditBuilder(redact_values=True).build with a precomputed profile and quality report.",
)
def _audit_build(rows: int, seed: int) -> Workload:
    builder = _require("aidatasetkit.evidence", "AuditBuilder")
    frame, profile, quality = _audit_inputs(rows, seed)
    return Workload(
        run=lambda: builder(redact_values=True).build(frame, profile=profile, quality=quality),
        rows=rows,
        columns=int(frame.shape[1]),
        parameters={"operation": "AuditBuilder.build", "redact_values": True},
        inputs={"frame": frame},
    )


@_case(
    "context_build",
    "report",
    ("G11-05",),
    "build_analytical_context from the audit, then validate_analytical_context.",
)
def _context_build(rows: int, seed: int) -> Workload:
    builder = _require("aidatasetkit.evidence", "AuditBuilder")
    build = _require("aidatasetkit.evidence", "build_analytical_context")
    validate = _require("aidatasetkit.evidence", "validate_analytical_context")
    frame, profile, quality = _audit_inputs(rows, seed)
    audit = builder(redact_values=True).build(frame, profile=profile, quality=quality).to_dict()

    def run() -> Any:
        context = build(audit=audit)
        validate(context.to_dict())
        return context

    def summary(context: Any) -> Mapping[str, Any]:
        return {
            "serialized_size_bytes": int(context.serialized_size_bytes()),
            "schema_version": str(context.schema_version),
        }

    return Workload(
        run=run,
        rows=rows,
        columns=int(frame.shape[1]),
        parameters={"operation": "build_analytical_context+validate"},
        inputs={"frame": frame},
        summary=summary,
    )


# ------------------------------------------------------------------ visualization


@_case(
    "visualization_recommend",
    "visualization",
    ("G11-04",),
    "VisualizationService.recommend with a precomputed profile and quality report.",
)
def _visualization(rows: int, seed: int) -> Workload:
    service = _require("aidatasetkit.visualization", "VisualizationService")
    frame, profile, quality = _audit_inputs(rows, seed)
    return Workload(
        run=lambda: service().recommend(frame, profile=profile, quality_report=quality, target="y"),
        rows=rows,
        columns=int(frame.shape[1]),
        parameters={"operation": "VisualizationService.recommend"},
        inputs={"frame": frame},
    )


# ------------------------------------------------------------- forecasting (bounded)

_NO_1M_DAILY = {
    1_000_000: "a 1M-day daily history ends after pandas' last timestamp (2262-04-11)"
}


def _backtest(rows: int, seed: int, method: str) -> Workload:
    backtest = _require("aidatasetkit.trends", "backtest_forecast")
    limits_type = _require("aidatasetkit.trends", "TemporalLimits")
    history = make_daily_history(rows, seed)
    origins = 200
    min_train = max(rows // 2, 28)
    step = max(1, (rows - min_train) // origins)
    params: dict[str, Any] = {
        "value_column": "v",
        "order_by": "t",
        "method": method,
        "horizon": 7,
        "frequency": "day",
        "min_train": min_train,
        "step": step,
    }
    if method == "seasonal_naive":
        params["seasonal_period"] = 7
    limits = limits_type()  # library defaults; never raised to suit a benchmark
    return Workload(
        run=lambda: backtest(history, limits=limits, **params),
        rows=rows,
        columns=2,
        parameters={"operation": "backtest_forecast", **params, "limits": "default"},
        inputs={"history": history},
    )


@_case(
    "backtest_naive",
    "forecasting",
    ("G11-02",),
    "Walk-forward naive backtest, horizon 7, ~200 origins, default TemporalLimits.",
    sizes=(1_000, 10_000, 100_000),
    unsupported=_NO_1M_DAILY,
)
def _backtest_naive(rows: int, seed: int) -> Workload:
    return _backtest(rows, seed, "naive")


@_case(
    "backtest_seasonal_naive",
    "forecasting",
    ("G11-02",),
    "Walk-forward seasonal-naive backtest (period 7), horizon 7, ~200 origins.",
    sizes=(1_000, 10_000, 100_000),
    unsupported=_NO_1M_DAILY,
)
def _backtest_seasonal(rows: int, seed: int) -> Workload:
    return _backtest(rows, seed, "seasonal_naive")


@_case(
    "forecast_seasonal_naive",
    "forecasting",
    ("G11-02",),
    "Single seasonal-naive forecast, horizon 28, cutoff at 90% of the history.",
    sizes=(1_000, 10_000, 100_000),
    unsupported=_NO_1M_DAILY,
)
def _forecast(rows: int, seed: int) -> Workload:
    forecast = _require("aidatasetkit.trends", "forecast")
    history = make_daily_history(rows, seed)
    cutoff = history["t"].iloc[int(rows * 0.9)]
    return Workload(
        run=lambda: forecast(
            history,
            value_column="v",
            order_by="t",
            method="seasonal_naive",
            horizon=28,
            train_cutoff=cutoff,
            seasonal_period=7,
            frequency="day",
        ),
        rows=rows,
        columns=2,
        parameters={"operation": "forecast", "method": "seasonal_naive", "horizon": 28},
        inputs={"history": history},
    )


@_case(
    "backtest_projected_refusal",
    "forecasting",
    ("G11-09",),
    "A step-1 walk-forward over 10k origins: refused by default max_backtest_origins "
    "before any origin is evaluated.",
    sizes=(10_000,),
)
def _backtest_refusal(rows: int, seed: int) -> Workload:
    backtest = _require("aidatasetkit.trends", "backtest_forecast")
    history = make_daily_history(rows, seed)
    return Workload(
        run=lambda: backtest(
            history, value_column="v", order_by="t", method="naive", horizon=1, min_train=2
        ),
        rows=rows,
        columns=2,
        parameters={"operation": "backtest_forecast", "step": 1, "limits": "default"},
        inputs={"history": history},
        expected="refused",
    )


@_case(
    "aggregate_by_period",
    "forecasting",
    ("G11-04",),
    "Monthly sum/mean of n1 by d0 (invalid times dropped).",
)
def _aggregate_by_period(rows: int, seed: int) -> Workload:
    aggregate = _require("aidatasetkit.trends", "aggregate_by_period")
    aggs = [
        {"column": "n1", "fn": "sum", "name": "n1_sum"},
        {"column": "n1", "fn": "mean", "name": "n1_mean"},
    ]
    return _frame_workload(
        rows,
        seed,
        lambda f: aggregate(
            f, time_column="d0", frequency="month", aggregations=aggs, invalid_time="drop"
        ),
        operation="aggregate_by_period",
    )


# -------------------------------------------------------- relationships and joins


def _relationship_inputs(rows: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, Any]:
    cardinality = _require("aidatasetkit.contracts", "Cardinality")
    contract_type = _require("aidatasetkit.contracts", "RelationshipContract")
    orders, customers = make_orders_customers(rows, seed)
    contract = contract_type(
        left_on=("customer_id",),
        right_on=("customer_id",),
        cardinality=cardinality.MANY_TO_ONE,
        how="left",
        duplicate_keys="allow",
    )
    return orders, customers, contract


def _two_tables(
    rows: int, seed: int, run: Callable[[pd.DataFrame, pd.DataFrame, Any], Any], **params: Any
) -> Workload:
    orders, customers, contract = _relationship_inputs(rows, seed)
    return Workload(
        run=lambda: run(orders, customers, contract),
        rows=rows,
        columns=int(orders.shape[1] + customers.shape[1]),
        parameters={**params, "dimension_rows": int(len(customers))},
        inputs={"orders": orders, "customers": customers},
    )


@_case(
    "discover_relationships",
    "relationships",
    ("G11-05",),
    "discover_relationships over orders/customers with default DiscoveryLimits.",
)
def _discover(rows: int, seed: int) -> Workload:
    discover = _require("aidatasetkit.contracts", "discover_relationships")
    return _two_tables(
        rows,
        seed,
        lambda o, c, _: discover({"orders": o, "customers": c}),
        operation="discover_relationships",
        limits="default",
    )


@_case(
    "discover_relationships_wide",
    "relationships",
    ("G11-05",),
    "PERF-G7-001 shape: six tables of eight columns sharing four key names (so single and "
    "two-column candidates), ``rows`` rows in total. Candidate-column, composite and "
    "relationship budgets are raised explicitly for this case; row and cell limits stay default.",
)
def _discover_wide(rows: int, seed: int) -> Workload:
    discover = _require("aidatasetkit.contracts", "discover_relationships")
    limits_type = _require("aidatasetkit.contracts", "DiscoveryLimits")
    rng = np.random.default_rng(seed)
    per_table = max(rows // 6, 1)
    span = max(per_table // 5, 2)
    tables: dict[str, pd.DataFrame] = {}
    for t in range(6):
        columns: dict[str, Any] = {
            key: rng.integers(0, span, per_table) for key in ("k_a", "k_b", "k_c", "k_d")
        }
        for j in range(4):
            columns[f"v{t}_{j}"] = rng.normal(0.0, 1.0, per_table)
        tables[f"table{t}"] = pd.DataFrame(columns)
    limits = limits_type(
        max_candidate_columns=None,
        max_composite_combinations=200,
        max_candidate_relationships=500,
    )
    return Workload(
        run=lambda: discover(tables, limits=limits),
        rows=rows,
        columns=48,
        parameters={
            "operation": "discover_relationships",
            "tables": 6,
            "rows_per_table": per_table,
            "limits": "raised: max_candidate_columns=None, max_composite_combinations=200, "
            "max_candidate_relationships=500",
        },
        inputs=tables,
    )


@_case(
    "validate_relationship",
    "relationships",
    ("G11-05",),
    "validate_relationship many-to-one with orphan detection (referential integrity).",
)
def _validate(rows: int, seed: int) -> Workload:
    validate = _require("aidatasetkit.contracts", "validate_relationship")
    return _two_tables(rows, seed, validate, operation="validate_relationship")


@_case(
    "validate_composite_key",
    "relationships",
    ("G11-05",),
    "validate_relationship on a two-column key (customer_id, quantity) one-to-one check.",
)
def _validate_composite(rows: int, seed: int) -> Workload:
    validate = _require("aidatasetkit.contracts", "validate_relationship")
    cardinality = _require("aidatasetkit.contracts", "Cardinality")
    contract_type = _require("aidatasetkit.contracts", "RelationshipContract")
    orders, _ = make_orders_customers(rows, seed)
    keys = orders[["customer_id", "quantity"]].drop_duplicates().reset_index(drop=True)
    keys["weight"] = np.arange(len(keys), dtype=np.float64)
    contract = contract_type(
        left_on=("customer_id", "quantity"),
        right_on=("customer_id", "quantity"),
        cardinality=cardinality.MANY_TO_ONE,
        duplicate_keys="allow",
    )
    return Workload(
        run=lambda: validate(orders, keys, contract),
        rows=rows,
        columns=int(orders.shape[1] + keys.shape[1]),
        parameters={"operation": "validate_relationship", "key": "composite"},
        inputs={"orders": orders, "keys": keys},
    )


@_case(
    "validated_join",
    "relationships",
    ("G11-05",),
    "apply_validated_join many-to-one left join (projection with expansion guard).",
)
def _validated_join(rows: int, seed: int) -> Workload:
    join = _require("aidatasetkit.transform", "apply_validated_join")
    return _two_tables(rows, seed, join, operation="apply_validated_join", how="left")


@_case(
    "cross_dataset_aggregate",
    "relationships",
    ("G11-05",),
    "cross_dataset_aggregate: sum of amount per region at the customer grain.",
)
def _cross_aggregate(rows: int, seed: int) -> Workload:
    aggregate = _require("aidatasetkit.transform", "cross_dataset_aggregate")
    cardinality = _require("aidatasetkit.contracts", "Cardinality")
    contract_type = _require("aidatasetkit.contracts", "RelationshipContract")
    orders, customers = make_orders_customers(rows, seed)
    known = orders[orders["customer_id"] < len(customers)].reset_index(drop=True)
    contract = contract_type(
        left_on=("customer_id",),
        right_on=("customer_id",),
        cardinality=cardinality.ONE_TO_MANY,
        duplicate_keys="allow",
    )
    return Workload(
        run=lambda: aggregate(
            customers,
            known,
            contract,
            group_by=["region"],
            aggregations=[{"column": "amount", "fn": "sum", "name": "amount_sum"}],
        ),
        rows=rows,
        columns=int(customers.shape[1] + known.shape[1]),
        parameters={
            "operation": "cross_dataset_aggregate",
            "fact_side": "right",
            "fact_rows_without_orphans": int(len(known)),
        },
        inputs={"customers": customers, "orders": known},
    )


@_case(
    "compare_datasets",
    "relationships",
    ("G11-05",),
    "compare_datasets: means of n0, n1 between two halves of the standard frame.",
)
def _compare(rows: int, seed: int) -> Workload:
    compare = _require("aidatasetkit.trends", "compare_datasets")
    frame = make_frame(rows, seed)[["n0", "n1", "y"]]
    left = frame.iloc[: rows // 2].reset_index(drop=True)
    right = frame.iloc[rows // 2 :].reset_index(drop=True)
    return Workload(
        run=lambda: compare(left, right, value_columns=["n0", "n1"]),
        rows=rows,
        columns=3,
        parameters={"operation": "compare_datasets", "statistic": "mean"},
        inputs={"left": left, "right": right},
    )


# ------------------------------------------------------------------ refusal probes


@_case(
    "transform_row_limit_refusal",
    "refusal",
    ("G11-09",),
    "apply_transform with max_rows below the frame: refused before the handler runs.",
    sizes=(1_000_000,),
)
def _transform_refusal(rows: int, seed: int) -> Workload:
    apply_transform = _require("aidatasetkit.transform", "apply_transform")
    op = _require("aidatasetkit.transform", "normalize_text_operation")
    limits_type = _require("aidatasetkit.transform.types", "TransformLimits")
    frame = make_frame(rows, seed)
    operation = op(["t0"], case="lower")
    limits = limits_type(max_rows=rows // 2)
    return Workload(
        run=lambda: apply_transform(frame, operation, limits=limits),
        rows=rows,
        columns=int(frame.shape[1]),
        parameters={"operation": "normalize_text", "max_rows": rows // 2},
        inputs={"frame": frame},
        expected="refused",
    )


@_case(
    "discovery_pairwise_refusal",
    "refusal",
    ("G11-09",),
    "discover_relationships over eight 40-column tables: refused by max_pairwise_work "
    "before any pair is scored.",
    sizes=(100_000,),
)
def _discovery_refusal(rows: int, seed: int) -> Workload:
    discover = _require("aidatasetkit.contracts", "discover_relationships")
    limits_type = _require("aidatasetkit.contracts", "DiscoveryLimits")
    rng = np.random.default_rng(seed)
    per_table = max(rows // 8, 1)
    tables = {
        f"t{i}": pd.DataFrame(
            {f"k{j}": rng.integers(0, 1000, per_table) for j in range(40)}
        )
        for i in range(8)
    }
    limits = limits_type(max_candidate_columns=None)
    return Workload(
        run=lambda: discover(tables, limits=limits),
        rows=per_table * 8,
        columns=320,
        parameters={"operation": "discover_relationships", "tables": 8, "columns_each": 40},
        inputs={},
        expected="refused",
    )


@_case(
    "context_size_refusal",
    "refusal",
    ("G11-09",),
    "build_analytical_context with a 1 KiB serialized budget: refused, nothing returned.",
    sizes=(10_000,),
)
def _context_refusal(rows: int, seed: int) -> Workload:
    builder = _require("aidatasetkit.evidence", "AuditBuilder")
    build = _require("aidatasetkit.evidence", "build_analytical_context")
    limits_type = _require("aidatasetkit.evidence", "ContextLimits")
    frame, profile, quality = _audit_inputs(rows, seed)
    audit = builder(redact_values=True).build(frame, profile=profile, quality=quality).to_dict()
    return Workload(
        run=lambda: build(audit=audit, limits=limits_type(max_serialized_bytes=1024)),
        rows=rows,
        columns=int(frame.shape[1]),
        parameters={"operation": "build_analytical_context", "max_serialized_bytes": 1024},
        inputs={"frame": frame},
        expected="refused",
    )


# ------------------------------------------------------------- business journey (M)


@_case(
    "business_journey",
    "journey",
    ("G11-02", "G11-05"),
    "Scenario M, one business question end to end with default limits: two CSV files "
    "(orders, customers) are ingested; the orders are profiled and quality-checked through "
    "the facade, cleaned by a two-step transform pipeline (normalize the sales channel, parse "
    "the order date) and summarised; the order->customer relationship is discovered and the "
    "declared many-to-one contract is validated and joined; daily revenue is aggregated by "
    "period and a seasonal-naive walk-forward backtest (about 40 origins) is run on it; then "
    "the redacted audit (G10 evidence), the validated analytical context (G9) and the run "
    "record are built.",
    sizes=(1_000, 10_000, 100_000),
)
def _journey(rows: int, seed: int) -> Workload:
    facade_type = _require("aidatasetkit", "AIDataFacade")
    load_table = _require("aidatasetkit.ingestion", "load_table")
    normalize = _require("aidatasetkit.transform", "normalize_text_operation")
    parse_dates = _require("aidatasetkit.transform", "parse_dates_operation")
    validated_join = _require("aidatasetkit.transform", "apply_validated_join")
    discover = _require("aidatasetkit.contracts", "discover_relationships")
    aggregate = _require("aidatasetkit.trends", "aggregate_by_period")
    backtest = _require("aidatasetkit.trends", "backtest_forecast")
    builder = _require("aidatasetkit.evidence", "AuditBuilder")
    build = _require("aidatasetkit.evidence", "build_analytical_context")
    validate = _require("aidatasetkit.evidence", "validate_analytical_context")
    orders, customers, contract = _relationship_inputs(rows, seed)
    rng = np.random.default_rng(seed + 1)
    days = max(rows // 50, 60)
    orders = orders.assign(
        order_date=(
            pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, days, rows), "D")
        ).strftime("%Y-%m-%d"),
        channel=np.array([" Web", "store ", "APP", "web", "Store"], dtype=object)[
            rng.integers(0, 5, rows)
        ],
        returned=(rng.random(rows) < 0.08).astype(np.int64),
    )
    folder = Path(tempfile.mkdtemp(prefix="aidk-bench-"))
    orders_path = folder / f"orders_{rows}.csv"
    customers_path = folder / f"customers_{rows}.csv"
    orders.to_csv(orders_path, index=False)
    customers.to_csv(customers_path, index=False)
    pipeline = [
        normalize(["channel"], strip=True, case="lower"),
        parse_dates(["order_date"], format="%Y-%m-%d"),
    ]

    def run() -> Any:
        facts = load_table(orders_path).frame
        dimension = load_table(customers_path).frame
        kit = facade_type(target="returned").load(facts)
        profile = kit.profile()
        quality = kit.check_quality()
        cleaned = kit.transform_pipeline(facts, pipeline)
        summaries = kit.statistics()
        relationships = discover({"orders": cleaned.frame, "customers": dimension})
        joined = validated_join(cleaned.frame, dimension, contract)
        daily = aggregate(
            joined.frame,
            time_column="order_date",
            frequency="day",
            aggregations=[{"column": "amount", "fn": "sum", "name": "revenue"}],
        )
        periods = len(daily.frame)
        min_train = max(periods // 2, 28)
        evaluation = backtest(
            daily.frame,
            value_column="revenue",
            order_by="period",
            method="seasonal_naive",
            seasonal_period=7,
            horizon=7,
            frequency="day",
            min_train=min_train,
            step=max(1, (periods - min_train) // 40),
        )
        audit = builder(redact_values=True).build(facts, profile=profile, quality=quality)
        context = build(audit=audit.to_dict())
        validate(context.to_dict())
        record = kit.run_record()
        return {
            "cleaned": digest_result(cleaned),
            "statistics": sorted(str(k) for k in summaries),
            "relationships": digest_result(relationships),
            "joined": digest_result(joined),
            "daily_periods": periods,
            "backtest": digest_result(evaluation),
            "audit": digest_result(audit),
            "context_bytes": int(context.serialized_size_bytes()),
            "run_record_operations": len(getattr(record, "operations", ())),
        }

    return Workload(
        run=run,
        rows=rows,
        columns=int(orders.shape[1] + customers.shape[1]),
        parameters={
            "operation": "journey",
            "source": "csv",
            "dimension_rows": int(len(customers)),
            "days": days,
            "limits": "default",
        },
        inputs={"orders": orders, "customers": customers},
        summary=lambda result: dict(result),
        cleanup=lambda: shutil.rmtree(folder, ignore_errors=True),
    )


# ---------------------------------------------------------------------------- G12


@_case(
    "multi_value_frequencies",
    "g12",
    ("G12-04", "G12-14"),
    "multi_value_frequencies on a '|'-joined text column built from c0 and t0, grouped by c0.",
)
def _multi_value_frequencies(rows: int, seed: int) -> Workload:
    freq = _require("aidatasetkit.transform", "multi_value_frequencies")
    policy_type = _require("aidatasetkit.transform", "MultiValuePolicy")
    policy = policy_type(delimiters=("|",))

    def run(frame: pd.DataFrame) -> Any:
        tags = frame["c0"].astype(str) + "|" + frame["t0"].fillna("").astype(str)
        return freq(frame.assign(tags=tags), "tags", by="c0", policy=policy)

    return _frame_workload(rows, seed, run, operation="multi_value_frequencies")


@_case(
    "financial_trend",
    "g12",
    ("G12-06", "G12-14"),
    "financial_trend monthly on d0 with n1 as revenue and n2 as cost (3% missing cost).",
)
def _financial_trend(rows: int, seed: int) -> Workload:
    trend = _require("aidatasetkit.trends", "financial_trend")

    def run(frame: pd.DataFrame) -> Any:
        return trend(
            frame.dropna(subset=["d0"]), time_column="d0", frequency="month",
            revenue_column="n1", cost_column="n2",
        )

    return _frame_workload(rows, seed, run, operation="financial_trend")


@_case(
    "multi_dataset_context",
    "g12",
    ("G12-13", "G12-14"),
    "build_multi_dataset_context: orders/customers, one declared many-to-one contract, discovery on.",
)
def _multi_dataset_context(rows: int, seed: int) -> Workload:
    build = _require("aidatasetkit.evidence", "build_multi_dataset_context")
    declared = _require("aidatasetkit.evidence", "DeclaredRelationship")
    contract_type = _require("aidatasetkit.contracts", "RelationshipContract")
    cardinality = _require("aidatasetkit.contracts", "Cardinality")
    orders, customers = make_orders_customers(rows, seed)
    contract = contract_type(
        left_on=("customer_id",), right_on=("customer_id",),
        cardinality=cardinality.MANY_TO_ONE, duplicate_keys="allow",
    )

    def run() -> Any:
        return build(
            {"orders": orders, "customers": customers},
            relationships=[declared("orders", "customers", contract)],
        )

    def summary(context: Any) -> Mapping[str, Any]:
        section = context.sections["relationships"]
        return {
            "serialized_size_bytes": int(context.serialized_size_bytes()),
            "relationships_kind": str(section.kind),
        }

    return Workload(
        run=run,
        rows=rows,
        columns=int(orders.shape[1] + customers.shape[1]),
        parameters={"operation": "build_multi_dataset_context"},
        inputs={"orders": orders, "customers": customers},
        summary=summary,
    )
