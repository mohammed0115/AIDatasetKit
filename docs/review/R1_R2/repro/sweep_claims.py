"""Independent claim sweep. Oracles are scipy/numpy/pandas/hand counts, never the repo tests.

Run from a neutral directory:
  cd ~
  PYTHONPATH=<tree> ~/.venvs/aidk-r1/bin/python ~/AIDatasetKit-r8review/docs/review/R1_R2/repro/sweep_claims.py
"""

from __future__ import annotations

import csv
import inspect
import json
import tempfile
import traceback
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import aidatasetkit

print("FILE", aidatasetkit.__file__)
print("PANDAS", pd.__version__, "NUMPY", np.__version__, "SCIPY", stats.__version__ if hasattr(stats, "__version__") else "scipy")

from aidatasetkit.contracts.relationship import Cardinality, RelationshipContract
from aidatasetkit.ingestion.types import IngestionLimits
from aidatasetkit.statistics.association import categorical_association, chi_square_independence, cramers_v
from aidatasetkit.statistics.comparison import mann_whitney_u, ttest_independent
from aidatasetkit.statistics.multivariate import multivariate_summary
from aidatasetkit.transform import apply_transform, group_aggregate_operation
from aidatasetkit.transform.join import apply_join, join_tables_operation
from aidatasetkit.transform.reshape import pivot
from aidatasetkit.transform.types import TransformLimits
from aidatasetkit.trends.aggregate import aggregate_by_period
from aidatasetkit.trends.compare import (
    absolute_change,
    actual_vs_target,
    compare_periods,
    percentage_change,
    period_over_period,
)
from aidatasetkit.trends.financial import financial_trend
from aidatasetkit.trends.forecast import backtest_forecast, forecast
from aidatasetkit.trends.segment_compare import compare_segments
from aidatasetkit.trends.signals import detect_trend, seasonality_indicators, temporal_anomaly_candidates

TL = TransformLimits()


def show(tag, payload):
    print(f"@@ {tag} :: {payload}")


def guard(tag, fn):
    try:
        fn()
    except Exception as exc:
        show(tag, f"EXC {type(exc).__name__}: {exc}")


def call(fn, *args, **kwargs):
    sig = inspect.signature(fn)
    kept = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(*args, **kept)


def frame_sum(df, col):
    if col not in df.columns:
        return None
    return float(pd.to_numeric(df[col], errors="coerce").sum(min_count=1))


def rec(df, n=6):
    return df.head(n).to_dict("records")


# ---------------------------------------------------------------------------
# C016 NUM-001 Cramér's V
# ---------------------------------------------------------------------------

def c016():
    perfect = np.array([[5, 0], [0, 5]], dtype=float)
    uneven = np.array([[20, 10], [12, 18]], dtype=float)
    wide = np.array([[10, 5, 3], [4, 9, 12]], dtype=float)
    for name, table in (("perfect", perfect), ("uneven", uneven), ("wide", wide)):
        oracle = float(np.sqrt(stats.chi2_contingency(table, correction=False)[0] / (table.sum() * (min(table.shape) - 1))))
        lib = float(cramers_v(table))
        chi_y = chi_square_independence(table, correction=True)
        chi_n = chi_square_independence(table, correction=False)
        sci_y = stats.chi2_contingency(table, correction=True)
        sci_n = stats.chi2_contingency(table, correction=False)
        show(
            "C016",
            f"{name} Vlib={lib:.6f} Voracle={oracle:.6f} match={abs(lib-oracle)<1e-9} "
            f"chiY={chi_y[0]:.5f}/{sci_y[0]:.5f} chiN={chi_n[0]:.5f}/{sci_n[0]:.5f}",
        )
    # variant: Int64 frame, and a bool-like 2x2 through the facade function
    rows, cols = [], []
    for i, row in enumerate(uneven.astype(int)):
        for j, count in enumerate(row):
            rows += [f"r{i}"] * int(count)
            cols += [f"c{j}"] * int(count)
    frame = pd.DataFrame({"r": pd.Series(rows).astype("string"), "c": pd.Series(cols, dtype="category")})
    result = categorical_association(frame, "r", "c")
    show("C016", f"variant string/category V={result.cramers_v:.6f} chi2={result.chi2:.5f} assumptions={result.assumptions}")
    # empty / zero margin must refuse, not return a number
    for bad in (np.array([[0, 0], [1, 1]], float), np.zeros((2, 2)), np.array([[1.0]])):
        try:
            got = cramers_v(bad)
            show("C016", f"degenerate returned {got}")
        except Exception as exc:
            show("C016", f"degenerate {bad.tolist()} -> {type(exc).__name__}")


# ---------------------------------------------------------------------------
# C011 NUM-006 string sum
# ---------------------------------------------------------------------------

def c011():
    for dtype in ("object", "string"):
        frame = pd.DataFrame({"k": ["a", "a", "b"], "amt": pd.Series(["100", "200", "5"], dtype=dtype)})
        try:
            result = apply_transform(frame, group_aggregate_operation(["k"], [{"column": "amt", "fn": "sum", "name": "s"}]))
            show("C011", f"{dtype} {rec(result.frame)} warnings={result.warnings}")
        except Exception as exc:
            show("C011", f"{dtype} EXC {type(exc).__name__}: {exc}")
    # variant: thousands separator, Decimal, bool, Int64 already numeric, categorical of digits
    from decimal import Decimal

    variants = {
        "comma": pd.Series(["1,000", "200"]),
        "decimal": pd.Series([Decimal("100"), Decimal("200")]),
        "bool": pd.Series([True, False, True]),
        "Int64": pd.Series([100, 200, 5], dtype="Int64"),
        "category": pd.Series(["100", "200", "5"], dtype="category"),
    }
    for name, series in variants.items():
        frame = pd.DataFrame({"k": ["a", "a", "b"][: len(series)], "amt": series})
        try:
            result = apply_transform(frame, group_aggregate_operation(["k"], [{"column": "amt", "fn": "sum", "name": "s"}]))
            show("C011", f"var {name} {rec(result.frame)} warn={result.warnings}")
        except Exception as exc:
            show("C011", f"var {name} EXC {type(exc).__name__}: {str(exc)[:160]}")
    # period path
    try:
        result = aggregate_by_period(
            pd.DataFrame({"t": pd.to_datetime(["2024-01-05", "2024-01-06"]), "amt": ["100", "200"]}),
            time_column="t", frequency="month", aggregations=[{"column": "amt", "fn": "sum", "name": "s"}],
        )
        show("C011", f"period {rec(result.frame)} warn={result.warnings}")
    except Exception as exc:
        show("C011", f"period EXC {type(exc).__name__}: {str(exc)[:160]}")


# ---------------------------------------------------------------------------
# C013 NUM-003 trend / seasonality with gaps
# ---------------------------------------------------------------------------

def c013():
    values = np.array([0, 1, 2, 3, np.nan, np.nan, np.nan, 7.0])
    order = np.arange(8)
    mask = np.isfinite(values)
    oracle = float(stats.linregress(order[mask], values[mask]).slope)
    result = detect_trend(pd.DataFrame({"t": order, "v": values}), value_column="v", order_by="t")
    show("C013", f"slope_row={rec(result.frame)} oracle={oracle:.6f} warn={result.warnings}")
    # datetime with an internal NaN: slope per day. Monthly stamps, value = day index.
    stamps = pd.date_range("2024-01-01", periods=8, freq="MS")
    series = np.arange(8, dtype=float)
    series[3:6] = np.nan
    result = detect_trend(pd.DataFrame({"t": stamps, "v": series}), value_column="v", order_by="t")
    kept = np.isfinite(series)
    days = (stamps[kept] - stamps.min()).total_seconds() / 86400
    oracle_day = float(stats.linregress(days, series[kept]).slope)
    show("C013", f"datetime {rec(result.frame)} oracle_per_day={oracle_day:.6f} warn={result.warnings}")
    # hourly: value increases 1 per hour => 24 per day
    hours = pd.date_range("2024-01-01", periods=5, freq="h")
    result = detect_trend(pd.DataFrame({"t": hours, "v": np.arange(5, dtype=float)}), value_column="v", order_by="t")
    show("C013", f"hourly {rec(result.frame)} oracle_per_day=24")
    # Period axis
    periods = pd.period_range("2024-01", periods=5, freq="M")
    result = detect_trend(pd.DataFrame({"t": periods, "v": np.arange(5, dtype=float)}), value_column="v", order_by="t")
    show("C013", f"period_axis {rec(result.frame)}")
    # seasonality
    seasonal = np.tile([10.0, 20, 30, 40], 4)
    seasonal[5] = np.nan
    result = seasonality_indicators(
        pd.DataFrame({"t": range(16), "v": seasonal}), value_column="v", order_by="t", seasonal_period=4
    )
    ser = pd.Series(seasonal)
    show("C013", f"season {rec(result.frame)} pandas_corr={ser.corr(ser.shift(4))} warn={result.warnings}")
    # variant: tz-aware, one missing
    aware = pd.date_range("2024-01-01", periods=6, freq="D", tz="Africa/Khartoum")
    vals = np.array([0, 1, np.nan, 3, 4, 5], dtype=float)
    result = detect_trend(pd.DataFrame({"t": aware, "v": vals}), value_column="v", order_by="t")
    mask = np.isfinite(vals)
    days = (aware[mask] - aware.min()).total_seconds() / 86400
    show("C013", f"tz {rec(result.frame)} oracle={float(stats.linregress(days, vals[mask]).slope):.6f}")


# ---------------------------------------------------------------------------
# C014 NUM-005 period_over_period cartesian
# ---------------------------------------------------------------------------

def c014():
    frame = pd.DataFrame({"period": ["2024-01"] * 3 + ["2024-02"] * 3, "v": [10, 20, 30, 40, 50, 60]})
    result = period_over_period(frame, value_column="v", frequency="month")
    show("C014", f"rows_in={len(frame)} rows_out={len(result.frame)} {rec(result.frame)} warn={result.warnings}")
    show("C014", f"oracle_one_row pct={(150/60 - 1)*100}")
    grouped = pd.DataFrame({
        "period": ["2024-01", "2024-01", "2024-02", "2024-02"],
        "region": ["N", "S", "N", "S"],
        "v": [100, 1, 110, 2],
    })
    result = period_over_period(grouped, value_column="v", frequency="month")
    show("C014", f"forgotten_group rows={len(result.frame)} {rec(result.frame)} warn={result.warnings}")
    result = period_over_period(grouped, value_column="v", frequency="month", group_by=["region"])
    show("C014", f"with_group {rec(result.frame, 8)}")
    # variant: 0 rows, 1 row, all-equal, Int64
    for name, data in (
        ("empty", pd.DataFrame({"period": [], "v": []})),
        ("one", pd.DataFrame({"period": ["2024-01"], "v": [10]})),
        ("int64", pd.DataFrame({"period": ["2024-01", "2024-02"], "v": pd.Series([10, 30], dtype="Int64")})),
    ):
        try:
            result = period_over_period(data, value_column="v", frequency="month")
            show("C014", f"var {name} rows={len(result.frame)} {rec(result.frame)} warn={result.warnings}")
        except Exception as exc:
            show("C014", f"var {name} EXC {type(exc).__name__}: {str(exc)[:140]}")


# ---------------------------------------------------------------------------
# C015 NUM-008 missing coerced to zero
# ---------------------------------------------------------------------------

def c015():
    result = compare_periods(
        pd.DataFrame({"period": ["2024-01", "2024-01", "2024-02", "2024-02"], "v": [100, 100, 100, np.nan]}),
        value_column="v", baseline_period="2024-01", comparison_period="2024-02",
    )
    show("C015", f"{rec(result.frame)} warn={result.warnings} valid={result.valid_percentage_count} undef={result.undefined_percentage_count}")
    show("C015", f"oracle pandas sum min_count=1 comparison={pd.Series([100, np.nan]).sum(min_count=1)} not -50")
    result = actual_vs_target(
        pd.DataFrame({"g": ["A", "A"], "actual": [100, np.nan], "target": [100, 100]}),
        actual_column="actual", target_column="target", group_by=["g"],
    )
    show("C015", f"target {rec(result.frame)} warn={result.warnings}")
    # variant: all missing comparison, Float64, single row missing
    result = compare_periods(
        pd.DataFrame({"period": ["2024-01", "2024-02"], "v": pd.Series([10.0, pd.NA], dtype="Float64")}),
        value_column="v", baseline_period="2024-01", comparison_period="2024-02",
    )
    show("C015", f"Float64 {rec(result.frame)} warn={result.warnings} status_cols={[c for c in result.frame.columns if 'status' in c]}")


# ---------------------------------------------------------------------------
# C009 NUM-009 null group dropped from period aggregate
# ---------------------------------------------------------------------------

def c009():
    frame = pd.DataFrame({
        "t": pd.to_datetime(["2024-01-05", "2024-01-06", "2024-01-07"]),
        "region": ["N", None, "N"],
        "rev": [100.0, 1000.0, 100.0],
        "cost": [50.0, 50.0, 50.0],
    })
    result = call(
        financial_trend, frame, time_column="t", frequency="month",
        revenue_column="rev", cost_column="cost", group_by=["region"],
    )
    table = result.table
    show("C009", f"financial rows={rec(table)} total={frame_sum(table, 'revenue')} input={frame.rev.sum()} warn={getattr(result, 'warnings', None)}")
    agg = call(
        aggregate_by_period, frame, time_column="t", frequency="month",
        aggregations=[{"column": "rev", "fn": "sum", "name": "rev"}], group_by=["region"],
    )
    show("C009", f"agg {rec(agg.frame)} total={frame_sum(agg.frame, 'rev')} warn={agg.warnings} metrics={dict(agg.metrics)}")
    # variant: all-missing group key, and a tz-aware stamp
    blank = frame.copy()
    blank["region"] = None
    agg = call(
        aggregate_by_period, blank, time_column="t", frequency="month",
        aggregations=[{"column": "rev", "fn": "sum", "name": "rev"}], group_by=["region"],
    )
    show("C009", f"all_null_key {rec(agg.frame)} total={frame_sum(agg.frame, 'rev')} warn={agg.warnings}")


# ---------------------------------------------------------------------------
# C007 cross-dataset orphan totals
# ---------------------------------------------------------------------------

def c007():
    from aidatasetkit.transform.cross_dataset import cross_dataset_aggregate

    customers = pd.DataFrame({"cid": [1, 2], "region": ["N", "S"]})
    orders = pd.DataFrame({"cid": [1, 1, 2, 3, 3], "amount": [10.0, 20, 40, 500, 500]})
    contract = RelationshipContract(
        left_on=("cid",), right_on=("cid",), cardinality=Cardinality.ONE_TO_MANY, duplicate_keys="allow",
    )
    result = call(
        cross_dataset_aggregate, customers, orders, contract,
        group_by=["region"], aggregations=[{"column": "amount", "fn": "sum", "name": "rev"}], fact_side="right",
    )
    show(
        "C007",
        f"sum={frame_sum(result.frame, 'rev')} input=1070 {rec(result.frame)} warn={result.warnings} "
        f"lim={result.limitations} recon={dict(result.reconciliation)} status={result.status}",
    )
    # variant: null key on the fact side, Int64 keys
    customers = pd.DataFrame({"cid": pd.Series([1, 2], dtype="Int64"), "region": ["N", "S"]})
    orders = pd.DataFrame({"cid": pd.Series([1, 2, pd.NA], dtype="Int64"), "amount": [30.0, 40.0, 1000.0]})
    result = call(
        cross_dataset_aggregate, customers, orders, contract,
        group_by=["region"], aggregations=[{"column": "amount", "fn": "sum", "name": "rev"}], fact_side="right",
    )
    show("C007", f"Int64null sum={frame_sum(result.frame, 'rev')} input=1070 {rec(result.frame)} warn={result.warnings} lim={result.limitations}")


# ---------------------------------------------------------------------------
# C008 join projection
# ---------------------------------------------------------------------------

def c008():
    def one(name, left, right, how="inner"):
        op = join_tables_operation(left_on=("k",), right_on=("k",), how=how)
        try:
            pandas_n = len(pd.merge(left, right, how=how, left_on="k", right_on="k"))
        except Exception as exc:
            pandas_n = f"EXC {type(exc).__name__}"
        try:
            result = apply_join(left, right, op, limits=TransformLimits(max_rows=1000))
            projected = result.metrics.get("projected_row_count")
            show("C008", f"{name} out={result.output_row_count} projected={projected} pandas={pandas_n} warn={result.warnings}")
        except Exception as exc:
            show("C008", f"{name} EXC {type(exc).__name__}: {str(exc)[:180]} pandas={pandas_n}")

    one("bool_int", pd.DataFrame({"k": [True, True, False], "v": [1, 2, 3]}), pd.DataFrame({"k": [1, 1, 0], "w": [4, 5, 6]}))
    one("int_int", pd.DataFrame({"k": [1, 1, 2], "v": [1, 2, 3]}), pd.DataFrame({"k": [1, 2], "w": [4, 5]}))
    one("Int64_int", pd.DataFrame({"k": pd.Series([1, 1, 2], dtype="Int64")}), pd.DataFrame({"k": [1, 2]}))
    one("cat_str", pd.DataFrame({"k": pd.Series(["a", "a", "b"], dtype="category")}), pd.DataFrame({"k": ["a", "b", "b"]}))
    one(
        "tz_naive",
        pd.DataFrame({"k": pd.to_datetime(["2024-01-01", "2024-01-02"]).tz_localize("UTC")}),
        pd.DataFrame({"k": pd.to_datetime(["2024-01-01", "2024-01-02"])}),
    )
    one("bool_bool", pd.DataFrame({"k": [True, False, True]}), pd.DataFrame({"k": [True, True]}))
    # composite keys, one mismatched family
    left = pd.DataFrame({"k": [1, 2], "k2": [True, False], "v": [1, 2]})
    right = pd.DataFrame({"k": [1, 2], "k2": [1, 0], "w": [3, 4]})
    try:
        op = join_tables_operation(left_on=("k", "k2"), right_on=("k", "k2"))
        result = apply_join(left, right, op, limits=TL)
        show("C008", f"composite out={result.output_row_count} proj={result.metrics.get('projected_row_count')}")
    except Exception as exc:
        show("C008", f"composite EXC {type(exc).__name__}: {str(exc)[:160]}")
    # many-to-many projection must equal merge (small)
    left = pd.DataFrame({"k": [1, 1, 1, 2], "v": range(4)})
    right = pd.DataFrame({"k": [1, 1, 2, 2], "w": range(4)})
    one("m2m", left, right)
    # nullable boolean vs bool
    one(
        "boolean_bool",
        pd.DataFrame({"k": pd.Series([True, False, pd.NA], dtype="boolean")}),
        pd.DataFrame({"k": [True, False]}),
    )


# ---------------------------------------------------------------------------
# C010 pivot observed combinations
# ---------------------------------------------------------------------------

def c010():
    frame = pd.DataFrame({"i": [1, 2, 3], "c": ["a", "b", "c"], "v": [1, 2, 3]})
    result = pivot(frame, {"index": ("i",), "columns": "c", "values": "v", "aggfunc": "sum"}, limits=TL)
    show("C010", f"n3 rows={len(result.frame)} cols={list(result.frame.columns)} {rec(result.frame)}")
    # variant: categorical column with an unused level must not invent a column of NaNs as data rows
    frame = pd.DataFrame({
        "i": pd.Series(["x", "x", "y"], dtype="category"),
        "c": pd.Series(pd.Categorical(["a", "b", "a"], categories=["a", "b", "z"])),
        "v": [1.0, 2.0, 3.0],
    })
    result = pivot(frame, {"index": ("i",), "columns": "c", "values": "v", "aggfunc": "sum"}, limits=TL)
    show("C010", f"cat rows={len(result.frame)} cols={list(result.frame.columns)} {rec(result.frame)}")
    # 0 and 1
    for name, data in (
        ("empty", pd.DataFrame({"i": [], "c": [], "v": []})),
        ("one", pd.DataFrame({"i": [1], "c": ["a"], "v": [5]})),
    ):
        try:
            result = pivot(data, {"index": ("i",), "columns": "c", "values": "v", "aggfunc": "sum"}, limits=TL)
            show("C010", f"{name} rows={len(result.frame)} {rec(result.frame)}")
        except Exception as exc:
            show("C010", f"{name} EXC {type(exc).__name__}: {str(exc)[:140]}")


# ---------------------------------------------------------------------------
# C012 forecast cutoff type
# ---------------------------------------------------------------------------

def c012():
    frame = pd.DataFrame({"t": list(range(1, 21)), "v": list(range(1, 21))})
    for cutoff in (9, "9", 9.0):
        try:
            result = forecast(frame, value_column="v", order_by="t", method="naive", horizon=1, train_cutoff=cutoff)
            show(
                "C012",
                f"cutoff={cutoff!r} train={result.training_row_count} status={result.status} "
                f"pred={rec(result.frame)} warn={result.warnings}",
            )
        except Exception as exc:
            show("C012", f"cutoff={cutoff!r} EXC {type(exc).__name__}: {str(exc)[:160]}")
    stamps = pd.date_range("2024-03-07", periods=10, freq="D", tz="Africa/Khartoum")
    frame = pd.DataFrame({"t": stamps, "v": np.arange(10, dtype=float)})
    for cutoff in (pd.Timestamp("2024-03-12"), pd.Timestamp("2024-03-12", tz="Africa/Khartoum")):
        try:
            result = forecast(frame, value_column="v", order_by="t", method="naive", horizon=1, train_cutoff=cutoff, frequency="day")
            show("C012", f"tzcut={cutoff!r} train={result.training_row_count} status={result.status} warn={result.warnings}")
        except Exception as exc:
            show("C012", f"tzcut={cutoff!r} EXC {type(exc).__name__}: {str(exc)[:180]}")


# ---------------------------------------------------------------------------
# Remaining numeric claims, compact
# ---------------------------------------------------------------------------

def rest_numeric():
    # C029 NUM-002 constant / tiny slope
    for name, values in (
        ("const", np.full(10, 5.0)),
        ("tiny", 1e-9 * np.arange(10)),
        ("offset", 1e9 + 100.0 * np.arange(10)),
        ("noise", np.array([0.3, 0.1 + 0.2, 0.3])),
    ):
        result = detect_trend(pd.DataFrame({"t": range(len(values)), "v": values}), value_column="v", order_by="t")
        slope = float(stats.linregress(np.arange(len(values)), values).slope)
        show("C029", f"{name} {rec(result.frame)} linregress={slope}")

    # C030 NUM-004 backtest MAE
    y = np.array([10, 12, 11, 14, 13, 15, 17, 16, 18, 20, 19, 22.0])
    oracle = float(np.mean(np.abs(y[1:] - y[:-1])))
    layouts = {
        "D": (pd.date_range("2023-01-01", periods=12, freq="D"), "day"),
        "Dnoon": (pd.date_range("2023-01-01 12:00", periods=12, freq="D"), "day"),
        "W-MON": (pd.date_range("2023-01-02", periods=12, freq="W-MON"), "week"),
        "MS": (pd.date_range("2023-01-01", periods=12, freq="MS"), "month"),
    }
    for name, (dates, freq) in layouts.items():
        try:
            result = backtest_forecast(
                pd.DataFrame({"t": dates, "v": y}), value_column="v", order_by="t",
                method="naive", horizon=1, frequency=freq,
            )
            show("C030", f"{name} valid={result.valid_evaluation_count} mae={result.mae} oracle={oracle:.5f} warn={result.warnings}")
        except Exception as exc:
            show("C030", f"{name} EXC {type(exc).__name__}: {str(exc)[:160]}")

    # C031 / C050 nonfinite percentage
    for base, comp in ((np.inf, 5), (np.inf, np.inf), (5, np.inf), (1e308, -1e308), ("100", 10), (b"100", 10), (True, False)):
        try:
            got = percentage_change(base, comp)
            show("C031", f"{base!r}->{comp!r} pct={got.percentage_change} status={got.percentage_status} abs={got.absolute_status}")
        except Exception as exc:
            show("C031", f"{base!r}->{comp!r} EXC {type(exc).__name__}: {str(exc)[:120]}")

    # C032 anomalies on a short spike
    for n in (8, 9, 10, 11):
        values = np.ones(n)
        values[-1] = 1000
        result = temporal_anomaly_candidates(
            pd.DataFrame({"t": range(n), "v": values}), value_column="v", order_by="t", min_observations=8,
        )
        show("C032", f"n={n} candidates={result.candidate_count} status={result.frame['anomaly_status'].unique().tolist()} warn={result.warnings}")

    # C025 / C028 all-missing group and unobserved category
    frame = pd.DataFrame({"k": ["a", "a", "b"], "v": [1.0, 2.0, np.nan]})
    result = apply_transform(frame, group_aggregate_operation(["k"], [{"column": "v", "fn": "sum", "name": "s"}]))
    show("C025", f"missing_group {rec(result.frame)} warn={result.warnings}")
    cats = pd.Series(pd.Categorical(["N", "N", "S"], categories=["N", "S", "W"]))
    frame = pd.DataFrame({"k": cats, "v": [1.0, 2.0, 5.0]})
    result = apply_transform(frame, group_aggregate_operation(["k"], [{"column": "v", "fn": "sum", "name": "s"}]))
    show("C028", f"cat {rec(result.frame)} groups={result.frame['k'].tolist()}")

    # C033 deterministic score
    from aidatasetkit.segmentation.api import deterministic_score

    frame = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, np.nan]})
    try:
        got = call(deterministic_score, frame, {"a": 1.0, "b": 1.0})
        show("C033", f"default {got['score'].tolist()}")
    except Exception as exc:
        show("C033", f"default EXC {type(exc).__name__}: {str(exc)[:140]}")
    try:
        got = call(deterministic_score, frame, {"a": 1.0, "b": 1.0}, missing="zero")
        show("C033", f"zero {got['score'].tolist()}")
    except Exception as exc:
        show("C033", f"zero EXC {type(exc).__name__}")

    # C034 segment inf / text
    frame = pd.DataFrame({"s": ["a", "a", "b", "b"], "v": [1.0, np.inf, 2.0, 4.0], "w": [1.0, 1, 1, 1]})
    for weighted in (False, True):
        result = compare_segments(
            frame, segment_column="s", segment_a="a", segment_b="b", value_columns=["v"],
            weighted=weighted, weight_column="w" if weighted else None,
        )
        row = result.frame.to_dict("records")[0]
        show("C034", f"w={weighted} a={row.get('a_value')} status={row.get('absolute_status')} warn={result.warnings}")
    text = pd.DataFrame({"s": ["a", "a", "b", "b"], "v": ["1,000", "2", "3", "5"]})
    result = compare_segments(text, segment_column="s", segment_a="a", segment_b="b", value_columns=["v"])
    show("C034", f"text {result.frame.to_dict('records')} warn={result.warnings}")

    # C035 ttest / mwu ties
    a = np.array([1.0, 1.0, 1.0])
    b = np.array([1.0, 1.0, 1.0])
    show("C035", f"ttest {ttest_independent(a, b).to_dict()}")
    show("C035", f"mwu {mann_whitney_u([1, 2, 2], [2, 2, 3]).to_dict()}")
    show("C035", f"mwu_ties {mann_whitney_u([1, 1, 1], [1, 1, 1]).to_dict()}")

    # C036 VIF constant
    frame = pd.DataFrame({"x": [1.0, 2, 3, 4], "k": [5.0, 5, 5, 5]})
    summary = multivariate_summary(frame)
    show("C036", f"vif={summary.to_dict() if hasattr(summary, 'to_dict') else summary} lim={getattr(summary, 'limitations', None)}")

    # C037 constant noise
    from aidatasetkit.statistics.guards import is_effectively_constant
    from aidatasetkit.transform.scaling import fit_table_scaler

    show("C037", f"noise_const={is_effectively_constant([0.3, 0.1 + 0.2])} tiny={is_effectively_constant([1e-20, 2e-20])}")
    try:
        scaler = fit_table_scaler(pd.DataFrame({"v": [0.3, 0.1 + 0.2]}), ["v"], method="standard")
        show("C037", f"scaler {scaler}")
    except Exception as exc:
        show("C037", f"scaler EXC {type(exc).__name__}: {str(exc)[:140]}")

    # C038 C039 weighted / composite
    from aidatasetkit.segmentation.api import composite_metric, weighted_metric

    for metric in ("mean", "median", "sum"):
        try:
            got = weighted_metric([1, 2, 100], [1, 1, 1], metric=metric)
            show("C038", f"{metric} {got.to_dict()}")
        except Exception as exc:
            show("C038", f"{metric} EXC {type(exc).__name__}: {str(exc)[:100]}")
    try:
        show("C038", f"neg {weighted_metric([1, 2], [1, -1]).to_dict()}")
    except Exception as exc:
        show("C038", f"neg EXC {type(exc).__name__}: {str(exc)[:120]}")
    try:
        show("C038", f"text {weighted_metric(['1,000', '2'], [1, 1]).to_dict()}")
    except Exception as exc:
        show("C038", f"text EXC {type(exc).__name__}: {str(exc)[:120]}")
    try:
        show("C039", f"nan {composite_metric({'a': np.nan, 'b': 1.0}, {'a': 1.0, 'b': 1.0}).to_dict()}")
    except Exception as exc:
        show("C039", f"nan EXC {type(exc).__name__}: {str(exc)[:120]}")
    try:
        show("C039", f"badreduce {composite_metric({'a': 1.0}, {'a': 1.0}, reduce='nope').to_dict()}")
    except Exception as exc:
        show("C039", f"badreduce EXC {type(exc).__name__}")

    # C046 margin on negative revenue
    frame = pd.DataFrame({
        "t": pd.to_datetime(["2024-01-05"]),
        "rev": [-100.0],
        "cost": [50.0],
    })
    result = financial_trend(frame, time_column="t", frequency="month", revenue_column="rev", cost_column="cost")
    show("C046", f"{rec(result.table)} warn={result.warnings}")

    # C048 inserted period count
    frame = pd.DataFrame({
        "t": pd.to_datetime(["2024-01-05", "2024-03-05"]),
        "v": [10.0, 30.0],
    })
    result = call(
        aggregate_by_period, frame, time_column="t", frequency="month",
        aggregations=[{"column": "v", "fn": "count", "name": "n"}, {"column": "v", "fn": "sum", "name": "s"}],
        missing_periods="insert",
    )
    show("C048", f"{rec(result.frame, 8)} warn={result.warnings}")

    # C049 ISO weeks
    from aidatasetkit.trends.types import PeriodSpec
    from aidatasetkit.trends.aggregate import assign_period_labels

    stamps = pd.to_datetime(["2023-12-26", "2024-01-01", "2024-01-02", "2024-01-08"])
    labels = assign_period_labels(stamps, PeriodSpec(frequency="week", week_anchor="MON"))
    show("C049", f"week_labels={labels.tolist()}")

    # C051 C052 bins
    from aidatasetkit.segmentation.api import assign_numeric_bins

    for name, frame, kwargs in (
        ("empty", pd.DataFrame({"v": []}), {}),
        ("allnan", pd.DataFrame({"v": [np.nan, np.nan]}), {}),
        ("text", pd.DataFrame({"v": ["a", "b"]}), {}),
        ("badlabels", pd.DataFrame({"v": [1.0, 2, 3, 4]}), {"bins": [0, 5], "labels": ["a", "b"]}),
        ("outside", pd.DataFrame({"v": [15.0, -1.0, np.nan]}), {"bins": [0, 10], "labels": ["ok"]}),
    ):
        try:
            got = assign_numeric_bins(frame, "v", **kwargs)
            show("C051", f"{name} {got.frame.to_dict('records') if hasattr(got, 'frame') else got}")
        except Exception as exc:
            show("C051", f"{name} EXC {type(exc).__name__}: {str(exc)[:140]}")

    # C056 percentile ordinal
    from aidatasetkit.segmentation.api import percentile_ranks

    data = np.array([3, 1, 4, 2], dtype=float)
    for method in ("average", "ordinal", "min", "bogus"):
        try:
            got = percentile_ranks(data, method=method)
            sci = None
            if method in ("average", "min", "max"):
                from scipy.stats import rankdata
                sci = (rankdata(data, method=method) / len(data) * 100).tolist()
            elif method == "ordinal":
                from scipy.stats import rankdata
                sci = (rankdata(data, method="ordinal") / len(data) * 100).tolist()
            show("C056", f"{method} lib={np.asarray(got).tolist()} scipy={sci}")
        except Exception as exc:
            show("C056", f"{method} EXC {type(exc).__name__}: {str(exc)[:120]}")

    # C019 association small expected
    frame = pd.DataFrame({"r": ["a"] * 18 + ["b"] * 2, "c": ["x"] * 17 + ["y"] + ["x"] * 2})
    result = categorical_association(frame, "r", "c", correction=False)
    _chi, _p, _dof, expected = stats.chi2_contingency(
        pd.crosstab(frame["r"], frame["c"]).to_numpy(), correction=False
    )
    show("C053", f"lim={result.limitations} min_expected={expected.min():.3f} n={len(frame)}")

    # C054 chunked sum — small exact sum, not a huge file
    try:
        from aidatasetkit.profiling.chunked import profile_delimited_chunks

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.csv"
            # 1 + 1e-16 many times is a classic fsum case; keep it tiny
            vals = ["1.0"] + ["1e-16"] * 20
            path.write_text("v\n" + "\n".join(vals) + "\n", encoding="utf-8")
            profile = profile_delimited_chunks(path, chunk_rows=7)
            col = profile.columns[0]
            oracle = float(np.sum(np.array([1.0] + [1e-16] * 20, dtype=np.float64)))
            fsum = float(np.fsum([1.0] + [1e-16] * 20))
            show("C054", f"sum={getattr(col, 'sum', None)} mean={getattr(col, 'mean', None)} oracle_sum={oracle} fsum={fsum} dir={[a for a in dir(col) if 'sum' in a or 'mean' in a]}")
    except Exception as exc:
        show("C054", f"EXC {type(exc).__name__}: {str(exc)[:200]}")

    # C055 dropped weights
    frame = pd.DataFrame({"s": ["a", "a", "b", "b"], "v": [10.0, 10, 10, 10], "w": [1.0, np.nan, 1.0, np.nan]})
    result = compare_segments(
        frame, segment_column="s", segment_a="a", segment_b="b", value_columns=["v"],
        weighted=True, weight_column="w",
    )
    show("C055", f"{result.frame.to_dict('records')} warn={result.warnings} metrics={dict(result.metrics)}")


# ---------------------------------------------------------------------------
# Privacy and truth class
# ---------------------------------------------------------------------------

def privacy():
    from aidatasetkit.evidence.agent_context import relationship_payload, result_payload
    from aidatasetkit.evidence.context_builder import (
        build_analytical_context,
        derive_relationship_kind,
        is_identifier_key,
        is_personal_key,
        looks_like_personal_value,
    )
    from aidatasetkit.evidence.context_types import AnalyticalKind

    secrets = {
        "email": "lina.synthetic@example.test",
        "phone": "249912345678",
        "nid": "12345678901",
        "name": "لينا أحمد",
        "short_phone": "5551234",
    }

    class Bag:
        def __init__(self, frame, evidence=None):
            self.frame = frame
            self._evidence = evidence or {"operation_id": "probe"}

        def to_dict(self):
            return dict(self._evidence)

    def blob_has(payload, secret):
        text = json.dumps(payload, default=str, ensure_ascii=False)
        return secret in text

    # name matrix
    names = [
        "email", "e_mail", "E-Mail", "courriel", "gsm", "mobile", "msisdn",
        "nid", "national_id", "واتساب", "ايميل", "هاتف", "اسم", "customer_name",
        "revenue", "qty", "notes",
    ]
    for name in names:
        show("C005", f"key {name!r} personal={is_personal_key(name)} ident={is_identifier_key(name)}")

    frame = pd.DataFrame({
        "email": [secrets["email"]],
        "e_mail": [secrets["email"]],
        "courriel": [secrets["email"]],
        "gsm": [int(secrets["phone"])],
        "revenue": [12.5, 249912345678],
        "qty": [1.0, 2.0],
        "notes": [f"call {secrets['phone']} now"],
        "واتساب": [secrets["phone"]],
        "اسم": [secrets["name"]],
        "nid": [int(secrets["nid"])],
    })
    # result_payload is row-aligned; use one row variants separately
    for column, value in (
        ("email", secrets["email"]),
        ("e_mail", secrets["email"]),
        ("E-Mail", secrets["email"]),
        ("courriel", secrets["email"]),
        ("mobile", secrets["phone"]),
        ("gsm", int(secrets["phone"])),
        ("msisdn", secrets["phone"]),
        ("nid", int(secrets["nid"])),
        ("national_id", secrets["nid"]),
        ("واتساب", secrets["phone"]),
        ("ايميل", secrets["email"]),
        ("هاتف", secrets["phone"]),
        ("اسم", secrets["name"]),
        ("notes", f"reach me at {secrets['email']}"),
        ("revenue", 249912345678),
        ("qty", 3.5),
        ("short_phone_col", int(secrets["short_phone"])),
    ):
        one = pd.DataFrame({column: [value]})
        payload = result_payload(Bag(one, {"operation_id": "probe", "echo": value if not isinstance(value, str) else "x"}))
        leaked = []
        for secret in secrets.values():
            if blob_has(payload, secret):
                leaked.append(secret)
        show("C005", f"col {column!r} leaked={leaked} treat={payload.get('result_privacy', {}).get('column_treatment')}")

    # mixed measure: a real quantity beside an 11-digit id
    mixed = pd.DataFrame({"revenue": [12.5, float(secrets["nid"])]})
    payload = result_payload(Bag(mixed))
    show("C005", f"mixed_revenue leaked_nid={blob_has(payload, secrets['nid'])} rows={payload['results']} treat={payload['result_privacy']['column_treatment']}")

    # sentence phone inside a text column (should redact as non-numeric) and inside a value-key of a mapping
    ctx = build_analytical_context(statistics={
        "values": [1, 2, 3],
        "min_value": "2024-01-01",
        "note": f"mail {secrets['email']} phone {secrets['phone']}",
        "courriel": secrets["email"],
        "mean": 3.5,
        "customer_email": secrets["email"],
    })
    section = ctx.sections["statistics"]
    text = json.dumps(section.to_dict(), ensure_ascii=False, default=str)
    show(
        "C005",
        "mapping "
        + " ".join(
            f"{key}={secrets[key] in text}" for key in ("email", "phone")
        )
        + f" date_kept={'2024-01-01' in text} mean_kept={'3.5' in text} values_kept={'1' in text} lim={section.limitations}",
    )

    # AI-001 / AI-006 truth class
    empty_kind = derive_relationship_kind({})
    forged = derive_relationship_kind({"blob": {"kind": "relationship_validation", "status": "verified"}})
    candidate = derive_relationship_kind({"candidates": [{"kind": "candidate_relationship", "score": 0.4}]})
    both = derive_relationship_kind({
        "candidates": [{"kind": "candidate_relationship"}],
        "notes": [{"kind": "relationship_validation", "status": "verified"}],
    })
    show("C004", f"empty={empty_kind} forged={forged} candidate={candidate} both={both}")

    ctx = build_analytical_context(relationships={})
    show("C004", f"builder_empty kind={ctx.sections['relationships'].kind}")
    ctx = build_analytical_context(relationships={"candidates": [{"left": "a", "right": "b"}]})
    show("C004", f"builder_candidates kind={ctx.sections['relationships'].kind} payload_kind_field_ignored")
    ctx = build_analytical_context(relationships={"blob": {"kind": "relationship_validation", "status": "verified"}})
    show("C004", f"builder_forged kind={ctx.sections['relationships'].kind}")
    ctx = build_analytical_context(
        forecasts={"point": 1.0},
        relationships={"candidates": [{"kind": "candidate_relationship"}]},
        section_kind={"forecasts": AnalyticalKind.OBSERVED_FACT, "relationships": AnalyticalKind.VERIFIED_RELATIONSHIP},
    )
    show(
        "C042",
        f"override forecasts={ctx.sections['forecasts'].kind} relationships={ctx.sections['relationships'].kind} warn={ctx.warnings}",
    )

    # real validation vs empty frames
    left = pd.DataFrame({"id": [1, 2]})
    right = pd.DataFrame({"id": [1, 1], "v": [3, 4]})
    contract = RelationshipContract(
        left_on=("id",), right_on=("id",), cardinality=Cardinality.ONE_TO_MANY, duplicate_keys="allow",
    )
    from aidatasetkit.evidence.agent_context import DeclaredRelationship

    payload, kind = relationship_payload(
        {"customers": left, "orders": right},
        [DeclaredRelationship("customers", "orders", contract)],
        discover=False,
    )
    show("C004", f"real_validated kind={kind} statuses={[item.get('status') for item in payload['verified']]}")
    payload, kind = relationship_payload(
        {"a": left.iloc[0:0], "b": right.iloc[0:0]},
        [DeclaredRelationship("a", "b", contract)],
        discover=False,
    )
    show("C044", f"empty_frames kind={kind} unverifiable={len(payload['unverifiable'])} verified={len(payload['verified'])}")

    # non-finite count
    result = compare_segments(
        pd.DataFrame({"s": ["a", "b"], "v": [np.nan, 1.0]}),
        segment_column="s", segment_a="a", segment_b="b", value_columns=["v"],
    )
    payload = result_payload(result)
    show("C043", f"non_finite={payload['non_finite_cells']} rows={payload['results']}")

    # NEW-PRIV-002 dashboard group key — if the symbol exists
    try:
        from aidatasetkit.visualization.dashboard import panel_from_temporal

        temporal = aggregate_by_period(
            pd.DataFrame({
                "t": pd.to_datetime(["2024-01-01", "2024-01-02"]),
                "phone": ["249912345678", "249900000000"],
                "v": [1.0, 2.0],
            }),
            time_column="t", frequency="month",
            aggregations=[{"column": "v", "fn": "sum", "name": "v"}],
            group_by=["phone"],
        )
        panel = panel_from_temporal(temporal)
        text = json.dumps(panel.to_dict() if hasattr(panel, "to_dict") else panel.__dict__, default=str)
        show("C023", f"phone_in_panel={secrets['phone'] in text}")
    except Exception as exc:
        show("C023", f"EXC {type(exc).__name__}: {str(exc)[:180]}")


# ---------------------------------------------------------------------------
# Ingestion: dimension lie, record limits, snapshot allocation, zip ratio
# ---------------------------------------------------------------------------

def _xlsx(path: Path, sheet_xml: str):
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
</Types>"""
    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>"""
    wb_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
</Relationships>"""
    workbook = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>"""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", rels)
        archive.writestr("xl/workbook.xml", workbook)
        archive.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        archive.writestr("xl/worksheets/sheet1.xml", sheet_xml)


def _sheet(rows_xml: str, dimension: str | None):
    dim = f'<dimension ref="{dimension}"/>' if dimension else ""
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
{dim}
<sheetData>{rows_xml}</sheetData>
</worksheet>"""


def _cell(ref, value, kind="n"):
    if kind == "s":
        return f'<c r="{ref}" t="inlineStr"><is><t>{value}</t></is></c>'
    return f'<c r="{ref}"><v>{value}</v></c>'


def ingestion():
    from aidatasetkit.ingestion.loader import load_table

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rows = "".join(
            f'<row r="{i}">{_cell(f"A{i}", "h1" if i == 1 else i, "s" if i == 1 else "n")}'
            f'{_cell(f"B{i}", "h2" if i == 1 else i * 10, "s" if i == 1 else "n")}</row>'
            for i in range(1, 6)
        )
        forged = root / "forged.xlsx"
        _xlsx(forged, _sheet(rows, "A1:B2"))
        try:
            loaded = load_table(forged)
            show("C001", f"forged_dim shape={loaded.frame.shape} cols={list(loaded.frame.columns)} warn={loaded.warnings}")
        except Exception as exc:
            show("C001", f"forged_dim EXC {type(exc).__name__}: {str(exc)[:160]}")

        dropped = root / "dropcol.xlsx"
        _xlsx(dropped, _sheet(rows, "A1:A5"))
        try:
            loaded = load_table(dropped)
            show("C001", f"forged_cols shape={loaded.frame.shape} cols={list(loaded.frame.columns)} warn={loaded.warnings}")
        except Exception as exc:
            show("C001", f"forged_cols EXC {type(exc).__name__}: {str(exc)[:160]}")

        nodim = root / "nodim.xlsx"
        _xlsx(nodim, _sheet(rows, None))
        try:
            loaded = load_table(nodim)
            show("C001", f"no_dimension shape={loaded.frame.shape} warn={loaded.warnings}")
        except Exception as exc:
            show("C001", f"no_dimension EXC {type(exc).__name__}: {str(exc)[:160]}")

        # shared string + second sheet ignored when sheet named; inline already covered
        # ratio lie: central-directory uncompressed size patched, payload stays tiny
        honest = root / "tiny.xlsx"
        _xlsx(honest, _sheet(rows, "A1:B5"))
        blob = bytearray(honest.read_bytes())
        # patch every uncompressed-size uint32 that equals the real sheet size upward
        # simpler: rebuild with ZipInfo.file_size lie via a raw central-directory edit of the largest member
        info = zipfile.ZipFile(honest).infolist()
        target = max(info, key=lambda m: m.file_size)
        real = target.file_size
        lied = root / "ratio.xlsx"
        _patch_uncompressed(honest, lied, target.filename, 2_000_000)
        try:
            loaded = load_table(lied, limits=IngestionLimits(max_source_bytes=64_000))
            show("C002", f"ratio_lie LOADED shape={loaded.frame.shape} declared_was={real}")
        except Exception as exc:
            show("C002", f"ratio_lie EXC {type(exc).__name__}: {str(exc)[:180]}")

        # long field in csv vs json
        big = "x" * 50
        csv_path = root / "wide.csv"
        csv_path.write_text(f"a\n{big}\n", encoding="utf-8")
        limits = IngestionLimits(max_field_length=10, max_source_bytes=10_000)
        try:
            load_table(csv_path, limits=limits)
            show("C040", "csv long LOADED")
        except Exception as exc:
            show("C040", f"csv EXC {type(exc).__name__}")
        json_path = root / "wide.json"
        json_path.write_text(json.dumps([{"a": big}]), encoding="utf-8")
        try:
            load_table(json_path, limits=limits)
            show("C040", "json long LOADED")
        except Exception as exc:
            show("C040", f"json EXC {type(exc).__name__}: {str(exc)[:120]}")
        xml_path = root / "rows.xml"
        xml_path.write_text(
            "<table><row><a>1</a></row><row><a>2</a></row><row><a>3</a></row></table>",
            encoding="utf-8",
        )
        try:
            loaded = load_table(xml_path, limits=IngestionLimits(max_records=2))
            show("C020", f"xml LOADED rows={len(loaded.frame)}")
        except Exception as exc:
            show("C020", f"xml EXC {type(exc).__name__}: {str(exc)[:140]}")
        yaml_path = root / "rows.yaml"
        yaml_path.write_text("- a: 1\n- a: 2\n- a: 3\n- a: 4\n", encoding="utf-8")
        try:
            loaded = load_table(yaml_path, limits=IngestionLimits(max_records=2))
            show("C021", f"yaml LOADED rows={len(loaded.frame)}")
        except Exception as exc:
            show("C021", f"yaml EXC {type(exc).__name__}: {str(exc)[:140]}")

        # field_size_limit global not sticky
        before = csv.field_size_limit()
        try:
            load_table(csv_path, limits=limits)
        except Exception:
            pass
        after = csv.field_size_limit()
        show("C019", f"field_size_limit before={before} after={after} unchanged={before==after}")

        # snapshot does not allocate the whole cap
        small = root / "small.csv"
        small.write_text("a\n1\n", encoding="utf-8")
        import os
        rss0 = _rss()
        try:
            load_table(small, limits=IngestionLimits(max_source_bytes=32 * 1024 * 1024))
            rss1 = _rss()
            show("C045", f"rss_delta_kb={rss1 - rss0}")
        except Exception as exc:
            show("C045", f"EXC {type(exc).__name__}: {exc}")

        # parquet / feather budget
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
            import pyarrow.feather as feather

            table = pa.table({"v": np.arange(50_000, dtype=np.int64)})
            pq_path = root / "wide.parquet"
            pq.write_table(table, pq_path, compression="zstd")
            try:
                loaded = load_table(pq_path, limits=IngestionLimits(max_source_bytes=2_000))
                show("C003", f"parquet LOADED rows={len(loaded.frame)} file={pq_path.stat().st_size}")
            except Exception as exc:
                show("C003", f"parquet EXC {type(exc).__name__}: {str(exc)[:160]}")
            ft_path = root / "wide.feather"
            feather.write_feather(table, ft_path, compression="zstd")
            try:
                loaded = load_table(ft_path, limits=IngestionLimits(max_source_bytes=2_000, max_rows=10))
                show("C003", f"feather LOADED rows={len(loaded.frame)} file={ft_path.stat().st_size}")
            except Exception as exc:
                show("C003", f"feather EXC {type(exc).__name__}: {str(exc)[:160]}")
        except Exception as exc:
            show("C003", f"pyarrow EXC {type(exc).__name__}: {exc}")


def _patch_uncompressed(src: Path, dest: Path, member: str, declared: int):
    """Rewrite one member's central-directory uncompressed size. Payload unchanged."""
    blob = bytearray(src.read_bytes())
    # local + central: search the filename and patch the uncompressed field 8 bytes before the name
    # ZIP central directory header signature PK\x01\x02, uncompressed size at +24
    signature = b"PK\x01\x02"
    name = member.encode()
    start = 0
    patched = 0
    while True:
        at = blob.find(signature, start)
        if at < 0:
            break
        name_len = int.from_bytes(blob[at + 28:at + 30], "little")
        name_at = at + 46
        if blob[name_at:name_at + name_len] == name:
            blob[at + 24:at + 28] = int(declared).to_bytes(4, "little")
            patched += 1
        start = at + 4
    if patched != 1:
        raise RuntimeError(f"patched {patched} central headers for {member}")
    dest.write_bytes(blob)


def _rss() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    return -1


def main():
    steps = [c016, c011, c013, c014, c015, c009, c007, c008, c010, c012, rest_numeric, privacy, ingestion]
    for step in steps:
        print(f"\n## {step.__name__}")
        try:
            step()
        except Exception:
            traceback.print_exc()


if __name__ == "__main__":
    main()
