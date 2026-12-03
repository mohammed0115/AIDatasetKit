"""G3-16 source immutability (EVIDENCE_NOT_FILE_LINKED): call public entry points across layers and check
the caller's frame is unchanged (values, dtypes, index, column order, attrs). Oracle: a deep copy taken
before the call compared with pandas.testing.assert_frame_equal(check_exact=True)."""
import copy, warnings
import numpy as np, pandas as pd
from pandas.testing import assert_frame_equal

def base():
    rng = np.random.default_rng(7)
    n = 60
    return pd.DataFrame({
        "t": pd.date_range("2024-01-01", periods=n, freq="D"),
        "region": pd.Categorical(rng.choice(["N", "S"], n)),
        "name": rng.choice(["أحمد", "Mona", ""], n).astype(object),
        "v": rng.normal(10, 2, n),
        "w": np.where(np.arange(n) % 7 == 0, np.nan, rng.normal(5, 1, n)),
        "y": (np.arange(n) % 2).astype(int),
        "flag": np.arange(n) % 3 == 0,
    })

from aidatasetkit.profiling import DataProfiler, DataQualityInspector
from aidatasetkit.ingestion import load_table
from aidatasetkit.statistics import multivariate_summary, categorical_association
from aidatasetkit import transform as T, trends as R, segmentation as S
from aidatasetkit.contracts import discover_relationships, check_dataset_schema_compatibility
from aidatasetkit.evidence import build_analytical_context
from aidatasetkit import AIDataFacade

calls = {
    "DataProfiler.profile": lambda f: DataProfiler().profile(f),
    "DataQualityInspector.inspect": lambda f: DataQualityInspector().inspect(f, target="y"),
    "load_table(frame)": lambda f: load_table(f),
    "multivariate_summary": lambda f: multivariate_summary(f[["v", "w"]]) if False else multivariate_summary(f, columns=["v", "w"]),
    "categorical_association": lambda f: categorical_association(f, "region", "y"),
    "apply_transform(fill_missing)": lambda f: T.apply_transform(f, T.fill_missing_operation(["w"], strategy="constant", value=0.0)),
    "apply_transform(group_aggregate)": lambda f: T.apply_transform(f, T.group_aggregate_operation(("region",), [{"column": "v", "fn": "sum", "name": "s"}])),
    "fit_table_scaler": lambda f: T.fit_table_scaler(f, ["v"], method="standard"),
    "aggregate_by_period": lambda f: R.aggregate_by_period(f, time_column="t", frequency="week", aggregations=[{"column": "v", "fn": "sum", "name": "s"}]),
    "detect_trend": lambda f: R.detect_trend(f, value_column="v", order_by="t"),
    "rolling_metrics": lambda f: R.rolling_metrics(f, value_column="v", order_by="t", window=3),
    "forecast": lambda f: R.forecast(f, value_column="v", order_by="t", method="naive", horizon=2, train_cutoff=f["t"].iloc[40], frequency="day"),
    "compare_segments": lambda f: R.compare_segments(f, segment_column="region", segment_a="N", segment_b="S", value_columns=["v"]),
    "assign_numeric_bins": lambda f: S.assign_numeric_bins(f, "v"),
    "assign_rule_segments": lambda f: S.assign_rule_segments(f, [{"name": "hi", "column": "v", "op": "gt", "value": 10}]),
    "percentile_ranks": lambda f: S.percentile_ranks(f["v"]),
    "scale_frame": lambda f: S.scale_frame(f, ["v"]),
    "discover_relationships": lambda f: discover_relationships({"a": f, "b": f[["y", "v"]]}),
    "schema_compat": lambda f: check_dataset_schema_compatibility(f, f[["y", "v"]], left_on=["y"], right_on=["y"]),
    "build_analytical_context": lambda f: build_analytical_context(statistics=multivariate_summary(f, columns=["v", "w"]), segments=S.assign_numeric_bins(f, "v")),
    "facade load+quality": lambda f: (lambda a: (a.load(f), a.check_quality()))(AIDataFacade(target="y")),
}
for name, fn in calls.items():
    f = base(); f.attrs["source"] = "probe"; before = copy.deepcopy(f)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fn(f)
        status = "called"
    except Exception as e:
        status = f"raised {type(e).__name__}: {str(e)[:70]}"
    try:
        assert_frame_equal(f, before, check_exact=True); assert f.attrs == before.attrs
        same = "UNCHANGED"
    except AssertionError as e:
        same = "MUTATED " + str(e).splitlines()[0][:80]
    print(f"{name:32s} {same:10s} ({status})")
