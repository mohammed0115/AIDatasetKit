"""Empty / 1-row / all-NaN / unusual-dtype frames through public APIs. Flags non-library exceptions."""
import warnings, decimal, tempfile, pathlib, numpy as np, pandas as pd
from aidatasetkit.core import AIDatasetKitError
warnings.simplefilter("error")  # the project's own CI treats warnings as errors
def T(name, fn):
    try:
        r=fn(); print(f"OK    {name}: {type(r).__name__}")
    except AIDatasetKitError as e: print(f"LIB   {name}: {type(e).__name__}")
    except Exception as e: print(f"RAW   {name}: {type(e).__module__}.{type(e).__name__}: {str(e)[:110]}")
from aidatasetkit.profiling import DataProfiler, DataQualityInspector
from aidatasetkit.statistics import StatisticsEngine, build_eda_report, categorical_association, correlation, ttest_independent
from aidatasetkit.ingestion import load_table
from aidatasetkit.trends import aggregate_by_period, detect_trend, forecast
from aidatasetkit.segmentation import assign_numeric_bins
frames={
 "empty0rows":pd.DataFrame({"a":pd.Series([],dtype="float64"),"b":pd.Series([],dtype="object")}),
 "nocols":pd.DataFrame(),
 "onerow":pd.DataFrame({"a":[1.0],"b":["x"],"t":pd.to_datetime(["2024-01-01"])}),
 "allnan":pd.DataFrame({"a":[np.nan]*5,"b":[None]*5,"t":pd.to_datetime([None]*5)}),
 "boolcol":pd.DataFrame({"a":[True,False,True,True],"b":[1.0,2,3,4]}),
 "category":pd.DataFrame({"a":pd.Categorical(["x","y","x","y"]),"b":[1.0,2,3,4]}),
 "Int64null":pd.DataFrame({"a":pd.array([1,None,3,4],dtype="Int64"),"b":[1.0,2,3,4]}),
 "Decimal":pd.DataFrame({"a":[decimal.Decimal("1.5"),decimal.Decimal("2.5"),decimal.Decimal("3"),decimal.Decimal("4")],"b":[1.0,2,3,4]}),
 "objmixed":pd.DataFrame({"a":[1,"x",2.5,None],"b":[1.0,2,3,4]}),
 "boolean_nullable":pd.DataFrame({"a":pd.array([True,None,False,True],dtype="boolean"),"b":[1.0,2,3,4]}),
 "timedelta":pd.DataFrame({"a":pd.to_timedelta([1,2,3,4],unit="D"),"b":[1.0,2,3,4]}),
 "tz_aware":pd.DataFrame({"t":pd.date_range("2024-01-01",periods=4,tz="UTC"),"b":[1.0,2,3,4]}),
}
for fn,df in frames.items():
    T(f"{fn}/profile",lambda:DataProfiler().profile(df))
    T(f"{fn}/inspect",lambda:DataQualityInspector().inspect(df))
    T(f"{fn}/load_table",lambda:load_table(df))
    if "b" in df and df["b"].dtype!=object or fn=="allnan":
        pass
    for c in df.columns:
        if df[c].dtype.kind in "fiu" or str(df[c].dtype) in ("Int64",):
            T(f"{fn}/StatsEngine({c})",lambda:StatisticsEngine(df[c]).describe())
    T(f"{fn}/eda_report",lambda:build_eda_report(DataProfiler().profile(df)))
# facade end-to-end
from aidatasetkit import AIDataFacade
def facade(df,target):
    f=AIDataFacade(target=target); f.load(df); f.check_quality(); return f.verdict
for fn,df in frames.items():
    for tgt in df.columns[:1]:
        T(f"{fn}/facade_quality(target={tgt})",lambda:facade(df,tgt))
# trends
ts=pd.DataFrame({"t":pd.to_datetime([]),"v":pd.Series([],dtype=float)})
T("empty/aggregate_by_period",lambda:aggregate_by_period(ts,time_column="t",frequency="month",aggregations=[{"column":"v","fn":"sum","name":"s"}]))
one=pd.DataFrame({"t":pd.to_datetime(["2024-01-05"]),"v":[1.0]})
T("one/aggregate_by_period",lambda:aggregate_by_period(one,time_column="t",frequency="month",aggregations=[{"column":"v","fn":"sum","name":"s"}]))
T("one/detect_trend",lambda:detect_trend(one,value_column="v",order_by="t"))
T("empty/detect_trend",lambda:detect_trend(ts,value_column="v",order_by="t"))
allnan=pd.DataFrame({"t":pd.date_range("2024-01-01",periods=6,freq="D"),"v":[np.nan]*6})
T("allnan/detect_trend",lambda:detect_trend(allnan,value_column="v",order_by="t"))
T("allnan/aggregate_by_period",lambda:aggregate_by_period(allnan,time_column="t",frequency="day",aggregations=[{"column":"v","fn":"sum","name":"s"}]))
T("allnan/forecast",lambda:forecast(allnan,value_column="v",order_by="t",method="naive",horizon=2,train_cutoff="2024-01-04"))
T("empty/forecast",lambda:forecast(ts,value_column="v",order_by="t",method="naive",horizon=2,train_cutoff="2024-01-04"))
T("empty/assign_numeric_bins",lambda:assign_numeric_bins(frames["empty0rows"],"a"))
T("onerow/assign_numeric_bins",lambda:assign_numeric_bins(frames["onerow"],"a"))
T("allnan/assign_numeric_bins",lambda:assign_numeric_bins(frames["allnan"],"a"))
T("empty/correlation",lambda:correlation([],[]))
T("one/correlation",lambda:correlation([1.0],[2.0]))
T("empty/ttest",lambda:ttest_independent([],[]))
T("empty/cat_assoc",lambda:categorical_association(frames["empty0rows"],"b","b"))
# CLI on header-only and 1-row CSV
from aidatasetkit.cli.main import main
tmp=pathlib.Path(tempfile.mkdtemp())
(tmp/"h.csv").write_text("a,b\n",encoding="utf-8"); (tmp/"o.csv").write_text("a,b\n1,x\n",encoding="utf-8"); (tmp/"n.csv").write_text("a,b\n,\n,\n",encoding="utf-8")
for nm in ("h","o","n"):
    def run(nm=nm):
        rc=main(["audit",str(tmp/f"{nm}.csv"),"--output",str(tmp/f"out_{nm}"),"--fail-on","never"]); return rc
    T(f"cli_audit/{nm}.csv",run)
