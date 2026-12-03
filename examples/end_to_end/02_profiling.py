"""Profile a table and check data quality."""

from _data import customers

from aidatasetkit.profiling import DataProfiler, DataQualityInspector

frame = customers()
frame.loc[[0, 1, 2], "monthly_spend"] = None
frame.loc[3, "region"] = ""

profile = DataProfiler().profile(frame)
spend = {c.name: c for c in profile.column_profiles}["monthly_spend"]
print("rows", profile.row_count, "missing spend", spend.missing_count)
assert spend.missing_count == 3

quality = DataQualityInspector().inspect(frame, profile=profile, target="churn",
                                         id_column="customer_id")
codes = sorted({issue.code for issue in quality.issues})
print("quality issues:", codes)
assert "missing_values" in codes and "empty_strings" in codes
