"""RV4-003: chart category counts merge values 0 and "0".

Expected: three labels, counts 2, 2 and 1.
Observed: labels ['0', '1'] with counts [4, 1]. No warning.
"""
import aidatasetkit
import pandas as pd

print("FILE", aidatasetkit.__file__)
from aidatasetkit.visualization.preparation import ChartPreparer

labels, counts, folded, total = ChartPreparer()._category_counts(
    pd.Series([0, "0", 0, "0", 1])
)
print("EXPECTED_LABELS", ["0", "0", "1"])
print("EXPECTED_COUNTS", [2, 2, 1])
print("OBSERVED_LABELS", labels)
print("OBSERVED_COUNTS", counts)
print("FOLDED", folded, "TOTAL", total)
