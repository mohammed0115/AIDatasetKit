"""RV4-001: facade statistics() drops one numeric column when labels share text.

Expected: two summaries. Column 0 has mean 2. Column "0" has mean 20.
Observed: one key, "0", whose mean is 20. The integer column is gone.
"""
import aidatasetkit
import pandas as pd

print("FILE", aidatasetkit.__file__)
from aidatasetkit.facade import AIDataFacade

frame = pd.DataFrame({0: [1.0, 2.0, 3.0], "0": [10.0, 20.0, 30.0]})
stats = AIDataFacade(task="clustering").load(frame).statistics()
print("EXPECTED_KEYS", [0, "0"])
print("EXPECTED_MEANS", {0: 2.0, "0": 20.0})
print("OBSERVED_KEYS", list(stats))
print("OBSERVED_MEANS", {key: stats[key].mean for key in stats})
