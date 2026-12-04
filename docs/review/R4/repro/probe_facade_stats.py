"""Facade statistics() keyed by str(column). Synthetic data only."""
import aidatasetkit
import pandas as pd

print("FILE", aidatasetkit.__file__)
from aidatasetkit.facade import AIDataFacade

frame = pd.DataFrame({0: [1.0, 2.0, 3.0], "0": [10.0, 20.0, 30.0]})
session = AIDataFacade(task="clustering")
session.load(frame)
stats = session.statistics()
print("KEYS", [(type(key).__name__, key) for key in stats])
for key, summary in stats.items():
    print(key, "MEAN", getattr(summary, "mean", None), "N", getattr(summary, "count", None))
