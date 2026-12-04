"""Tiny trend identity check. Synthetic series only."""
import aidatasetkit
import pandas as pd

print("FILE", aidatasetkit.__file__)
from aidatasetkit.trends import detect_trend

frame = pd.DataFrame(
    {
        "t": pd.date_range("2020-01-01", periods=5, freq="D", tz="UTC"),
        "y": [1.0, float("nan"), 3.0, 4.0, 5.0],
    }
)
result = detect_trend(frame, value_column="y", order_by="t")
print("DIR", result.direction if hasattr(result, "direction") else result)
print("SLOPE", getattr(result, "slope", None))
print(result)
