"""Datetime units and a tiny forest. Synthetic data only."""
import aidatasetkit
import numpy as np
import pandas as pd

print("FILE", aidatasetkit.__file__)
from aidatasetkit.profiling.datetime import summarize_datetime

base = pd.Series(pd.to_datetime(["2020-01-01", "NaT", "2020-01-03"]))
for unit in ("s", "ms", "us", "ns"):
    series = base.astype(f"datetime64[{unit}]")
    aware = series.dt.tz_localize("UTC")
    for label, values in ((unit, series), (unit + "-utc", aware)):
        summary = summarize_datetime(values, expected_cadence=None)
        print(
            label,
            summary.distinct_valid_count,
            summary.duplicate_timestamp_count,
            summary.missing_count,
            str(summary.minimum),
            values.array.view("i8").tolist(),
        )

from aidatasetkit.models.classification.forest import (
    ExtraTreesClassifierStrategy,
    RandomForestClassifierStrategy,
)
from aidatasetkit.models.regression.forest import (
    ExtraTreesRegressorStrategy,
    RandomForestRegressorStrategy,
)

print(
    "SHARED_REG",
    RandomForestRegressorStrategy.capabilities is ExtraTreesRegressorStrategy.capabilities,
)
print(
    "SHARED_CLF",
    RandomForestClassifierStrategy.capabilities is ExtraTreesClassifierStrategy.capabilities,
)
rng = np.random.default_rng(0)
x = rng.normal(size=(24, 2))
y = (x[:, 0] + x[:, 1]).astype(float)
strategy = RandomForestRegressorStrategy()
model = strategy.build(n_estimators=4, max_depth=3, random_state=0)
model.fit(x, y)
print("PRED", np.round(model.predict(x[:4]), 8).tolist())
