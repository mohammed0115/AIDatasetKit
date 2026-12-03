"""PV-30 analogue for the R2-B modules: same input -> same bytes across processes
with PYTHONHASHSEED 0 vs 12345 (d2_leakage_determinism.py cannot be pointed at
this worktree: its child runs with -I and a hard-coded review checkout path)."""
import hashlib
import json
import os
import subprocess
import sys

CHILD = r'''
import hashlib, json
import numpy as np, pandas as pd
from aidatasetkit.trends import (detect_trend, seasonality_indicators, temporal_anomaly_candidates,
    compare_periods, period_over_period, backtest_forecast)
rng = np.random.default_rng(3)
d = pd.DataFrame({"g": np.repeat(["a", "b"], 24), "t": np.tile(pd.date_range("2022-01-01", periods=24, freq="MS"), 2),
                  "v": rng.normal(100, 10, 48)})
d.loc[[5, 30], "v"] = np.nan
p = d.assign(period=d["t"].dt.strftime("%Y-%m"))
parts = [
    detect_trend(d, value_column="v", order_by="t", group_by=["g"]),
    seasonality_indicators(d, value_column="v", order_by="t", group_by=["g"], seasonal_period=12),
    temporal_anomaly_candidates(d, value_column="v", order_by="t", group_by=["g"]),
    compare_periods(p, value_column="v", baseline_period="2022-01", comparison_period="2023-01", group_by=["g"]),
    period_over_period(p.drop(columns="t"), value_column="v", frequency="month", group_by=["g"]),
    backtest_forecast(d[d.g == "a"].assign(v=np.arange(24.0) % 5), value_column="v", order_by="t", method="naive", frequency="month"),
]
blob = "".join(json.dumps(r.to_dict(), sort_keys=True, default=str) + r.frame.to_csv() for r in parts)
print(hashlib.sha256(blob.encode()).hexdigest())
'''
digests = []
for seed in ("0", "12345"):
    env = dict(os.environ, PYTHONHASHSEED=seed)
    out = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True, text=True, timeout=120, check=False)
    if out.returncode: print(out.stderr[-2000:]); sys.exit(1)
    digests.append(out.stdout.strip())
    print("PYTHONHASHSEED", seed, digests[-1])
print("PV-30 (R2-B modules):", "MATCH" if digests[0] == digests[1] else "MISMATCH")
