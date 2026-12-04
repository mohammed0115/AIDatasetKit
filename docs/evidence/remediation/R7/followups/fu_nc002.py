"""R7 follow-up for nc002_forecast_cutoff_type (aborted at cutoff '9'): every case runs alone.
Oracle: hand arithmetic - cutoff 9 on order_by 1..20 -> 9 training rows, naive forecast 9.0;
tz-aware stamps 2024-03-07.. with inclusive cutoff 2024-03-12 -> 6 rows; or a refusal."""
import numpy as np, pandas as pd
from aidatasetkit.trends import forecast
df = pd.DataFrame({"i": range(1, 21), "v": np.arange(1, 21, dtype=float)})
for cutoff in (9, 9.0, "9", np.int64(9)):
    try:
        r = forecast(df, value_column="v", order_by="i", method="naive", horizon=2, train_cutoff=cutoff)
        print(f"int order_by cutoff={cutoff!r}: training_rows={r.training_row_count} (oracle 9) forecast={r.frame['forecast_value'].tolist()} (oracle [9.0, 9.0])")
    except Exception as e:
        print(f"int order_by cutoff={cutoff!r}: refuses {type(e).__name__}: {str(e)[:110]}")
tt = pd.date_range("2024-03-07", periods=8, freq="D", tz="America/New_York")
d = pd.DataFrame({"t": tt, "v": np.arange(8.0)})
for cutoff in (tt[5], pd.Timestamp("2024-03-12"), "2024-03-12"):
    try:
        r = forecast(d, value_column="v", order_by="t", method="naive", horizon=1, train_cutoff=cutoff, frequency="day")
        print(f"tz-aware cutoff={cutoff!r}: training_rows={r.training_row_count} (oracle 6) forecast_at={r.frame['forecast_timestamp'].astype(str).tolist()}")
    except Exception as e:
        print(f"tz-aware cutoff={cutoff!r}: refuses {type(e).__name__}: {str(e)[:110]}")
