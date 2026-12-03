"""NEW-CAP-002: forecast() silently falls back to *lexicographic string* comparison when train_cutoff
cannot be compared with order_by (forecast.py:_training_slice:737-740), and the leakage guard is skipped
because _comparable() is False. Oracle: hand arithmetic - with cutoff 9 on order_by 1..20 the training
slice must hold exactly 9 rows (1..9) and the naive forecast must equal y[9] = 9.0."""
import numpy as np, pandas as pd
from aidatasetkit.trends import forecast
df = pd.DataFrame({"i": range(1, 21), "v": np.arange(1, 21, dtype=float)})
for cutoff in (9, 9.0, "9", np.int64(9)):
    r = forecast(df, value_column="v", order_by="i", method="naive", horizon=2, train_cutoff=cutoff)
    leak = r.training_row_count > 9
    print(f"order_by=int cutoff={cutoff!r:12} status={r.status} training_rows={r.training_row_count} (oracle 9) "
          f"forecast={r.frame['forecast_value'].tolist()} (oracle [9.0, 9.0]) future_rows_used={leak} warnings={list(r.warnings)}")
# tz-aware datetime order_by, tz-naive Timestamp cutoff: the comparison raises TypeError in pandas and the
# string fallback makes the inclusive cutoff exclusive (wall-clock text '...-04:00' > '...').
tt = pd.date_range("2024-03-07", periods=8, freq="D", tz="America/New_York")
d = pd.DataFrame({"t": tt, "v": np.arange(8.0)})
for cutoff in (tt[5], pd.Timestamp("2024-03-12"), "2024-03-12"):
    try:
        r = forecast(d, value_column="v", order_by="t", method="naive", horizon=1, train_cutoff=cutoff, frequency="day")
        print(f"order_by=tz-aware cutoff={cutoff!r:55} training_rows={r.training_row_count} (inclusive oracle 6) forecast_at={r.frame['forecast_timestamp'].astype(str).tolist()} status={r.status}")
    except Exception as e:
        print(f"order_by=tz-aware cutoff={cutoff!r:55} {type(e).__name__}: {str(e)[:100]}")
