# Extra probes: NUM-002 threshold, NUM-004 lag/anchor sanity, NUM-006 other consumers, NUM-009 pivot/others
import numpy as np, pandas as pd
from aidatasetkit.trends import detect_trend
# smallest relative spread flagged constant vs np.allclose default (rtol 1e-5 * |v0|)
for rel in (1e-4,1e-5,1e-6,1e-7):
    v=1e6*(1+rel*np.arange(10)/9)
    r=detect_trend(pd.DataFrame({"t":range(10),"v":v}),value_column="v",order_by="t").frame.trend_status[0]
    print("relative spread",rel,"->",r)
# realistic: GDP-like population 5e7 growing 100/step
v=5e7+100*np.arange(12.); print("pop 5e7 +100/step:",detect_trend(pd.DataFrame({"t":range(12),"v":v}),value_column="v",order_by="t").frame.trend_direction[0])
