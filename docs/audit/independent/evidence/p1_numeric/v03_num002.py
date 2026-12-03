import numpy as np, pandas as pd
from scipy.stats import linregress
from aidatasetkit.trends import detect_trend
for lab,v in {"offset1e9_step100":1e9+100.0*np.arange(10),"scale1e-9":1e-9*np.arange(10),"constant":np.full(10,5.0),"mild_1e-4rel":1e4+1.0*np.arange(10)}.items():
    r=detect_trend(pd.DataFrame({"t":range(10),"v":v}),value_column="v",order_by="t")
    print(lab,"lib:",r.frame.to_dict("records"), "assumptions:",r.assumptions)
    print("   linregress slope",linregress(np.arange(10),v).slope, "ptp",np.ptp(v))
