import numpy as np, pandas as pd, warnings
warnings.simplefilter("ignore")
from aidatasetkit import trends as T
from aidatasetkit.segmentation import prepare_scoring_inputs
f=pd.DataFrame({"t":pd.to_datetime(["2024-01-05","2024-01-06"]),"rev":[np.nan,np.nan],"cost":[1.,1.]})
r=T.financial_trend(f,time_column="t",frequency="month",revenue_column="rev",cost_column="cost"); print("financial all-NaN revenue:",r.table[["revenue","margin","incomplete"]].to_dict("records"))
d=pd.DataFrame({"a":[10,np.nan,3.0],"b":[1,1,1.0]})
try: prepare_scoring_inputs(d,{"a":"higher","b":"higher"})
except Exception as e: print("scoring inputs refuse:",type(e).__name__)
s=prepare_scoring_inputs(d,{"a":"higher"},missing="exclude"); print("scoring exclude rows:",s.excluded_rows, s.score({"a":1})["score"].tolist())
