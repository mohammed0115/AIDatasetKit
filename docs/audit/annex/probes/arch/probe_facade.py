import pandas as pd
from aidatasetkit.facade import AIDataFacade
from aidatasetkit.core.exceptions import AIDatasetKitError
f=AIDataFacade(task="clustering")
df=pd.DataFrame({"date":pd.date_range("2024-01-01",periods=60,freq="D"),"amount":[float(i) for i in range(60)]})
r=f.aggregate_by_period(df, time_column="date", frequency="month", aggregations=[{"column":"amount","fn":"sum","name":"total"}])
print("agg rows", len(r.frame))
f.forecast if False else None
try:
    f.aggregate_by_period(df, time_column="date", frequency="month", aggregations=[{"column":"amount","fn":"sum","name":"total"}], group_by="amount")
except Exception as e:
    print("F1 bad group_by ->", type(e).__name__, "AIDatasetKitError?", isinstance(e, AIDatasetKitError), "|", e)
print("records after trends call:", [ (o.operation if hasattr(o,'operation') else o) for o in f.operation_records()])
print("run_record ops:", len(f.run_record().operations))
from aidatasetkit.transform import apply_transform
import aidatasetkit.transform as TR
print([n for n in dir(TR) if 'select' in n.lower() or 'Operation' in n][:10])
