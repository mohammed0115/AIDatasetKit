"""TD-MYPY-006."""
import pandas as pd
from aidatasetkit.segmentation import percentile_ranks
s = pd.Series([3, 1, 3, 2])
for m in ("average", "min", "max", "dense", "ordinal", "bogus"):
    try: print(m, "->", list(percentile_ranks(s, method=m)))
    except Exception as e: print(m, "->", type(e).__module__ + "." + type(e).__name__, repr(str(e))[:60])
