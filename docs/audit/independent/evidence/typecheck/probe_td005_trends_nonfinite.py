"""TD-MYPY-005 / NUM-010."""
import math
import aidatasetkit.trends as T
for a, b in ((float("inf"), 5.0), (10.0, float("inf")), (float("inf"), float("inf")), (float("nan"), 1.0), (2.0, 4.0)):
    try:
        r = T.percentage_change(a, b)
        print(a, b, "->", {k: v for k, v in (r.to_dict() if hasattr(r, "to_dict") else vars(r)).items() if "status" in k or "change" in k})
    except Exception as e: print(a, b, "RAW", type(e).__name__, e)
try: T.percentage_change("abc", 1.0)
except Exception as e: print("'abc' ->", type(e).__module__, type(e).__name__, e)
