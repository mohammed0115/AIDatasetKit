import json, math
from aidatasetkit.trends.compare import percentage_change, absolute_change, STATUS_UNDEFINED_NONFINITE
for b, c in [(float("inf"), 5.0), (10.0, float("inf")), (float("-inf"), float("inf")), (10.0, float("nan")), ("abc", 1.0), (True, 2.0)]:
    try:
        r = percentage_change(b, c)
        print(repr(b), repr(c), "->", {k: getattr(r, k) for k in r.__dataclass_fields__})
    except Exception as e:
        print(repr(b), repr(c), "->", type(e).__name__, e)
