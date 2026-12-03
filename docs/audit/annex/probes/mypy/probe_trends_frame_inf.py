import pandas as pd, json
from aidatasetkit.trends.compare import actual_vs_target
df = pd.DataFrame({"actual": [5.0, 7.0, float("inf")], "target": [float("inf"), 0.0, 10.0]})
try:
    r = actual_vs_target(df, actual_column="actual", target_column="target")
    print(r.frame.to_string() if hasattr(r, "frame") else r)
    try:
        json.dumps(r.to_dict(), allow_nan=False); print("strict JSON ok")
    except Exception as e:
        print("to_dict strict JSON:", type(e).__name__, e)
except Exception as e:
    print(type(e).__name__, e)
d = r.to_dict()
rows = d.get("rows") or d.get("records") or d.get("frame") or d
print("to_dict keys:", list(d)[:12])
print("valid_percentage_count:", d["valid_percentage_count"], "undefined_percentage_count:", d["undefined_percentage_count"])
