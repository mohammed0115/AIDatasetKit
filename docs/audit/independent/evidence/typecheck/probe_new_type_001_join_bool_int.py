"""NEW-TYPE-001: join on int key vs bool key. pandas merges True==1; estimator counts 0 -> post-merge guard fires."""
import collections
import pandas as pd
from aidatasetkit.transform.join import apply_join, join_tables_operation
from aidatasetkit.transform.types import TransformLimits
left = pd.DataFrame({"k": [1, 1, 0, 2], "a": range(4)})
right = pd.DataFrame({"k": [True, False, True], "b": range(3)})
print("pandas result rows:", len(pd.merge(left, right, on="k")))
op = join_tables_operation(left_on=["k"], right_on=["k"], how="inner")
for label, lim in (("default limits", None), ("max_rows=None", TransformLimits(max_rows=None)), ("max_rows=1000", TransformLimits(max_rows=1000))):
    try:
        r = apply_join(left, right, op, limits=lim); print(label, "-> OK rows", len(r.frame))
    except Exception as e:
        print(label, "->", type(e).__name__, "code=", getattr(e, "code", None), "limit_name=", getattr(e, "limit_name", None),
              "configured_limit=", getattr(e, "configured_limit", "n/a"), "|", str(e)[:90])
# what are the other refusals in the fuzz?
import numpy as np, itertools
cnt = collections.Counter()
mk = {"dt": pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02"])), "dt_tz": pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02"]).tz_localize("UTC")),
      "str": pd.Series(["a", "b"]), "int": pd.Series([1, 2]), "obj_mixed": pd.Series([1, "1"], dtype=object), "cat": pd.Series(["a", "b"]).astype("category")}
for (a, b) in itertools.product(mk, mk):
    try: apply_join(pd.DataFrame({"k": mk[a]}), pd.DataFrame({"k": mk[b]}), join_tables_operation(left_on=["k"], right_on=["k"]))
    except Exception as e: cnt[(a, b, type(e).__module__ + "." + type(e).__name__)] += 1
for k in sorted(cnt): 
    if not k[2].startswith("aidatasetkit"): print("RAW", k)
