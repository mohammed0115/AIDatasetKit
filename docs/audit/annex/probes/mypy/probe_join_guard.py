import pandas as pd, itertools, random
from aidatasetkit.transform import join as J
from aidatasetkit.transform.types import TransformLimits
from aidatasetkit.core.exceptions import TransformResourceLimitError
random.seed(0)
cases = [
 (pd.DataFrame({"k": [1, 2, 2, 3]}), pd.DataFrame({"k": [1.0, 2.0, 2.0], "v": [1, 2, 3]})),
 (pd.DataFrame({"k": ["a", "b"]}), pd.DataFrame({"k": ["a", "a", "b"], "v": [1, 2, 3]})),
 (pd.DataFrame({"k": [True, False]}), pd.DataFrame({"k": [1, 0, 1], "v": [1, 2, 3]})),
 (pd.DataFrame({"k": pd.Categorical(["a", "b"])}), pd.DataFrame({"k": ["a", "a", "b"], "v": [1, 2, 3]})),
 (pd.DataFrame({"k": [0.1 + 0.2, 1.0]}), pd.DataFrame({"k": [0.3, 1.0], "v": [1, 2]})),
]
for how in ("inner", "left", "right", "outer"):
    for left, right in cases:
        est = J._estimate_join_rows(left, right, ["k"], ["k"], how)
        actual = len(pd.merge(left, right, how=how, on="k"))
        if est != actual:
            print("MISMATCH", how, left.k.tolist(), right.k.tolist(), "est", est, "actual", actual)
print("done")
