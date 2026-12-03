"""NEW-CAP-003 sites outside R2-A's files: validate_relationship counts on
categorical keys with unused categories. Oracle: hand count of observed keys
(left {1,2}, right {1,2}; 2 matched keys, 0 orphans)."""
import warnings

import pandas as pd

from aidatasetkit.contracts import Cardinality, RelationshipContract, validate_relationship

print("pandas", pd.__version__)
left = pd.DataFrame({"k": pd.Categorical([1, 2], categories=[1, 2, 3, 4])})
right = pd.DataFrame({"k": pd.Categorical([1, 1, 2], categories=[1, 2, 3, 4])})
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    report = validate_relationship(left, right, RelationshipContract(
        left_on=("k",), right_on=("k",), cardinality=Cardinality.ONE_TO_MANY))
print("matched_key_count", report.matched_key_count, "(oracle 2)",
      "left_orphans", report.left_orphan_rows, "right_orphans", report.right_orphan_rows,
      "status", report.status, "warnings", [type(w.message).__name__ for w in caught])
