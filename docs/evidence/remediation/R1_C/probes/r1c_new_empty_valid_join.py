"""R1-C new finding candidate: apply_validated_join's EMPTY_VALID shortcut ignores `how`.

When one side is empty and the contract's empty_input policy is ALLOW,
validate_relationship returns EMPTY_VALID and apply_validated_join returns an
empty frame without calling apply_join, even for how='right'/'left'/'outer',
where pandas keeps every row of the non-empty side.
Oracle: pd.merge on the same tiny frames.
"""
import pandas as pd
from aidatasetkit.contracts.relationship import Cardinality, RelationshipContract
from aidatasetkit.transform.validated_join import apply_validated_join

dim = pd.DataFrame({"cid": pd.Series([], dtype="int64"), "region": pd.Series([], dtype=object)})
facts = pd.DataFrame({"cid": [1, 2], "amount": [5.0, 7.0]})
for how in ("inner", "left", "right", "outer"):
    c = RelationshipContract(left_on=("cid",), right_on=("cid",), cardinality=Cardinality.ONE_TO_MANY,
                             duplicate_keys="allow", how=how)
    r = apply_validated_join(dim, facts, c)
    oracle = len(pd.merge(dim, facts, on="cid", how=how))
    print(f"how={how}: library rows={len(r.frame)} pandas rows={oracle} status={r.relationship.status} "
          f"warnings={r.join.warnings}")
