"""RV-004. An empty-valid left join keeps the non-empty side, but the
validation report still says projected_join_rows is 0.

Oracle: pandas left-join of a 2-row left frame to an empty right frame has
2 rows. The report field should agree. This is the registered residual
NEW-R2A-002, confirmed here.
"""

from __future__ import annotations

import pandas as pd

import aidatasetkit
from aidatasetkit.contracts.relationship import Cardinality, RelationshipContract
from aidatasetkit.transform.validated_join import apply_validated_join


def main() -> None:
    left = pd.DataFrame({"cid": [1, 2], "region": ["N", "S"]})
    right = pd.DataFrame({"cid": pd.Series([], dtype="int64"), "amount": pd.Series([], dtype="float64")})
    contract = RelationshipContract(
        left_on=("cid",),
        right_on=("cid",),
        cardinality=Cardinality.ONE_TO_MANY,
        duplicate_keys="allow",
        how="left",
    )
    result = apply_validated_join(left, right, contract)
    print("aidatasetkit", aidatasetkit.__file__)
    print("expected_rows", 2)
    print("observed_rows", len(result.frame))
    print("expected_projected", 2)
    print("observed_projected", result.relationship.projected_join_rows)
    print("status", result.relationship.status)
    print("warnings", result.join.warnings)


if __name__ == "__main__":
    main()
