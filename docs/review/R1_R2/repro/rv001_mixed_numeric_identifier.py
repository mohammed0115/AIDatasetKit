"""RV-001. A measure column that mixes a small quantity with an identifier-like
integer is exported in clear by the default result table.

Oracle: default-deny should not emit the 11-digit value. The library's own
rule redacts a numeric column when every value has eight or more digits; one
small value disables that rule.
"""

from __future__ import annotations

import json

import pandas as pd

import aidatasetkit
from aidatasetkit.evidence.agent_context import result_payload


class _Result:
    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame

    def to_dict(self) -> dict:
        return {"operation_id": "probe"}


def main() -> None:
    secret = 12345678901
    frame = pd.DataFrame({"revenue": [12.5, float(secret)]})
    payload = result_payload(_Result(frame))
    text = json.dumps(payload)
    print("aidatasetkit", aidatasetkit.__file__)
    print("expected", "11-digit value absent from the default result table")
    print("observed_leaked", str(secret) in text or str(float(secret)) in text)
    print("observed_rows", payload["results"])
    print("observed_treatment", payload["result_privacy"]["column_treatment"])


if __name__ == "__main__":
    main()
