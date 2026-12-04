"""R3 integration (CTO-039 §6): a withheld table value quoted inside free text in
the producer's evidence is scrubbed too. Synthetic data only; oracle is a
substring search of the serialised payload."""

from __future__ import annotations

import json

import pandas as pd

from aidatasetkit.evidence.agent_context import result_payload

SECRET = 12345678901


class _Result:
    def __init__(self, frame: pd.DataFrame, evidence: dict) -> None:
        self.frame = frame
        self._evidence = evidence

    def to_dict(self) -> dict:
        return {"operation_id": "probe", **self._evidence}


def test_identifier_inside_evidence_text_is_scrubbed():
    frame = pd.DataFrame({"revenue": [12.5, SECRET]})
    payload = result_payload(_Result(frame, {"note": f"max was {SECRET}.", "n": 2}))
    assert str(SECRET) not in json.dumps(payload)
    assert payload["evidence"]["note"] == "max was [redacted]."


def test_a_digest_replaces_a_label_quoted_in_text():
    class Grouped(_Result):
        group_columns = ("customer",)

    frame = pd.DataFrame({"customer": ["Lina Ahmed", "Omar Ali"], "sales": [10.0, 20.0]})
    payload = result_payload(Grouped(frame, {"note": "top customer: Lina Ahmed"}))
    text = json.dumps(payload)
    assert "Lina Ahmed" not in text
    assert payload["evidence"]["note"].startswith("top customer: sha256:")


def test_values_inside_other_words_are_not_touched():
    frame = pd.DataFrame({"revenue": [12.5, SECRET]})
    payload = result_payload(_Result(frame, {"run": f"run-{SECRET}9"}))
    assert payload["evidence"]["run"] == f"run-{SECRET}9"


def test_large_tables_fall_back_to_token_matching():
    ids = [10_000_000_000 + i for i in range(3000)]
    frame = pd.DataFrame({"revenue": [float(i) for i in ids]})
    payload = result_payload(_Result(frame, {"note": f"first {ids[0]}, last {ids[-1]}"}), max_rows=0)
    text = json.dumps(payload["evidence"])
    assert str(ids[0]) not in text and str(ids[-1]) not in text
