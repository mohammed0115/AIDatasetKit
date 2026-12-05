"""ADK-4: AI-context redaction hides values, not column names.

Privacy history (AI-002): values must still never leak. Generated data only.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from aidatasetkit.evidence import AuditBuilder, build_analytical_context
from aidatasetkit.evidence.agent_context import result_payload
from aidatasetkit.evidence.context_builder import _redact_mapping
from aidatasetkit.profiling import DataProfiler, DataQualityInspector

NAMES = ["customer_name", "email", "phone_number", "الاسم", "amount"]
SECRETS = [
    "Person Alpha",
    "Person Beta",
    "alpha@example.invalid",
    "beta@example.invalid",
    "+966500000001",
    "+966500000002",
    "قيمة سرية",
]


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_name": ["Person Alpha", "Person Beta", "Person Alpha"],
            "email": ["alpha@example.invalid", "beta@example.invalid", "alpha@example.invalid"],
            "phone_number": ["+966500000001", "+966500000002", "+966500000001"],
            "الاسم": ["قيمة سرية", "ب", "قيمة سرية"],
            "amount": [1.5, 2.5, 3.0],
        }
    )


def _audit_context(frame: pd.DataFrame) -> str:
    profile = DataProfiler().profile(frame)
    quality = DataQualityInspector().inspect(frame, profile=profile)
    artifact = AuditBuilder().build(frame, profile=profile, quality=quality)
    return json.dumps(build_analytical_context(audit=artifact).to_dict(), ensure_ascii=False)


def test_audit_column_names_survive_and_values_do_not_leak():
    text = _audit_context(_frame())
    for name in NAMES:
        assert f'"name": "{name}"' in text, name
    for secret in SECRETS:
        assert secret not in text, secret


def test_label_types_are_kept_with_the_names():
    context = json.loads(_audit_context(_frame()))
    columns = context["sections"]["audit"]["payload"]["columns"]
    assert {c["name"]["name"] for c in columns} == set(NAMES)
    assert all(c["name"]["label_type"] == "str" for c in columns)


class _Result:
    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame

    def to_dict(self) -> dict:
        return {"columns": list(self.frame.columns)}


def test_result_privacy_record_survives_its_own_redaction():
    payload = result_payload(_Result(_frame()))
    context = build_analytical_context(statistics=payload).to_dict()
    section = context["sections"]["statistics"]["payload"]
    treatment = section["result_privacy"]["column_treatment"]
    assert treatment == payload["result_privacy"]["column_treatment"]
    assert treatment["email"].startswith("redacted:")
    assert treatment["amount"] == "clear:measure"
    text = json.dumps(context, ensure_ascii=False)
    for secret in SECRETS:
        assert secret not in text, secret
    assert all(row["email"] == "[redacted]" for row in section["results"])


def test_a_column_name_shaped_like_an_email_is_still_withheld():
    redacted, notes = _redact_mapping(
        {"columns": [{"name": "someone@example.invalid", "label_type": "str"}]}
    )
    assert redacted["columns"][0]["name"] == "[redacted]"
    assert notes


@pytest.mark.parametrize(
    "node",
    [
        {"name": "Person Alpha", "label_type": "not a type!"},
        {"name": "Person Alpha", "label_type": "str", "extra": 1},
        {"name": "Person Alpha"},
    ],
)
def test_only_an_exact_label_reference_keeps_its_name(node):
    redacted, _ = _redact_mapping({"owner": node})
    assert "Person Alpha" not in json.dumps(redacted)


def test_a_label_reference_under_a_personal_key_is_redacted():
    redacted, _ = _redact_mapping({"email": {"name": "alpha", "label_type": "str"}})
    assert redacted["email"]["name"] == "[redacted]"


def test_forged_treatment_text_is_not_passed_through():
    redacted, _ = _redact_mapping(
        {"result_privacy": {"column_treatment": {"email": "alpha@example.invalid"}}}
    )
    assert redacted["result_privacy"]["column_treatment"]["email"] == "[redacted]"
