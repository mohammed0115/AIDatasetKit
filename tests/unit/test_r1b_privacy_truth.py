"""R1-B (CTO-037 §12-§17): AI-context privacy and truth-class integrity.

Regression tests for AI-002 (= SEC-008), AI-003, AI-001, AI-006, NEW-PRIV-001,
NEW-PRIV-002, NEW-NUMOTHER-003 and TD-MYPY-004.

Every identity below is synthetic (``*.canary@example.test``, ``+000-555-*``,
``NID-CANARY-*``). Tests assert that canaries are absent and only ever report a
*label* for a leaked canary, never the canary value itself.

Oracles are external: plain substring search of the emitted JSON, and the source
pandas frame for numeric values. The library's own output is never the oracle.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping

import numpy as np
import pandas as pd
import pytest
from aidatasetkit.contracts import (
    Cardinality,
    RelationshipContract,
    discover_relationships,
    validate_relationship,
)
from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.evidence import (
    AnalyticalKind,
    ContextLimits,
    DeclaredRelationship,
    build_analytical_context,
    build_multi_dataset_context,
    relationship_payload,
    result_payload,
    validate_analytical_context,
)
from aidatasetkit.evidence.context_types import ContextSection, SectionStatus
from aidatasetkit.facade import AIDataFacade
from aidatasetkit.transform import (
    TransformPipeline,
    group_aggregate_operation,
    multi_value_frequencies,
)
from aidatasetkit.trends import aggregate_by_period, financial_trend
from aidatasetkit.trends.segment_compare import compare_segments
from aidatasetkit.visualization.dashboard import (
    build_dashboard,
    panel_from_financial,
    panel_from_frequencies,
    panel_from_temporal,
)

ANALYTICAL_SECTIONS = ("statistics", "temporal", "forecasts", "segments", "comparisons",
                       "relationships")


def _leaked(text: str, canaries: Mapping[str, object]) -> list[str]:
    """Labels (never values) of canaries whose value appears in ``text``."""
    return sorted(label for label, value in canaries.items() if str(value) in text)


def _assert_absent(text: str, canaries: Mapping[str, object]) -> None:
    __tracebackhide__ = True
    leaked = _leaked(text, canaries)
    assert not leaked, f"canaries leaked (labels only): {leaked}"


def _assert_present(text: str, canaries: Mapping[str, object]) -> None:
    __tracebackhide__ = True
    present = _leaked(text, canaries)
    assert present, "expected the opted-in values to be exported"


class _Result:
    """Minimal producer-shaped result: ``to_dict`` evidence plus a ``frame``."""

    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame

    def to_dict(self) -> dict[str, object]:
        return {"operation": "synthetic"}


# --------------------------------------------------------------------------- fixtures

#: p_priv_matrix A1: column name -> synthetic value.
AUDIT_COLUMN_CANARIES: dict[str, str] = {
    "email": "a1.canary@example.test",
    "EMAIL": "a2.canary@example.test",
    "Email": "a3.canary@example.test",
    "mail": "a4.canary@example.test",
    "e_mail": "a5.canary@example.test",
    "E-Mail": "a6.canary@example.test",
    "Email Address": "a7.canary@example.test",
    "user_email": "a8.canary@example.test",
    "البريد الإلكتروني": "a9.canary@example.test",
    "phone": "+000-555-0001",
    "Phone": "+000-555-0002",
    "mobile": "+000-555-0003",
    "msisdn": "+000-555-0004",
    "phone_number": "+000-555-0005",
    "الجوال": "+000-555-0006",
    "ssn": "SSN-CANARY-0001",
    "SSN": "SSN-CANARY-0002",
    "nid": "NID-CANARY-0003",
    "national_id": "NID-CANARY-0004",
    "NationalID": "NID-CANARY-0005",
    "رقم الهوية": "NID-CANARY-0006",
    "customer_name": "Canary Personname-0007",
    "notes": "free text with a8x.canary@example.test inside",
    "zz_field": "NID-CANARY-0009-unrecognised",
}

#: Fresh adversarial names (not in the audit): synonyms, camel/kebab case,
#: zero-width and bidi characters, full-width forms, Arabic diacritics/tatweel.
FRESH_COLUMN_CANARIES: dict[str, str] = {
    "customerEmail": "f01.canary@example.test",
    "customer-email": "f02.canary@example.test",
    "e​mail": "f03.canary@example.test",
    "ｅｍａｉｌ": "f04.canary@example.test",  # full-width "email"
    "contact_addr": "f05.canary@example.test",
    "phoneNumber": "+000-555-0101",
    "ph‌one": "+000-555-0102",
    "cellphone": "+000-555-0103",
    "telephone": "+000-555-0104",
    "whatsapp": "+000-555-0105",
    "‏الجوال": "+000-555-0106",
    "رقم الجوال": "+000-555-0107",
    "الهاتف": "+000-555-0108",
    "الجـوال": "+000-555-0109",  # tatweel
    "nationalId": "NID-CANARY-0110",
    "na⁠tional_id": "NID-CANARY-0111",
    "passport_no": "NID-CANARY-0112",
    "iqama_number": "NID-CANARY-0113",
    "IBAN": "NID-CANARY-0114",
    "userID": "NID-CANARY-0115",
    "رقم الإقامة": "NID-CANARY-0116",
    "جواز السفر": "NID-CANARY-0117",
    "first_name": "Canary Givenname-0118",
    "Full Name": "Canary Fullname-0119",
    "اسم العميل": "Canary Arabicname-0120",
    "date_of_birth": "1901-02-03-canary",
    "العنوان": "Canary Street 0122",
    "free_text": "plain words Canary Freetext-0123",
}


def _one_row(canaries: Mapping[str, object]) -> pd.DataFrame:
    return pd.DataFrame([dict(canaries)])


@pytest.fixture
def people() -> pd.DataFrame:
    return pd.DataFrame({
        "mail": [f"c{i}.canary@example.test" for i in range(4)] * 3,
        "الجوال": [f"+000-555-1{i:03d}" for i in range(4)] * 3,
        "date": pd.to_datetime(["2024-01-05"] * 4 + ["2024-02-05"] * 4 + ["2024-03-05"] * 4),
        "amount": [float(i) for i in range(12)],
        "cost": [1.0] * 12,
    })


PEOPLE_CANARIES = {f"mail_{i}": f"c{i}.canary@example.test" for i in range(4)} | {
    f"phone_{i}": f"+000-555-1{i:03d}" for i in range(4)}


# =========================================================================== AI-002
# Port of p_priv_matrix A1-A5, B, C1-C3.


@pytest.mark.parametrize("section", ANALYTICAL_SECTIONS)
def test_a1_column_variants_never_reach_any_section(section: str) -> None:
    payload = result_payload(_Result(_one_row(AUDIT_COLUMN_CANARIES)))
    text = build_analytical_context(**{section: payload}).to_json()
    _assert_absent(text, AUDIT_COLUMN_CANARIES)


def test_a2_facade_entry_point() -> None:
    payload = result_payload(_Result(_one_row(AUDIT_COLUMN_CANARIES)))
    text = AIDataFacade(task="clustering").build_analytical_context(statistics=payload).to_json()
    _assert_absent(text, AUDIT_COLUMN_CANARIES)


def test_a3_multi_dataset_entry_point() -> None:
    payload = result_payload(_Result(_one_row(AUDIT_COLUMN_CANARIES)))
    datasets = {"x": pd.DataFrame({"k": [1, 2]}), "y": pd.DataFrame({"k": [1, 2]})}
    for context in (build_multi_dataset_context(datasets, statistics=payload),
                    AIDataFacade(task="clustering").build_multi_dataset_context(
                        datasets, statistics=payload)):
        _assert_absent(context.to_json(), AUDIT_COLUMN_CANARIES)


def test_a4_numeric_identifiers_under_exact_and_alternative_names() -> None:
    canaries = {"phone_num": 9665550010, "ssn_num": 900000001, "nid_num": 1012345011}
    frame = pd.DataFrame([{"phone": canaries["phone_num"], "ssn": canaries["ssn_num"],
                           "nid": canaries["nid_num"], "revenue": 10.5}])
    context = build_analytical_context(statistics=result_payload(_Result(frame)))
    _assert_absent(context.to_json(), canaries)
    # The measure survives unchanged.
    assert context.sections["statistics"].payload["results"][0]["revenue"] == 10.5


def test_a5_nested_list_and_tuple_cells() -> None:
    canaries = {"nested_dict": "n1.canary@example.test", "list_cell": "n2.canary@example.test",
                "tuple_cell": "n3.canary@example.test"}
    frame = pd.DataFrame([{"meta": {"contact": {"email": canaries["nested_dict"]}},
                           "tags": [canaries["list_cell"]], "pair": (canaries["tuple_cell"], 1),
                           "revenue": 1.0}])
    text = build_analytical_context(statistics=result_payload(_Result(frame))).to_json()
    _assert_absent(text, canaries)


def test_b_direct_mapping_payload() -> None:
    canaries = {"EMAIL": "b1.canary", "Mail_in_list": "b2.canary", "deep_email": "b3.canary",
                "tuple_values": "b4.canary", "phone_number_value": "9665550099",
                "arabic_mobile": "+000-555-0098"}
    direct = {
        "EMAIL": "b1.canary@example.test",
        "contacts": [{"Mail": "b2.canary@example.test"}],
        "nested": {"deeper": {"email": "b3.canary@example.test"}},
        "values_tuple": {"values": ("b4.canary@example.test",)},
        "phone": 9665550099,
        "الجوال": "+000-555-0098",
    }
    _assert_absent(build_analytical_context(statistics=direct).to_json(), canaries)
    # redact_values=False is the documented opt-out and keeps everything.
    assert "b3.canary" in build_analytical_context(statistics=direct, redact_values=False).to_json()


def test_c1_group_aggregate_by_email(people: pd.DataFrame) -> None:
    result = TransformPipeline().run(people, [group_aggregate_operation(
        ["mail"], [{"column": "amount", "fn": "sum", "name": "total"}])])
    context = build_analytical_context(comparisons=result_payload(result))
    _assert_absent(context.to_json(), PEOPLE_CANARIES)
    # Totals survive and equal the pandas oracle (order preserved by the producer).
    oracle = people.groupby("mail", sort=True)["amount"].sum().tolist()
    totals = [row["total"] for row in context.sections["comparisons"].payload["results"]]
    assert sorted(totals) == sorted(oracle)


def test_c2_period_aggregate_grouped_by_arabic_phone(people: pd.DataFrame) -> None:
    result = aggregate_by_period(people, time_column="date", frequency="month",
                                 aggregations=[{"column": "amount", "fn": "sum", "name": "total"}],
                                 group_by=["الجوال"])
    for payload in (result_payload(result), result):  # with and without result_payload
        context = build_analytical_context(temporal=payload)
        _assert_absent(context.to_json(), PEOPLE_CANARIES)
    rows = build_analytical_context(temporal=result_payload(result)).sections["temporal"]
    periods = sorted({row["period"] for row in rows.payload["results"]})
    assert periods == ["2024-01", "2024-02", "2024-03"]


def test_c3_compare_segments_on_email(people: pd.DataFrame) -> None:
    result = compare_segments(people, segment_column="mail", segment_a="c0.canary@example.test",
                              segment_b="c1.canary@example.test", value_columns=["amount"])
    for payload in (result_payload(result), result):
        _assert_absent(build_analytical_context(comparisons=payload).to_json(),
                       PEOPLE_CANARIES)
    rows = {r["metric"]: r for r in result_payload(result)["results"]}
    # c0 rows: amounts 0,4,8 -> mean 4 ; c1: 1,5,9 -> mean 5
    assert rows["amount"]["a_value"] == 4.0 and rows["amount"]["b_value"] == 5.0


def test_financial_trend_grouped_by_email_evidence_rows(people: pd.DataFrame) -> None:
    """FinancialTrendResult.to_dict() itself carries per-group rows (fresh case)."""
    fin = financial_trend(people, time_column="date", frequency="month", revenue_column="amount",
                          cost_column="cost", group_by=["mail"])
    for payload in (result_payload(fin), fin):
        text = build_analytical_context(temporal=payload).to_json()
        _assert_absent(text, PEOPLE_CANARIES)


def test_grouped_labels_without_any_pattern_are_scrubbed_from_evidence() -> None:
    """Names match no e-mail/phone pattern: only the table policy can catch them."""
    names = {f"client_{i}": f"Canary Clientname-{i:04d}" for i in range(3)}
    frame = pd.DataFrame({
        "client": [names[f"client_{i % 3}"] for i in range(9)],
        "date": pd.to_datetime(["2024-01-05"] * 3 + ["2024-02-05"] * 3 + ["2024-03-05"] * 3),
        "amount": [0.0, 1.0, 2.0] * 3,
        "cost": [1.0] * 9,
    })
    fin = financial_trend(frame, time_column="date", frequency="month", revenue_column="amount",
                          cost_column="cost", group_by=["client"])
    for payload in (result_payload(fin), fin):
        _assert_absent(build_analytical_context(temporal=payload).to_json(), names)
    _assert_absent(build_dashboard("d", [panel_from_financial(fin, panel_id="f", title="t")])
                   .to_json(), names)
    segments = compare_segments(frame, segment_column="client", segment_a=names["client_0"],
                                segment_b=names["client_1"], value_columns=["amount"])
    for payload in (result_payload(segments), segments):
        _assert_absent(build_analytical_context(comparisons=payload).to_json(), names)


# ----------------------------------------------------------------- fresh adversarial variants


@pytest.mark.parametrize("entry", ["generic", "facade", "multi"])
def test_fresh_name_variants_never_reach_context(entry: str) -> None:
    payload = result_payload(_Result(_one_row(FRESH_COLUMN_CANARIES)))
    if entry == "generic":
        context = build_analytical_context(segments=payload)
    elif entry == "facade":
        context = AIDataFacade(task="clustering").build_analytical_context(segments=payload)
    else:
        datasets = {"x": pd.DataFrame({"k": [1]}), "y": pd.DataFrame({"k": [1]})}
        context = build_multi_dataset_context(datasets, segments=payload, discover=False)
    _assert_absent(context.to_json(), FRESH_COLUMN_CANARIES)


def test_fresh_name_variants_in_direct_mappings_are_redacted() -> None:
    """Defence in depth: direct mappings with the same keys (no result_payload)."""
    names = [n for n in FRESH_COLUMN_CANARIES if n not in {"free_text", "contact_addr"}]
    direct = {name: FRESH_COLUMN_CANARIES[name] for name in names}
    canaries = {name: FRESH_COLUMN_CANARIES[name] for name in names}
    _assert_absent(build_analytical_context(statistics=direct).to_json(), canaries)


def test_numeric_identifiers_in_object_and_neutral_columns() -> None:
    canaries = {"obj_id": 1012345011, "neutral_long": 9665550123, "code_a": 50001, "code_b": 50002}
    frame = pd.DataFrame({
        "zz_obj": pd.Series([canaries["obj_id"]] + [7] * 11, dtype=object),
        "zz": [canaries["neutral_long"]] + [9665550000 + i for i in range(1, 12)],
        "member_code": [50001, 50002] + [50003 + i for i in range(10)],
        "account": [canaries["code_a"], canaries["code_b"]] + [7 + i for i in range(10)],
        "revenue": [float(i) for i in range(12)],
    })
    payload = result_payload(_Result(frame))
    text = build_analytical_context(statistics=payload).to_json()
    _assert_absent(text, canaries)
    assert [row["revenue"] for row in payload["results"]] == frame["revenue"].tolist()


def test_high_cardinality_code_like_integers_are_not_measures() -> None:
    codes = list(range(40001, 40031))
    frame = pd.DataFrame({"ref": codes, "spend": [1.5] * 30})
    payload = result_payload(_Result(frame))
    blob = json.dumps(payload)
    assert all(str(code) not in blob for code in codes)
    assert payload["result_privacy"]["column_treatment"]["ref"].startswith("redacted")
    assert [row["spend"] for row in payload["results"]] == [1.5] * 30


def test_deeply_nested_structures_are_walked() -> None:
    canaries = {"deep_mail": "dn1.canary@example.test", "deep_phone": "+000-555-0301",
                "deep_tuple": "dn3.canary@example.test", "list_of_lists": "dn4.canary@example.test"}
    node: object = {"Customer-Email": canaries["deep_mail"]}
    for depth in range(12):
        node = {f"level{depth}": [node, ({"phoneNumber": canaries["deep_phone"]},)]}
    direct = {"root": node, "grid": [[[{"values": (canaries["deep_tuple"],)}]]],
              "lol": [[["x", [canaries["list_of_lists"]]]]]}
    text = build_analytical_context(statistics=direct).to_json()
    # list_of_lists sits under neutral keys: only the e-mail value pattern can catch it.
    _assert_absent(text, canaries)


def test_identifier_like_mapping_keys_are_not_exported() -> None:
    canaries = {"key_mail": "k1.canary@example.test", "key_phone": "+000-555-0401"}
    direct = {"denominators": {canaries["key_mail"]: 3, canaries["key_phone"]: 4, "ok": 5}}
    context = build_analytical_context(statistics=direct)
    _assert_absent(context.to_json(), canaries)
    counts = sorted(v for v in context.sections["statistics"].payload["denominators"].values())
    assert counts == [3, 4, 5]


# =========================================================================== AI-003 and §15


def test_safe_numeric_aggregates_survive_unchanged() -> None:
    frame = pd.DataFrame({
        "revenue": [10.25, 20.5, 30.75],
        "orders": np.array([3, 4, 5], dtype="int64"),
        "margin_ratio": [0.1, 0.2, np.nan],
        "is_complete": [True, False, True],
        "a_value": [1.0, 2.0, 3.0],
        "values": [7.0, 8.0, 9.0],
    })
    payload = result_payload(_Result(frame))
    context = build_analytical_context(statistics=payload)
    rows = context.sections["statistics"].payload["results"]
    for column in frame.columns:
        expected = [None if (isinstance(v, float) and math.isnan(v)) else v
                    for v in frame[column].tolist()]
        got = [row[column] for row in rows]
        assert got == expected, column
        assert [type(v) for v in got if v is not None] == [
            type(v) for v in expected if v is not None], column
    assert payload["result_privacy"]["redacted_columns"] == []


def test_ai003_values_and_value_suffix_numbers_survive_and_redactions_are_listed() -> None:
    context = build_analytical_context(statistics={
        "histogram": {"values": [1.0, 2.0, 3.0]},
        "min_value": "2024-01-01",
        "max_value": 9.5,
        "mean_value": 4,
    })
    section = context.sections["statistics"]
    assert section.payload["histogram"]["values"] == [1.0, 2.0, 3.0]
    assert section.payload["max_value"] == 9.5 and section.payload["mean_value"] == 4
    assert section.payload["min_value"] == "[redacted]"
    assert any("redacted" in item and "min_value" in item for item in section.limitations)


def test_compare_segments_values_survive_in_context(people: pd.DataFrame) -> None:
    result = compare_segments(people, segment_column="mail", segment_a="c0.canary@example.test",
                              segment_b="c1.canary@example.test", value_columns=["amount"])
    rows = {r["metric"]: r for r in build_analytical_context(
        comparisons=result_payload(result)).sections["comparisons"].payload["results"]}
    assert rows["amount"]["a_value"] == 4.0 and rows["amount"]["b_value"] == 5.0


def test_redaction_is_disclosed_never_silent() -> None:
    payload = result_payload(_Result(_one_row(AUDIT_COLUMN_CANARIES).assign(revenue=1.5)))
    privacy = payload["result_privacy"]
    assert privacy["policy"] == "default_deny_v1"
    assert set(privacy["redacted_columns"]) == set(AUDIT_COLUMN_CANARIES)
    assert privacy["redacted_cell_count"] == len(AUDIT_COLUMN_CANARIES)
    assert privacy["column_treatment"]["revenue"] == "clear:measure"
    context = build_analytical_context(statistics=payload)
    assert context.provenance["redaction_policy"]
    validate_analytical_context(context.to_dict())


def test_allow_columns_admits_a_column_and_records_it(people: pd.DataFrame) -> None:
    result = TransformPipeline().run(people, [group_aggregate_operation(
        ["mail"], [{"column": "amount", "fn": "sum", "name": "total"}])])
    payload = result_payload(result, allow_columns=["mail"])
    assert payload["result_privacy"]["allowed_columns"] == ["mail"]
    assert payload["result_privacy"]["column_treatment"]["mail"] == "clear:caller_allowed"
    text = build_analytical_context(comparisons=payload).to_json()
    _assert_present(text, {k: v for k, v in PEOPLE_CANARIES.items() if k.startswith("mail")})
    with pytest.raises(ValidationError):
        result_payload(result, allow_columns=["no_such_column"])


def test_column_roles_declare_measures_and_identifiers() -> None:
    frame = pd.DataFrame({"phone_calls": [3, 4], "score": [0.5, 0.7]})
    payload = result_payload(_Result(frame), column_roles={"phone_calls": "measure",
                                                           "score": "identifier"})
    rows = build_analytical_context(statistics=payload).sections["statistics"].payload["results"]
    assert [r["phone_calls"] for r in rows] == [3, 4]
    assert {r["score"] for r in rows} == {"[redacted]"}
    with pytest.raises(ValidationError):
        result_payload(_Result(frame), column_roles={"score": "safe"})


def test_group_labels_are_digested_by_default_and_policy_is_explicit(people: pd.DataFrame) -> None:
    result = aggregate_by_period(people, time_column="date", frequency="month",
                                 aggregations=[{"column": "amount", "fn": "sum", "name": "total"}],
                                 group_by=["الجوال"])
    digested = result_payload(result)
    labels = {row["الجوال"] for row in digested["results"]}
    digest_count = sum(str(label).startswith("sha256:") for label in labels)
    assert (len(labels), digest_count) == (4, 4)
    redacted = result_payload(result, label_policy="redact")
    marker_only = {row["الجوال"] for row in redacted["results"]} == {"[redacted]"}
    assert marker_only
    with pytest.raises(ValidationError):
        result_payload(result, label_policy="maybe")


def test_mapping_result_is_unchanged() -> None:
    assert result_payload({"a": 1}) == {"evidence": {"a": 1}, "results": None}


def test_context_budget_still_holds_with_privacy_metadata() -> None:
    frame = pd.DataFrame({"revenue": np.arange(200, dtype=float), "mail": ["x"] * 200})
    payload = result_payload(_Result(frame))
    context = build_analytical_context(statistics=payload, temporal=payload,
                                       limits=ContextLimits(max_serialized_bytes=8_192))
    assert context.serialized_size_bytes() <= 8_192
    validate_analytical_context(context.to_dict())


# =========================================================================== NEW-NUMOTHER-003


def test_non_finite_cells_counts_nan_and_inf() -> None:
    frame = pd.DataFrame({"x": [1.0, np.nan, np.inf, -np.inf, 2.0]})
    payload = result_payload(_Result(frame))
    assert payload["non_finite_cells"] == 3
    assert [row["x"] for row in payload["results"]] == [1.0, None, None, None, 2.0]


# =========================================================================== AI-001 / AI-006


@pytest.fixture
def rel_frames() -> dict[str, pd.DataFrame]:
    return {"a": pd.DataFrame({"cust": [1, 2, 3, 4], "v": [1, 2, 3, 4]}),
            "b": pd.DataFrame({"cust": [1, 2, 2, 3], "w": [5, 6, 7, 8]})}


def _kind(context) -> str:
    return context.sections["relationships"].kind.value


def _nine_entry_points(ds: dict[str, pd.DataFrame]) -> dict[str, object]:
    report = discover_relationships(ds)
    facade = AIDataFacade(task="clustering")
    return {
        "generic_discovery_report": lambda **kw: build_analytical_context(
            relationships=report, **kw),
        "generic_discovery_to_dict": lambda **kw: build_analytical_context(
            relationships=report.to_dict(), **kw),
        "generic_candidates_mapping": lambda **kw: build_analytical_context(
            relationships={"candidates": [c.to_dict() for c in report.candidates]}, **kw),
        "generic_relationship_payload": lambda **kw: build_analytical_context(
            relationships=relationship_payload(ds)[0], **kw),
        "facade_discovery_report": lambda **kw: facade.build_analytical_context(
            relationships=report, **kw),
        "facade_discover_then_context": lambda **kw: facade.build_analytical_context(
            relationships=facade.discover_relationships(ds), **kw),
        "multi": lambda **kw: build_multi_dataset_context(ds, **kw),
        "facade_multi": lambda **kw: facade.build_multi_dataset_context(ds, **kw),
    }


def test_ai001_candidates_are_never_verified_on_any_entry_point(rel_frames) -> None:
    entry_points = _nine_entry_points(rel_frames)
    for label, build in entry_points.items():
        assert _kind(build()) == "candidate_relationship", label
    assert _kind(build_analytical_context(relationships={})) == "insufficient_evidence"


@pytest.mark.parametrize("override", ["verified_relationship", "mixed", "observed_fact"])
def test_ai006_override_cannot_upgrade_candidates(rel_frames, override: str) -> None:
    for label, build in _nine_entry_points(rel_frames).items():
        context = build(section_kind={"relationships": override})
        section = context.sections["relationships"]
        assert section.kind.value == "candidate_relationship", (label, override)
        assert any("override" in item for item in section.limitations), label
    empty = build_analytical_context(relationships={},
                                     section_kind={"relationships": override})
    assert _kind(empty) == "insufficient_evidence"


def test_ai006_forecasts_cannot_be_relabelled_observed_fact() -> None:
    context = build_analytical_context(forecasts={"yhat": [1.0]},
                                       section_kind={"forecasts": "observed_fact"})
    section = context.sections["forecasts"]
    assert section.kind is AnalyticalKind.FORECAST_ESTIMATE
    assert any("override" in item for item in section.limitations)
    stats = build_analytical_context(statistics={"n": 1},
                                     section_kind={"statistics": "verified_relationship"})
    assert stats.sections["statistics"].kind is AnalyticalKind.CALCULATED_STATISTIC


def test_ai006_downgrades_are_honoured(rel_frames) -> None:
    context = build_analytical_context(
        relationships=relationship_payload(rel_frames)[0],
        section_kind={"relationships": "insufficient_evidence"})
    assert _kind(context) == "insufficient_evidence"


def test_verified_requires_validated_evidence(rel_frames) -> None:
    good = RelationshipContract(left_on=("cust",), right_on=("cust",),
                                cardinality=Cardinality.ONE_TO_MANY, duplicate_keys="allow")
    report = validate_relationship(rel_frames["a"], rel_frames["b"], good)
    assert _kind(build_analytical_context(relationships=report)) == "verified_relationship"
    # CTO-039 (R3-C, RV-002): the same report as plain data is an unverifiable claim.
    assert _kind(build_analytical_context(relationships=report.to_dict())) == \
        "candidate_relationship"
    payload, kind = relationship_payload(rel_frames, [DeclaredRelationship("a", "b", good)],
                                         discover=False)
    assert kind is AnalyticalKind.VERIFIED_RELATIONSHIP
    assert _kind(build_analytical_context(relationships=payload)) == "verified_relationship"
    # A forged claim without a validation report is not evidence.
    forged = {"status": "verified", "verified": [{"kind": "verified_relationship"}]}
    assert _kind(build_analytical_context(
        relationships=forged, section_kind={"relationships": "verified_relationship"})) == \
        "insufficient_evidence"


def test_mixed_sections(rel_frames) -> None:
    good = RelationshipContract(left_on=("cust",), right_on=("cust",),
                                cardinality=Cardinality.ONE_TO_MANY, duplicate_keys="allow")
    bad = RelationshipContract(left_on=("cust",), right_on=("cust",),
                               cardinality=Cardinality.ONE_TO_ONE)
    # CTO-039 (R3-C, RV-002): verified evidence is the issued report object; its
    # to_dict() would be an unverifiable claim.
    verified = validate_relationship(rel_frames["a"], rel_frames["b"], good)
    rejected = validate_relationship(rel_frames["a"], rel_frames["b"], bad).to_dict()
    candidates = [c.to_dict() for c in discover_relationships(rel_frames).candidates]
    assert _kind(build_analytical_context(relationships={
        "verified": [verified], "candidates": candidates})) == "mixed"
    assert _kind(build_analytical_context(relationships={
        "verified": [verified], "rejected": [rejected]})) == "mixed"
    assert _kind(build_analytical_context(relationships={
        "rejected": [rejected]})) == "insufficient_evidence"
    # A failing report filed under "verified" is still rejected evidence.
    assert _kind(build_analytical_context(relationships={
        "verified": [rejected]})) == "insufficient_evidence"


def test_new_priv_001_vacuous_and_rejected_only(rel_frames) -> None:
    bad = RelationshipContract(left_on=("cust",), right_on=("cust",),
                               cardinality=Cardinality.ONE_TO_ONE)
    _, kind = relationship_payload(rel_frames, [DeclaredRelationship("a", "b", bad)],
                                   discover=False)
    assert kind is AnalyticalKind.INSUFFICIENT_EVIDENCE
    empty = {"a": pd.DataFrame({"cust": pd.Series([], dtype="int64")}),
             "b": pd.DataFrame({"cust": pd.Series([], dtype="int64")})}
    one = RelationshipContract(left_on=("cust",), right_on=("cust",),
                               cardinality=Cardinality.ONE_TO_ONE)
    payload, kind = relationship_payload(empty, [DeclaredRelationship("a", "b", one)],
                                         discover=False)
    assert kind is AnalyticalKind.INSUFFICIENT_EVIDENCE
    assert payload["verified"] == []
    context = build_multi_dataset_context(empty, relationships=[DeclaredRelationship("a", "b", one)],
                                          discover=False)
    assert _kind(context) == "insufficient_evidence"


def test_absent_relationships_section_is_not_labelled_verified() -> None:
    context = build_analytical_context(statistics={"n": 1})
    assert context.sections["relationships"].kind is not AnalyticalKind.VERIFIED_RELATIONSHIP


# =========================================================================== TD-MYPY-004


def test_limitations_must_be_a_sequence_of_strings() -> None:
    with pytest.raises(ValidationError):
        build_analytical_context(limitations="one string")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        build_analytical_context(limitations=["ok", 3])  # type: ignore[list-item]
    with pytest.raises(ValidationError):
        build_analytical_context(warnings="one string")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ContextSection(status=SectionStatus.OMITTED, limitations="abc")  # type: ignore[arg-type]


def test_late_omission_records_one_limitation_string() -> None:
    stats = {"columns": {f"c{i}": {"mean": i * 1.5, "std": 2.0, "n": 100} for i in range(12)}}
    temporal = {"series": [{"name": f"s{i}", "slope": 0.1 * i, "n": 50} for i in range(12)]}
    seen = False
    for budget in range(2_048, 6_000, 64):
        try:
            context = build_analytical_context(statistics=stats, temporal=temporal,
                                               limits=ContextLimits(max_serialized_bytes=budget))
        except Exception:
            continue
        assert context.serialized_size_bytes() <= budget
        for key, section in context.sections.items():
            assert isinstance(section.limitations, tuple), key
            assert all(isinstance(item, str) for item in section.limitations), key
            if section.status is SectionStatus.OMITTED:
                seen = True
                assert len(section.limitations) == 1
                assert "omitted" in section.limitations[0]
        validate_analytical_context(context.to_dict())
    assert seen


# =========================================================================== NEW-PRIV-002


def test_dashboard_series_labels_are_digested_by_default(people: pd.DataFrame) -> None:
    result = aggregate_by_period(people, time_column="date", frequency="month",
                                 aggregations=[{"column": "amount", "fn": "sum", "name": "total"}],
                                 group_by=["الجوال"])
    dash = build_dashboard("d", [panel_from_temporal(result, panel_id="p", title="t",
                                                     value_columns=["total"])])
    _assert_absent(dash.to_json(), PEOPLE_CANARIES)
    doc = json.loads(dash.to_json())
    panel = doc["panels"][0]
    assert panel["privacy"]["label_policy"] == "digest"
    assert panel["privacy"]["label_columns"] == ["الجوال"]
    totals = sorted(row["total"] for row in panel["rows"])
    assert totals == sorted(result.frame["total"].tolist())
    clear = build_dashboard("d", [panel_from_temporal(result, panel_id="p", title="t",
                                                      value_columns=["total"],
                                                      label_policy="clear")])
    assert json.loads(clear.to_json())["panels"][0]["privacy"]["label_policy"] == "clear"
    _assert_present(clear.to_json(), PEOPLE_CANARIES)


def test_dashboard_financial_and_frequency_labels(people: pd.DataFrame) -> None:
    fin = financial_trend(people, time_column="date", frequency="month", revenue_column="amount",
                          cost_column="cost", group_by=["mail"])
    dash = build_dashboard("d", [panel_from_financial(fin, panel_id="f", title="t")])
    _assert_absent(dash.to_json(), PEOPLE_CANARIES)
    contacts = pd.DataFrame({"contact": ["fq1.canary@example.test"] * 2 + ["fq2.canary@example.test"]})
    freq = multi_value_frequencies(contacts, "contact")
    text = build_dashboard("f", [panel_from_frequencies(freq, panel_id="f", title="f")]).to_json()
    _assert_absent(text, {"freq_1": "fq1.canary", "freq_2": "fq2.canary"})
    with pytest.raises(ValidationError):
        panel_from_frequencies(freq, panel_id="f", title="f", label_policy="sometimes")


def test_dashboard_text_columns_are_labels_unless_structural(people: pd.DataFrame) -> None:
    from aidatasetkit.visualization.dashboard import _panel, panel_from_comparison

    canaries = {"table_mail": "tp1.canary@example.test", "table_nid": "NID-CANARY-TP-2"}
    frame = pd.DataFrame({"email": [canaries["table_mail"]], "national_id": [canaries["table_nid"]],
                          "n": [1]})
    panel = _panel(frame, panel_id="p", title="t", kind="table", x="email",
                   y=("national_id", "n"), units=None, source={})
    _assert_absent(build_dashboard("d", [panel]).to_json(), canaries)
    assert panel.privacy["label_columns"] == ["email", "national_id"]
    assert panel.rows[0]["n"] == 1
    cmp = compare_segments(people, segment_column="mail", segment_a="c0.canary@example.test",
                           segment_b="c1.canary@example.test", value_columns=["amount"])
    rows = build_dashboard("c", [panel_from_comparison(cmp, panel_id="c", title="t")]).to_dict()
    metrics = [row["metric"] for row in rows["panels"][0]["rows"]]
    assert metrics == cmp.frame["metric"].tolist()


def test_numeric_group_labels_are_scrubbed_from_evidence_rows() -> None:
    """Small integer labels cannot be matched by value; they are matched by column."""
    frame = pd.DataFrame({
        "client_ref": [101, 102, 103] * 3,
        "date": pd.to_datetime(["2024-01-05"] * 3 + ["2024-02-05"] * 3 + ["2024-03-05"] * 3),
        "amount": [5.0, 6.0, 7.0] * 3,
        "cost": [1.0] * 9,
    })
    fin = financial_trend(frame, time_column="date", frequency="month", revenue_column="amount",
                          cost_column="cost", group_by=["client_ref"])
    for payload in (result_payload(fin), fin):
        section = build_analytical_context(temporal=payload).to_dict()["sections"]["temporal"]
        evidence = section["payload"].get("evidence", section["payload"])
        refs = [row["client_ref"] for row in evidence["periods"]]
        assert refs and not any(ref in (101, 102, 103) for ref in refs)
