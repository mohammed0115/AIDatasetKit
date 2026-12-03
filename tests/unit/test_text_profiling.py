"""Exact full-population text summaries and their bounded evidence surfaces."""

from __future__ import annotations

import datetime as dt
import json

import pandas as pd
import pytest

from aidatasetkit.core import ColumnKind, KitConfig, Severity, TextSummary
from aidatasetkit.core.exceptions import EvidenceError, ValidationError
from aidatasetkit.evidence import (
    ARTIFACT_SCHEMA_VERSION,
    AuditBuilder,
    canonical_json,
    publish_run,
    read_current,
    render_report,
)
from aidatasetkit.evidence.types import ColumnEvidence, LabelRef
from aidatasetkit.profiling import DataProfiler, DataQualityInspector
from aidatasetkit.profiling.checks import DEFAULT_CHECKS, check_empty_strings
from aidatasetkit.profiling.context import QualityContext


def _profile(frame: pd.DataFrame):
    return DataProfiler().profile(frame)


def _empty_string_issues(frame: pd.DataFrame):
    profile = _profile(frame)
    context = QualityContext(
        profile=profile,
        config=KitConfig(),
        target=None,
        target_profile=None,
    )
    return check_empty_strings(frame, context)


class TestTextEligibility:
    def test_string_dtype_including_all_missing_and_empty_columns(self):
        frame = pd.DataFrame(
            {
                "text": pd.Series(["a", pd.NA], dtype="string"),
                "all_missing": pd.Series([pd.NA, pd.NA], dtype="string"),
                "no_rows": pd.Series([], dtype="string"),
            }
        )
        profile = _profile(frame)
        assert profile.column("text").text.value_count == 1
        assert profile.column("all_missing").text == TextSummary(0, 0, None, None, None)
        assert profile.column("no_rows").text == TextSummary(0, 0, None, None, None)

    def test_string_object_and_categorical_are_eligible(self):
        frame = pd.DataFrame(
            {
                "string": pd.Series(["a", "bb"], dtype="string"),
                "object": pd.Series(["a", "bb"], dtype=object),
                "category": pd.Series(pd.Categorical(["a", "bb"])),
            }
        )
        profile = _profile(frame)
        assert all(profile.column(name).text.value_count == 2 for name in frame.columns)
        assert all(profile.column(name).detected_kind is ColumnKind.CATEGORICAL for name in frame)

    @pytest.mark.parametrize(
        "values",
        [
            [None, None],
            ["text", 4],
            ["text", True],
            ["text", b"bytes"],
            ["text", object()],
            [b"bytes", b"more bytes"],
            [1, 2],
            [True, False],
            [dt.date(2025, 1, 1), dt.datetime(2025, 1, 2)],
            [pd.Timestamp("2025-01-01"), pd.Timestamp("2025-01-02")],
        ],
    )
    def test_object_columns_with_nontext_values_are_not_coerced(self, values):
        frame = pd.DataFrame({"value": pd.Series(values, dtype=object)})
        column = _profile(frame).column("value")
        assert column.text is None

    def test_all_missing_categorical_is_not_inferred_from_empty_domain(self):
        values = pd.Series(pd.Categorical([None, None], categories=["known"]))
        assert _profile(pd.DataFrame({"value": values})).column("value").text is None

    def test_bytearray_is_not_coerced_even_though_other_profiling_rejects_it(self):
        from aidatasetkit.profiling.profiler import _text_summary

        assert _text_summary(pd.Series([bytearray(b"mutable")], dtype=object)) is None

    def test_text_summary_does_not_change_kind_or_mutate_source(self):
        frame = pd.DataFrame(
            {
                "labels": pd.Series(["x", "", pd.NA], dtype="string"),
                "date_text": ["2025-01-01", "2025-01-02", "2025-01-03"],
            }
        )
        before = frame.copy(deep=True)
        before_kinds = _profile(frame)
        after = _profile(frame)
        pd.testing.assert_frame_equal(frame, before)
        assert [item.detected_kind for item in after.column_profiles] == [
            item.detected_kind for item in before_kinds.column_profiles
        ]


class TestExactTextSummary:
    def test_empty_and_nonempty_values_include_null_separation(self):
        frame = pd.DataFrame(
            {"value": pd.Series(["", " ", "\t", "\n", "abc", pd.NA], dtype="string")}
        )
        profile = _profile(frame)
        summary = profile.column("value").text
        assert summary.value_count == 5
        assert summary.empty_string_count == 1
        assert summary.min_length == 0
        assert summary.max_length == 3
        assert summary.mean_length == pytest.approx(1.2)
        assert profile.column("value").missing_count == 1

    def test_unicode_lengths_are_python_code_points_without_normalization(self):
        values = ["A", "عربي", "é", "e\u0301", "𝄞"]
        summary = _profile(pd.DataFrame({"value": values})).column("value").text
        lengths = [1, 4, 1, 2, 1]
        assert summary.min_length == 1
        assert summary.max_length == 4
        assert summary.mean_length == pytest.approx(sum(lengths) / len(lengths))
        assert summary.value_count == len(values)

    def test_final_row_is_included_and_only_scalar_accumulators_are_recorded(self):
        summary = _profile(pd.DataFrame({"value": ["x", "y", "z" * 1000]})).column(
            "value"
        ).text
        assert summary.value_count == 3
        assert summary.max_length == 1000
        assert set(summary.to_dict()) == {
            "value_count",
            "empty_string_count",
            "min_length",
            "max_length",
            "mean_length",
        }

    def test_empty_value_is_a_zero_in_every_length_statistic(self):
        summary = _profile(pd.DataFrame({"value": ["", "", ""]})).column("value").text
        assert summary.empty_string_count == 3
        assert summary.min_length == summary.max_length == 0
        assert summary.mean_length == 0

    def test_typed_summary_round_trip_and_validation(self):
        summary = TextSummary(2, 1, 0, 3, 1.5)
        assert TextSummary.from_dict(summary.to_dict()) == summary
        with pytest.raises(ValidationError, match="exactly"):
            TextSummary.from_dict({**summary.to_dict(), "raw_values": ["secret"]})
        with pytest.raises(ValidationError, match="inconsistent"):
            TextSummary(1, 0, 0, 1, 1.0)


class TestEmptyStringQualityCheck:
    def test_default_check_registry_and_exact_finding_details(self):
        assert check_empty_strings in DEFAULT_CHECKS
        frame = pd.DataFrame(
            {
                "target": pd.Series(["", "yes", pd.NA, "no"], dtype="string"),
                "customer_id": pd.Series(["", "id-1", "id-2", "id-3"], dtype="string"),
            }
        )
        profile = _profile(frame)
        issues = check_empty_strings(
            frame,
            QualityContext(
                profile=profile,
                config=KitConfig(),
                target="target",
                target_profile=None,
                id_column="customer_id",
            ),
        )
        assert {issue.column for issue in issues} == {"target", "customer_id"}
        assert len(issues) == 2
        target_issue = next(issue for issue in issues if issue.column == "target")
        assert target_issue.severity is Severity.INFO
        assert target_issue.requires_review is False
        assert target_issue.details == {"affected_count": 1, "affected_ratio": 0.25}
        assert "yes" not in json.dumps([issue.to_dict() for issue in issues])
        assert "id-1" not in json.dumps([issue.to_dict() for issue in issues])
        default_report = DataQualityInspector().inspect(
            frame, target="target", id_column="customer_id", profile=profile
        )
        assert len(default_report.by_code("empty_strings")) == 2

    def test_no_finding_without_empty_strings_or_for_zero_rows(self):
        assert _empty_string_issues(pd.DataFrame({"value": [" ", "\t", "\n"]})) == []
        empty = pd.DataFrame({"value": pd.Series([], dtype="string")})
        assert _empty_string_issues(empty) == []

    def test_the_finding_does_not_change_audit_verdict(self):
        base = ["a", "b", "c", "d"] * 10
        ordinary = pd.DataFrame({"text": base})
        with_empty = pd.DataFrame({"text": [""] + base[1:]})
        first = AuditBuilder().build(
            ordinary,
            profile=_profile(ordinary),
            quality=DataQualityInspector().inspect(ordinary),
        )
        second = AuditBuilder().build(
            with_empty,
            profile=_profile(with_empty),
            quality=DataQualityInspector().inspect(with_empty),
        )
        assert any(issue.code == "empty_strings" for issue in second.findings)
        assert all(
            finding.severity.value == "info" and not finding.requires_review
            for finding in second.findings
            if finding.code == "empty_strings"
        )
        assert first.verdict is second.verdict


class TestTextEvidence:
    def test_evidence_round_trip_and_html_redaction(self, tmp_path):
        secret = "PRIVATE_TEXT_MUST_NOT_APPEAR"
        label = "<script>text</script>"
        frame = pd.DataFrame(
            {label: pd.Series([secret, "", pd.NA], dtype="string")}
        )
        profile = _profile(frame)
        quality = DataQualityInspector().inspect(frame, profile=profile)
        artifact = AuditBuilder().build(frame, profile=profile, quality=quality)
        payload = artifact.to_dict()
        column = payload["columns"][0]
        assert column["text"] == profile.column(label).text.to_dict()
        assert column["text"]["value_count"] == 2
        assert ARTIFACT_SCHEMA_VERSION == "1.6"

        html = render_report(payload)
        assert "minimum length (Unicode code points)" in html
        assert "&lt;script&gt;text&lt;/script&gt;" in html
        assert "<script>text</script>" not in html
        assert secret not in canonical_json(payload)
        assert secret not in html

        publish_run(
            tmp_path,
            {"audit.json": canonical_json(payload), "report.html": html},
        )
        decoded = read_current(tmp_path).json("audit.json")
        assert decoded == json.loads(canonical_json(payload))
        assert TextSummary.from_dict(decoded["columns"][0]["text"]) == profile.column(
            label
        ).text

    def test_ineligible_column_has_null_summary_and_evidence_validation_is_strict(self):
        frame = pd.DataFrame({"numeric": [1, 2]})
        artifact = AuditBuilder().build(frame, profile=_profile(frame))
        assert artifact.to_dict()["columns"][0]["text"] is None

        valid = artifact.columns[0]
        with pytest.raises(EvidenceError, match="value_count"):
            ColumnEvidence(
                name=LabelRef.of("text"),
                detected_kind="categorical",
                pandas_dtype="string",
                count=2,
                missing_count=0,
                missing_ratio=0,
                unique_count=2,
                unique_ratio=1,
                is_constant=False,
                is_near_constant=False,
                is_high_cardinality=False,
                is_id_like=False,
                infinite_count=0,
                text={
                    "value_count": 1,
                    "empty_string_count": 0,
                    "min_length": 1,
                    "max_length": 1,
                    "mean_length": 1,
                },
            )
        assert valid.text is None

    def test_fingerprints_are_deterministic_and_do_not_change_config_identity(self):
        frame = pd.DataFrame({"text": ["alpha", "", "omega"]})
        profile = _profile(frame)
        first = AuditBuilder().build(frame, profile=profile, created_at="fixed")
        second = AuditBuilder().build(frame, profile=profile, created_at="fixed")
        assert canonical_json(first.to_dict()) == canonical_json(second.to_dict())
        assert first.dataset.fingerprint == second.dataset.fingerprint
        assert first.config.fingerprint == second.config.fingerprint
        assert first.semantic_fingerprint == second.semantic_fingerprint
        assert first.schema_version == "1.6"
