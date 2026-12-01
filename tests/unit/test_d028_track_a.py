"""Focused acceptance for D-028 Track A (G1/G2 residuals)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from aidatasetkit.core.exceptions import UnsupportedFormatError
from aidatasetkit.ingestion import LoadOptions, load_table, refuse_postgresql
from aidatasetkit.profiling import DataProfiler, DataQualityInspector
from aidatasetkit.profiling.context import DomainRule


def test_g1_10_xml_reader(tmp_path: Path) -> None:
    path = tmp_path / "rows.xml"
    path.write_text(
        "<rows><row id='1'><name>a</name><spend>10</spend></row>"
        "<row id='2'><name>b</name><spend>20</spend></row></rows>",
        encoding="utf-8",
    )
    loaded = load_table(path)
    assert list(loaded.frame.columns) == ["id", "name", "spend"]
    assert len(loaded.frame) == 2
    assert loaded.metadata.format.value == "xml"


def test_g1_11_yaml_reader(tmp_path: Path) -> None:
    path = tmp_path / "rows.yaml"
    path.write_text("- name: a\n  spend: 10\n- name: b\n  spend: 20\n", encoding="utf-8")
    loaded = load_table(path)
    assert len(loaded.frame) == 2
    assert loaded.frame.loc[0, "name"] == "a"
    assert loaded.metadata.format.value == "yaml"


def test_g1_15_postgresql_refused() -> None:
    with pytest.raises(UnsupportedFormatError, match="remote_db_unsupported"):
        refuse_postgresql("postgresql://example")


def test_g1_17_encoding_detection(tmp_path: Path) -> None:
    path = tmp_path / "cp1256.csv"
    path.write_bytes("name,value\nمشروب,1\n".encode("cp1256"))
    loaded = load_table(path, options=LoadOptions(detect_encoding=True))
    assert loaded.metadata.encoding == "cp1256"
    assert len(loaded.frame) == 1


def test_g2_profile_shape_and_signs() -> None:
    frame = pd.DataFrame(
        {
            "spend": [1.0, 2.0, 3.0, 0.0, -1.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "notes": ["ok", "", "ok", "", "x", "y", "z", "a", "b", "c"],
        }
    )
    original = frame.copy()
    profile = DataProfiler().profile(frame)
    numeric = profile.column("spend").numeric
    assert numeric is not None
    assert numeric.skewness is not None
    assert numeric.kurtosis is not None
    assert numeric.histogram_bins is not None
    assert numeric.zero_count == 1
    assert numeric.negative_count == 1
    text = profile.column("notes").text
    assert text is not None
    assert text.empty_string_count == 2
    assert text.min_length is not None
    pd.testing.assert_frame_equal(frame, original)


def test_g2_domain_rules_and_affected_rows() -> None:
    frame = pd.DataFrame({"age": [10, 200, 30, None], "branch": ["N", "S", "N", "E"]})
    report = DataQualityInspector().inspect(
        frame,
        domain_rules=[DomainRule(column="age", minimum=0, maximum=120)],
    )
    domain = report.by_code("domain_rule_violation")
    assert len(domain) == 1
    assert domain[0].affected_row_count == 1
    assert domain[0].affected_row_ratio == pytest.approx(0.25)
    for issue in report.issues:
        assert issue.affected_row_count is not None
        assert issue.affected_row_ratio is not None
        assert "affected_row_count" in issue.details
