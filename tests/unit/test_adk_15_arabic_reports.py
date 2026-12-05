"""ADK-15: Arabic reports (lang/dir, RTL sheets, message catalogue). Generated data."""

from __future__ import annotations

import pandas as pd
import pytest

from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.core.messages import (
    MESSAGE_CATALOGUES,
    SUPPORTED_LANGUAGES,
    message,
    text_direction,
)
from aidatasetkit.evidence import AuditBuilder, render_report
from aidatasetkit.profiling import DataProfiler, DataQualityInspector
from aidatasetkit.visualization.exports import export_excel


@pytest.fixture(scope="module")
def payload():
    frame = pd.DataFrame(
        {"المدينة": ["الرياض", "جدة"] * 20, "x": list(range(40)), "k": ["ثابت"] * 40}
    )
    profile = DataProfiler().profile(frame)
    quality = DataQualityInspector().inspect(frame, profile=profile)
    return AuditBuilder().build(frame, profile=profile, quality=quality).to_dict()


def test_the_default_report_is_unchanged_english_ltr(payload):
    page = render_report(payload)
    assert '<html lang="en">' in page  # byte-identical to earlier reports
    assert "<h1>AIDatasetKit audit</h1>" in page
    assert "<h2>Columns</h2>" in page


def test_an_arabic_report_is_rtl_with_translated_headings(payload):
    page = render_report(payload, language="ar")
    assert '<html lang="ar" dir="rtl">' in page
    assert "<h2>الأعمدة</h2>" in page
    assert "<h2>Columns</h2>" not in page
    assert f"<h1>{message('report.title', 'ar')}</h1>" in page
    # Data and finding codes are not translated.
    assert "constant_column" in page


def test_language_is_validated(payload):
    with pytest.raises(ValidationError, match="language"):
        render_report(payload, language="fr")


def test_catalogues_only_use_english_ids_and_fall_back():
    english = MESSAGE_CATALOGUES["en"]
    for language in SUPPORTED_LANGUAGES:
        assert set(MESSAGE_CATALOGUES[language]) <= set(english)
        for message_id in english:
            assert message(message_id, language)
    assert text_direction("ar") == "rtl" and text_direction("en") == "ltr"
    with pytest.raises(ValidationError):
        message("no.such.id")


@pytest.mark.parametrize("neutralize", [True, False])
def test_xlsx_right_to_left(tmp_path, neutralize):
    pytest.importorskip("openpyxl")
    import zipfile

    frame = pd.DataFrame({"المدينة": ["الرياض", "=1+1"]})
    rtl = tmp_path / "rtl.xlsx"
    ltr = tmp_path / "ltr.xlsx"
    export_excel(frame, rtl, right_to_left=True, neutralize_formulas=neutralize)
    export_excel(frame, ltr, neutralize_formulas=neutralize)

    # Read the sheet XML directly: openpyxl 3.1.0 (floor stack) leaks a file
    # handle in load_workbook, which the warnings gate turns into a failure.
    def sheet_xml(path):
        with zipfile.ZipFile(path) as archive:
            name = next(n for n in archive.namelist() if n.startswith("xl/worksheets/sheet"))
            return archive.read(name).decode("utf-8"), b"".join(
                archive.read(n) for n in archive.namelist() if n.endswith(".xml")
            ).decode("utf-8")

    rtl_sheet, rtl_all = sheet_xml(rtl)
    ltr_sheet, _ = sheet_xml(ltr)
    assert 'rightToLeft="1"' in rtl_sheet
    assert "rightToLeft" not in ltr_sheet or 'rightToLeft="0"' in ltr_sheet
    assert "المدينة" in rtl_all


def test_xlsx_right_to_left_must_be_bool(tmp_path):
    with pytest.raises(ValidationError, match="right_to_left"):
        export_excel(pd.DataFrame({"a": [1]}), tmp_path / "x.xlsx", right_to_left="yes")
