"""ADK-2: export_csv writes an optional UTF-8 BOM and a fixed line ending.

Generated data only.
"""

from __future__ import annotations

import pandas as pd
import pytest

from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.visualization.exports import CSV_LINE_TERMINATORS, export_csv


def _frame() -> pd.DataFrame:
    return pd.DataFrame({"المدينة": ["الرياض", "جدة"], "value": [1, 2]})


def test_default_is_utf8_without_bom_and_lf_on_every_platform(tmp_path):
    path = tmp_path / "out.csv"
    result = export_csv(_frame(), path)
    data = path.read_bytes()
    assert not data.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in data
    assert data.count(b"\n") == 3
    assert data.decode("utf-8").splitlines()[0] == "المدينة,value"
    assert any("no BOM" in item for item in result.assumptions)


def test_bom_writes_utf8_sig(tmp_path):
    path = tmp_path / "out.csv"
    result = export_csv(_frame(), path, bom=True)
    data = path.read_bytes()
    assert data.startswith(b"\xef\xbb\xbf")
    assert data.count(b"\xef\xbb\xbf") == 1
    assert pd.read_csv(path, encoding="utf-8-sig").columns[0] == "المدينة"
    assert any("utf-8-sig" in item for item in result.assumptions)


def test_crlf_on_request(tmp_path):
    path = tmp_path / "out.csv"
    export_csv(_frame(), path, line_terminator="\r\n", bom=True)
    data = path.read_bytes()
    assert data.count(b"\r\n") == 3
    assert data.replace(b"\r\n", b"").count(b"\n") == 0


@pytest.mark.parametrize("bad", ["\r", ";", "", None, b"\n"])
def test_other_line_terminators_are_refused(tmp_path, bad):
    with pytest.raises(ValidationError, match="line_terminator"):
        export_csv(_frame(), tmp_path / "x.csv", line_terminator=bad)
    assert not (tmp_path / "x.csv").exists()


@pytest.mark.parametrize("bad", [1, "yes", None])
def test_bom_must_be_a_bool(tmp_path, bad):
    with pytest.raises(ValidationError, match="bom"):
        export_csv(_frame(), tmp_path / "x.csv", bom=bad)


def test_formula_neutralisation_still_applies(tmp_path):
    path = tmp_path / "out.csv"
    export_csv(pd.DataFrame({"a": ["=1+1"]}), path, bom=True, line_terminator="\r\n")
    assert path.read_bytes() == b"\xef\xbb\xbfa\r\n'=1+1\r\n"


def test_the_accepted_set_is_documented():
    assert CSV_LINE_TERMINATORS == ("\n", "\r\n")
