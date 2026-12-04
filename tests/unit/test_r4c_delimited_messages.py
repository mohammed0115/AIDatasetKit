"""NEW-R3A-002 (R4-C): a stray quote under delimiter auto-detection.

The file is still refused; the message now names the quoting fault and its line
(as with ``delimiter=','``) instead of "different numbers of fields ... between
3 and 3 fields", which contradicted itself. A file whose widths really differ
keeps the width message.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from aidatasetkit.core.exceptions import MalformedInputError
from aidatasetkit.ingestion import load_table
from aidatasetkit.ingestion.types import LoadOptions

STRAY = 'id,amount,note\n1,5,plain\n2,10,=HYPERLINK("a","c")\n3,7,x\n'


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "data.csv"
    path.write_bytes(text.encode("utf-8"))
    return path


def test_detected_delimiter_reports_the_quoting_fault_and_its_line(tmp_path: Path) -> None:
    path = _write(tmp_path, STRAY)
    with pytest.raises(MalformedInputError) as caught:
        load_table(path)
    message = str(caught.value)
    assert "malformed quoting near line 3" in message
    assert "','" in message
    assert "different numbers of fields" not in message
    assert "between 3 and 3" not in message


def test_explicit_delimiter_message_is_unchanged(tmp_path: Path) -> None:
    path = _write(tmp_path, STRAY)
    with pytest.raises(MalformedInputError) as caught:
        load_table(path, options=LoadOptions(delimiter=","))
    assert str(caught.value) == (
        "data.csv: malformed quoting near line 3. Check for an unclosed or stray "
        "quote character."
    )


def test_genuinely_ragged_rows_keep_the_width_message(tmp_path: Path) -> None:
    path = _write(tmp_path, "a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
    with pytest.raises(MalformedInputError) as caught:
        load_table(path)
    message = str(caught.value)
    assert "different numbers of fields" in message
    assert "between 2 and 4 fields" in message


def test_ragged_rows_before_a_stray_quote_keep_the_width_message(tmp_path: Path) -> None:
    # The first fault in the file is the width change, so that is reported.
    path = _write(tmp_path, 'a,b,c\n1,2\n3,4,x"y"z\n')
    with pytest.raises(MalformedInputError) as caught:
        load_table(path)
    assert "different numbers of fields" in str(caught.value)


def test_a_well_formed_quoted_file_still_loads(tmp_path: Path) -> None:
    path = _write(tmp_path, 'id,note\n1,"a,b"\n2,"say ""hi"""\n')
    frame = load_table(path).frame
    assert list(frame["note"]) == ["a,b", 'say "hi"']
