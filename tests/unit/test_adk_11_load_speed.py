"""ADK-11: the delimited load hot path is vectorized without changing results.

The byte gates and the code-token count now run in NumPy and Arrow; the re-read
of code columns is narrowed to the columns a gate matched in (quote-free files);
the per-record field-length test is skipped when no line can exceed the limit.
Every shortcut is compared here with the definition it replaces. Generated data
only.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.exceptions import FieldLengthLimitError
from aidatasetkit.ingestion import IngestionLimits, load_table
from aidatasetkit.ingestion import text_values
from aidatasetkit.ingestion.delimited import _per_record_field_limit
from aidatasetkit.ingestion.text_values import (
    _LONG_DIGITS_BYTES,
    _count_code_tokens,
    _count_code_tokens_vectorized,
    _gate_positions,
    _leading_zero_bytes,
    _phone_like_bytes,
)

_BYTES = b'0000123456789+-.eE,;|\t \v\x0c\x1c\x1f\r\n"ax'


def _regex_positions(data: bytes, delimiter: str) -> set[int]:
    """Every offset the two byte patterns flag, overlapping matches included."""
    leading = _leading_zero_bytes(delimiter)
    phone = _phone_like_bytes(delimiter)
    found: set[int] = set()
    for start in range(len(data) + 1):
        match = leading.match(data, start)
        if match is not None:
            found.add(match.end() - 2)
        match = phone.match(data, start)
        if match is not None:
            found.add(match.end() - 9)
        match = _LONG_DIGITS_BYTES.match(data, start)
        if match is not None:
            found.add(match.start())
    return found


@pytest.mark.parametrize("delimiter", [",", ";", "|", "\t"])
def test_the_numpy_gate_finds_exactly_the_regex_matches(delimiter):
    rng = random.Random(11)
    for _ in range(600):
        data = bytes(rng.choice(_BYTES) for _ in range(rng.randint(0, 60)))
        if rng.random() < 0.3:
            data += b"1234567890123456789"[: rng.randint(14, 19)]
        if rng.random() < 0.3:
            data += rng.choice([b"", b",", b"\n", b" "]) + b"+966500000001"[: rng.randint(8, 13)]
        expected = _regex_positions(data, delimiter)
        assert set(_gate_positions(data, delimiter).tolist()) == expected, data


@pytest.mark.parametrize("float_column", [False, True])
def test_the_vectorized_token_count_equals_the_python_count(float_column):
    rng = random.Random(5)
    alphabet = list("0123456789+-. eE\t\n\r\v\x1c\x1f\x85\xa0٠١٢")
    tokens = ["01", "-007", " 1234567890123456 ", "0١", "\v01", "\x8501", "١٢٣"]
    tokens += ["+966500000001", " +12345678 ", "+1234567", "+1234567890123456", "+٩٦٦٥٠٠٠٠٠٠٠١"]
    tokens += [
        "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 22))) for _ in range(5000)
    ]
    series = pd.Series(tokens, dtype=object)
    assert _count_code_tokens_vectorized(series, float_column=float_column) == _count_code_tokens(
        tokens, float_column=float_column
    )
    for token in tokens[:400]:
        one = pd.Series([token], dtype=object)
        assert _count_code_tokens_vectorized(one, float_column=float_column) == _count_code_tokens(
            [token], float_column=float_column
        )


def _write_files(folder: Path) -> list[Path]:
    rng = np.random.default_rng(3)
    n = 3000
    files = []
    plain = pd.DataFrame(
        {
            "id": np.arange(n),
            "account": [f"{v:06d}" for v in rng.integers(0, 999_999, n)],
            "ratio": rng.random(n),
            "qty": rng.integers(0, 100, n),
            "note": rng.choice(["", "NA", "None", "ok"], n),
            "big": [str(10**16 + int(v)) for v in rng.integers(0, 10**6, n)],
        }
    )
    files.append(folder / "plain.csv")
    plain.to_csv(files[-1], index=False)
    files.append(folder / "quoted.csv")
    plain.to_csv(files[-1], index=False, quoting=1)
    rows = ["k;v;w"] + [
        f"{i};{'-007' if i == 5 else i};{'12345678901234567' if i == 7 else round(i / 3, 6)}"
        for i in range(n)
    ]
    files.append(folder / "semi.csv")
    files[-1].write_bytes(("\r\n".join(rows) + "\r\n").encode())
    rows = ["a\tb\tc"] + [
        f"{i}\t{' 0' + str(i % 9) if i % 101 == 0 else i}\t{i * 2}" for i in range(n)
    ]
    files.append(folder / "tab.tsv")
    files[-1].write_text("\n".join(rows) + "\n")
    files.append(folder / "header_only_code.csv")
    files[-1].write_text("01,02\n" + "\n".join(f"{i},{i * 2}" for i in range(1, n)) + "\n")
    return files


def test_narrowing_the_reread_changes_no_result(tmp_path, monkeypatch):
    for path in _write_files(tmp_path):
        narrowed = load_table(path)
        with monkeypatch.context() as patch:
            patch.setattr(text_values, "_code_columns_from_bytes", lambda *_: None)
            every_numeric = load_table(path)
        pd.testing.assert_frame_equal(narrowed.frame, every_numeric.frame)
        assert narrowed.metadata.warnings == every_numeric.metadata.warnings


def test_codes_are_still_kept_as_text(tmp_path):
    loaded = {path.name: load_table(path) for path in _write_files(tmp_path)}
    plain = loaded["plain.csv"].frame
    assert plain["account"].map(type).eq(str).all()
    assert pd.api.types.is_integer_dtype(plain["big"].dtype)  # an int64 column holds it exactly
    assert pd.api.types.is_float_dtype(plain["ratio"].dtype)
    assert loaded["semi.csv"].frame["v"].iloc[5] == "-007"
    assert loaded["semi.csv"].frame["w"].iloc[7] == "12345678901234567"
    assert loaded["tab.tsv"].frame["b"].iloc[0] == " 00"
    assert pd.api.types.is_integer_dtype(loaded["header_only_code.csv"].frame["01"].dtype)


def test_a_control_space_before_a_leading_zero_is_a_code(tmp_path):
    """The gate now admits every ASCII space Python's \\s does (was space and tab)."""
    path = tmp_path / "vt.csv"
    path.write_bytes(b"a,b\n1,\x0b01\n2,3\n")
    frame = load_table(path).frame
    assert frame["b"].tolist() == ["\x0b01", "3"]


def test_the_field_length_limit_is_still_enforced(tmp_path):
    long_field = "x" * 200
    for name, text in {
        "plain.csv": f"a,b\n1,{long_field}\n",
        "quoted.csv": f'a,b\n1,"{long_field}"\n',
        "multiline.csv": f'a,b\n1,"{long_field[:100]}\n{long_field[:150]}"\n',
    }.items():
        path = tmp_path / name
        path.write_text(text)
        with pytest.raises(FieldLengthLimitError):
            load_table(path, limits=IngestionLimits(max_field_length=180))
        assert load_table(path, limits=IngestionLimits(max_field_length=400)).frame.shape == (1, 2)


def test_the_record_check_is_skipped_only_when_no_line_can_exceed():
    assert _per_record_field_limit(10, b"a,b\n1,2\n") is None
    assert _per_record_field_limit(3, b"a,b\n1,2345\n") == 3
    assert _per_record_field_limit(10, b'a,b\n1,"2"\n') == 10
    assert _per_record_field_limit(10, None) == 10
    assert _per_record_field_limit(None, b"a\n") is None
