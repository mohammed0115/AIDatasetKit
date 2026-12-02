"""G10-W2: unsupported-format + internal-error contracts (G10-10, G10-16)."""

from __future__ import annotations

from pathlib import Path

import pytest

import sys

from aidatasetkit.core.exceptions import InternalError, UnsupportedFormatError
from aidatasetkit.ingestion import load_table
from aidatasetkit.ingestion.formats import resolve_format

# cli/__init__.py shadows the submodule name; use the loaded module object.
import aidatasetkit.cli.main  # noqa: F401

cli_mod = sys.modules["aidatasetkit.cli.main"]


def test_g10_10_unsupported_format_is_library_exception(tmp_path: Path) -> None:
    path = tmp_path / "notes.docx"
    path.write_bytes(b"not-a-table")
    with pytest.raises(UnsupportedFormatError):
        resolve_format(path)
    with pytest.raises(UnsupportedFormatError):
        load_table(path)


def test_g10_10_cli_reports_unsupported_format(tmp_path: Path) -> None:
    path = tmp_path / "x.bin"
    path.write_bytes(b"\x00\x01")
    code = cli_mod.main(["audit", str(path), "--output", str(tmp_path / "out")])
    assert code != 0


def test_g10_16_internal_error_safe_message() -> None:
    err = InternalError()
    assert err.code == "INTERNAL_ERROR"
    assert "unexpected" in str(err).lower()
    assert "password" not in str(err).lower()


def test_g10_16_cli_maps_unexpected_to_internal_error(monkeypatch, tmp_path: Path) -> None:
    path = tmp_path / "ok.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")

    def boom(*_args, **_kwargs):
        raise RuntimeError("secret-token-should-not-leak-as-success")

    monkeypatch.setattr(cli_mod, "_audit", boom)
    code = cli_mod.main(["audit", str(path), "--output", str(tmp_path / "out")])
    assert code != 0
