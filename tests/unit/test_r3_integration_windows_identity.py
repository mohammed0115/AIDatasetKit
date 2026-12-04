"""R3 integration: the CSV snapshot must not refuse every file on Windows.

CI run 47337621817 failed on all Windows jobs: os.fstat (handle) and os.stat
(path) report st_dev/st_ino differently there, and R3-C compared the two, so
every CSV was "changed while it was being read". This simulates that platform
behaviour on any OS.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import aidatasetkit.ingestion.loader as loader
from aidatasetkit.core.exceptions import MalformedInputError
from aidatasetkit.ingestion.loader import load_table


def _windows_like_fstat(monkeypatch: pytest.MonkeyPatch) -> None:
    real = os.fstat

    def fstat(fd: int) -> os.stat_result:
        st = real(fd)
        fields = list(st)
        fields[1] += 1_000_003  # st_ino as the handle API reports it
        fields[2] += 7          # st_dev likewise
        return os.stat_result(fields, {
            "st_mtime_ns": st.st_mtime_ns, "st_ctime_ns": st.st_ctime_ns,
            "st_atime_ns": st.st_atime_ns,
        })

    monkeypatch.setattr(loader.os, "fstat", fstat)
    monkeypatch.setattr(loader, "_ON_WINDOWS", True)


def test_a_stable_csv_loads_when_stat_and_fstat_disagree(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "d.csv"
    path.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    _windows_like_fstat(monkeypatch)
    frame = load_table(path).frame
    assert frame.shape == (2, 2) and frame["a"].tolist() == [1, 3]


def test_a_rewrite_is_still_refused_when_stat_and_fstat_disagree(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "d.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    _windows_like_fstat(monkeypatch)
    real = loader.pd.read_csv

    def rewrite_then_parse(source, *args, **kwargs):
        path.write_text("a,b\n1,2\n9,9\n", encoding="utf-8")
        return real(source, *args, **kwargs)

    monkeypatch.setattr(loader.pd, "read_csv", rewrite_then_parse)
    with pytest.raises(MalformedInputError, match="changed while it was being read"):
        load_table(path)
