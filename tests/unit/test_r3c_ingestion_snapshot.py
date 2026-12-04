"""R3-C: delimited files are validated and parsed from one bounded snapshot (RV-005).

Oracle: the bytes pandas is handed (captured by a spy) compared with the bytes
on disk at each moment, the filesystem (file replaced, truncated, appended to,
rewritten in place) and ``pandas.read_csv`` of the original content.
"""

from __future__ import annotations

import io
import os
import types
from pathlib import Path

import pandas as pd
import pytest
from _bounded_child import run_bounded

from aidatasetkit.core.exceptions import (
    FieldLengthLimitError,
    FileSizeLimitError,
    InputNotFoundError,
    MalformedInputError,
)
from aidatasetkit.ingestion import loader
from aidatasetkit.ingestion.loader import load_table
from aidatasetkit.ingestion.types import IngestionLimits

ORIGINAL = b"h,v\nok,1\nfine,2\n"
SWAPPED = b"h,v\n" + b"Z" * 80 + b",1\n"
LIMITS = IngestionLimits(max_source_bytes=1000, max_field_length=10)


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "s.csv"
    path.write_bytes(ORIGINAL)
    return path


@pytest.fixture
def pandas_saw(monkeypatch) -> list[bytes]:
    """Every byte string pandas.read_csv was asked to parse (a path is marked)."""
    seen: list[bytes] = []
    real = pd.read_csv

    def spy(source, *args, **kwargs):
        if isinstance(source, (str, os.PathLike)):
            # pandas re-opening the path is the RV-005 window: recorded as such.
            seen.append(b"<re-opened path>" + Path(source).read_bytes())
        else:
            seen.append(source.getvalue())
        return real(source, *args, **kwargs)

    monkeypatch.setattr(loader.pd, "read_csv", spy)
    return seen


def test_pandas_parses_the_validated_snapshot_not_the_path(source: Path, pandas_saw) -> None:
    table = load_table(source, limits=LIMITS)
    assert pandas_saw == [ORIGINAL]
    assert table.frame.equals(pd.read_csv(io.BytesIO(ORIGINAL)))


@pytest.mark.parametrize("change", ["rewrite", "replace", "truncate", "append"])
def test_a_change_after_validation_never_reaches_pandas(
    source: Path, pandas_saw, monkeypatch, change: str
) -> None:
    real = loader.plan_delimited

    def plan_then_change(*args, **kwargs):
        plan = real(*args, **kwargs)
        if change == "rewrite":
            source.write_bytes(SWAPPED)
        elif change == "replace":
            other = source.with_name("other.csv")
            other.write_bytes(SWAPPED)
            os.replace(other, source)
        elif change == "truncate":
            with open(source, "r+b") as handle:
                handle.truncate(4)
        else:
            with open(source, "ab") as handle:
                handle.write(b"Z" * 80 + b",3\n")
        return plan

    monkeypatch.setattr(loader, "plan_delimited", plan_then_change)
    with pytest.raises(MalformedInputError, match="changed while it was being read"):
        load_table(source, limits=LIMITS)
    # pandas only ever saw the bytes that were validated.
    assert pandas_saw == [ORIGINAL]


class _ChangingHandle:
    """A file object whose first read happens after the file was changed on disk."""

    def __init__(self, handle, path: Path, change: str) -> None:
        self._handle = handle
        self._path = path
        self._change = change
        self._done = False

    def read(self, size: int = -1) -> bytes:
        if not self._done:
            self._done = True
            if self._change == "truncate":
                with open(self._path, "r+b") as other:
                    other.truncate(4)
            elif self._change == "append":
                with open(self._path, "ab") as other:
                    other.write(b"Z" * 80 + b",3\n")
            else:  # rewrite in place, same size, different content
                with open(self._path, "r+b") as other:
                    other.write(ORIGINAL.replace(b"ok", b"KO"))
        return self._handle.read(size)

    def __getattr__(self, name):
        return getattr(self._handle, name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._handle.close()
        return False


@pytest.mark.parametrize("change", ["truncate", "append", "rewrite_same_size"])
def test_a_change_during_the_read_is_refused_or_read_consistently(
    source: Path, pandas_saw, monkeypatch, change: str
) -> None:
    proxy = types.SimpleNamespace(**{name: getattr(os, name) for name in dir(os)
                                     if not name.startswith("__")})
    proxy.fdopen = lambda fd, *a, **k: _ChangingHandle(os.fdopen(fd, *a, **k), source, change)
    monkeypatch.setattr(loader, "os", proxy)
    try:
        table = load_table(source, limits=LIMITS)
    except MalformedInputError:
        assert pandas_saw == []  # refused before pandas parsed anything
        return
    # Accepted only if it is exactly one consistent version, validated and parsed alike.
    assert len(pandas_saw) == 1
    assert table.frame.equals(pd.read_csv(io.BytesIO(pandas_saw[0])))
    assert pandas_saw[0] in (ORIGINAL, ORIGINAL.replace(b"ok", b"KO"))


def test_the_original_r1_sec007_window_is_still_refused(source: Path, monkeypatch) -> None:
    real = loader.plan_delimited

    def plan_then_swap(*args, **kwargs):
        plan = real(*args, **kwargs)
        source.write_bytes(b"h,v\n" + b"x" * 5000 + b",2\n")
        return plan

    monkeypatch.setattr(loader, "plan_delimited", plan_then_swap)
    with pytest.raises((MalformedInputError, FieldLengthLimitError)):
        load_table(source, limits=LIMITS)


def test_a_file_grown_after_the_size_check_is_refused_with_a_bounded_read(tmp_path: Path) -> None:
    path = tmp_path / "grow.csv"
    path.write_bytes(ORIGINAL)
    grown_mb = 256 if os.name == "posix" else 16
    result = run_bounded(
        """
        import json, os, sys
        from pathlib import Path
        from aidatasetkit.ingestion import loader
        from aidatasetkit.ingestion.loader import load_table
        from aidatasetkit.ingestion.types import IngestionLimits
        path, grown = sys.argv[1], int(sys.argv[2])
        real = loader._read_snapshot
        def grow_then_read(p, limit):
            with open(path, "r+b") as handle:
                handle.truncate(grown * 1024 * 1024)  # sparse where supported
            return real(p, limit)
        loader._read_snapshot = grow_then_read
        before = peak_mb()
        try:
            load_table(Path(path), limits=IngestionLimits(max_source_bytes=1000))
            outcome = "loaded"
        except Exception as error:
            outcome = type(error).__name__
        print(json.dumps({"outcome": outcome, "grew_mb": peak_mb() - before}))
        """,
        str(path),
        str(grown_mb),
    )
    assert result["outcome"] == "FileSizeLimitError"
    assert result["grew_mb"] < 32


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFOs only")
def test_a_fifo_swapped_in_after_the_checks_neither_hangs_nor_is_read(
    source: Path, monkeypatch
) -> None:
    real = loader._read_snapshot

    def swap_to_fifo(path, limit):
        source.unlink()
        os.mkfifo(source)
        return real(path, limit)

    monkeypatch.setattr(loader, "_read_snapshot", swap_to_fifo)
    with pytest.raises(InputNotFoundError, match="not a regular file"):
        load_table(source, limits=LIMITS)


def test_size_limit_message_and_limits_are_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "big.csv"
    path.write_bytes(b"h\n" + b"1\n" * 600)
    with pytest.raises(FileSizeLimitError) as caught:
        load_table(path, limits=IngestionLimits(max_source_bytes=1000))
    assert caught.value.limit_name == "max_source_bytes"
    with pytest.raises(FieldLengthLimitError):
        load_table(_write(tmp_path), limits=LIMITS)


def _write(tmp_path: Path) -> Path:
    path = tmp_path / "long.csv"
    path.write_bytes(SWAPPED)
    return path


def test_detected_encoding_reads_only_the_snapshot(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "enc.csv"
    path.write_bytes("h,v\nسلام,1\n".encode("cp1256"))
    reads: list[str] = []
    real = Path.read_bytes

    def counting(self):
        reads.append(self.name)
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", counting)
    from aidatasetkit.ingestion.types import LoadOptions

    table = load_table(path, options=LoadOptions(detect_encoding=True), limits=LIMITS)
    assert table.metadata.encoding == "cp1256"
    assert "enc.csv" not in reads  # the file was not read whole a second time
