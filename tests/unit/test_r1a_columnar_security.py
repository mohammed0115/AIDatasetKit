"""R1-A (CTO-037): SEC-018 and SEC-005 (columnar) -- bounded Parquet and Feather reads.

A columnar file can be tiny on disk and enormous decoded: zstd plus dictionary
pages turn a few hundred bytes into hundreds of megabytes. The reader must

* check the source bytes, then what the metadata declares (rows, columns and
  uncompressed sizes from the Parquet footer; record-batch lengths and the
  compressed buffers' declared sizes from the Arrow IPC messages),
* read in bounded batches, measuring decoded bytes, rows and field lengths
  before each batch is expanded,
* apply Feather ``max_rows`` before any record batch is decompressed, and
* report memory exhaustion as a typed resource refusal, never as malformed input.

The decoded-byte budget is four times ``max_source_bytes``. Oracles are
pyarrow's own reader (``pq.read_table`` / ``pa.ipc.open_file().read_all()``)
and values the test wrote, never this library's output.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
import textwrap
from pathlib import Path

import pandas as pd
import pytest

pa = pytest.importorskip("pyarrow", reason="the parquet extra is not installed")
import pyarrow.parquet as pq  # noqa: E402

from aidatasetkit.core.exceptions import (  # noqa: E402
    FieldLengthLimitError,
    LibraryResourceLimitError,
    MalformedInputError,
    ResourceLimitError,
    RowLimitError,
)
from aidatasetkit.ingestion import IngestionLimits, load_table  # noqa: E402
from aidatasetkit.ingestion import columnar  # noqa: E402

ROWS, CHARS = 400, 20_000  # 8,000,000 decoded characters


def _strings(rows: int = ROWS, chars: int = CHARS) -> "pa.Table":
    return pa.table({"s": pa.array(["A" * chars] * rows, pa.string()), "n": pa.array(range(rows))})


def _parquet(path: Path, table, **kwargs) -> Path:
    pq.write_table(table, path, compression="zstd", **kwargs)
    return path


def _feather(path: Path, table, compression: "str | None" = "zstd", chunk: int | None = None) -> Path:
    with pa.ipc.new_file(path, table.schema, options=pa.ipc.IpcWriteOptions(compression=compression)) as writer:
        writer.write_table(table, max_chunksize=chunk)
    return path


def _limits_for(path: Path, **extra) -> IngestionLimits:
    """A source-byte limit just above the file: decoded budget = 4 x that."""
    return IngestionLimits(max_source_bytes=path.stat().st_size + 1024, **extra)


class TestParquetDecodedBudget:
    def test_a_dictionary_bomb_is_refused_before_it_is_expanded(self, tmp_path, monkeypatch):
        path = _parquet(tmp_path / "dict.parquet", _strings(), use_dictionary=True)
        assert path.stat().st_size < 20_000
        assert pq.read_metadata(path).row_group(0).column(0).total_uncompressed_size < 64 * 1024

        def expanded(*args, **kwargs):
            raise AssertionError("a dictionary column was expanded past the budget")

        monkeypatch.setattr(columnar, "_decode_dictionary", expanded)
        # The footer's declared pages (dictionary + indices) fit a 256 KiB budget;
        # the rows they reference decode to 8 MB.
        with pytest.raises(ResourceLimitError) as caught:
            load_table(path, limits=IngestionLimits(max_source_bytes=64 * 1024))
        assert isinstance(caught.value, LibraryResourceLimitError)
        assert caught.value.limit_name == "max_decoded_bytes"
        assert caught.value.configured_limit == 4 * 64 * 1024
        assert caught.value.observed_value >= ROWS * CHARS

    def test_plain_pages_are_refused_from_the_footer_before_any_batch(self, tmp_path, monkeypatch):
        path = _parquet(tmp_path / "plain.parquet", _strings(), use_dictionary=False)
        declared = sum(
            pq.read_metadata(path).row_group(0).column(j).total_uncompressed_size for j in range(2)
        )
        assert declared > ROWS * CHARS

        def batches(*args, **kwargs):
            raise AssertionError("data pages were read although the footer condemns the file")

        monkeypatch.setattr(pq.ParquetFile, "iter_batches", batches)
        with pytest.raises(ResourceLimitError) as caught:
            load_table(path, limits=_limits_for(path))
        assert caught.value.limit_name == "max_decoded_bytes"
        assert caught.value.observed_value == declared

    @pytest.mark.parametrize("use_dictionary", [True, False])
    def test_the_same_file_loads_under_a_budget_that_holds_it(self, tmp_path, use_dictionary):
        path = _parquet(tmp_path / "ok.parquet", _strings(), use_dictionary=use_dictionary)
        frame = load_table(path, limits=IngestionLimits(max_source_bytes=4 << 20, max_field_length=CHARS)).frame
        expected = pq.read_table(path).to_pandas()
        pd.testing.assert_frame_equal(frame, expected)

    def test_memory_exhaustion_is_a_typed_resource_refusal(self, tmp_path, monkeypatch):
        path = _parquet(tmp_path / "x.parquet", _strings(10, 10))

        def exhausted(*args, **kwargs):
            raise pa.lib.ArrowMemoryError("malloc of size 1500000000 failed")

        monkeypatch.setattr(pq.ParquetFile, "iter_batches", exhausted)
        with pytest.raises(ResourceLimitError) as caught:
            load_table(path)
        assert not isinstance(caught.value, MalformedInputError)
        assert caught.value.limit_name == "memory"


class TestFeatherBounds:
    def test_max_rows_applies_before_any_batch_is_decompressed(self, tmp_path, monkeypatch):
        path = _feather(tmp_path / "rows.feather", _strings(), chunk=100)

        def decoded(*args, **kwargs):
            raise AssertionError("a record batch was decompressed before the row limit")

        monkeypatch.setattr(pa.ipc, "open_stream", decoded)
        monkeypatch.setattr(pa.ipc.RecordBatchFileReader, "read_all", decoded)
        monkeypatch.setattr(pa.ipc.RecordBatchFileReader, "get_batch", decoded)
        with pytest.raises(RowLimitError) as caught:
            load_table(path, limits=IngestionLimits(max_rows=10))
        assert caught.value.observed_value == ROWS
        assert caught.value.configured_limit == 10

    def test_a_compressed_bomb_is_refused_before_decompression(self, tmp_path, monkeypatch):
        path = _feather(tmp_path / "bomb.feather", _strings(), chunk=100)
        assert path.stat().st_size < 100_000

        def decoded(*args, **kwargs):
            raise AssertionError("a record batch was decompressed past the budget")

        monkeypatch.setattr(pa.ipc, "open_stream", decoded)
        with pytest.raises(ResourceLimitError) as caught:
            load_table(path, limits=_limits_for(path))
        assert caught.value.limit_name == "max_decoded_bytes"
        assert caught.value.observed_value >= ROWS * CHARS

    def test_a_forged_uncompressed_length_is_counted_as_declared(self, tmp_path):
        """The 8-byte length prefix of a compressed buffer is what Arrow allocates."""
        small = pa.table({"s": pa.array(["xyz" * 100] * 50)})
        path = _feather(tmp_path / "forged.feather", small)
        data = bytearray(path.read_bytes())
        reader = pa.ipc.MessageReader.open_stream(pa.BufferReader(pa.py_buffer(bytes(data))[8:]))
        reader.read_next_message()  # schema
        batch = reader.read_next_message()
        body = batch.body.to_pybytes()
        at = bytes(data).find(body)
        assert at > 0
        # The last buffer is the string data; patch every 8-byte prefix that matches its real length.
        real = (300 * 50).to_bytes(8, "little", signed=True)
        offset = body.find(real)
        assert offset >= 0
        data[at + offset : at + offset + 8] = (1 << 40).to_bytes(8, "little", signed=True)
        forged = tmp_path / "forged2.feather"
        forged.write_bytes(bytes(data))
        with pytest.raises(ResourceLimitError) as caught:
            load_table(forged)
        assert caught.value.limit_name == "max_decoded_bytes"
        assert caught.value.observed_value >= 1 << 40

    @pytest.mark.parametrize("compression", [None, "zstd", "lz4"])
    def test_chunked_and_dictionary_files_round_trip(self, tmp_path, compression):
        frame = pd.DataFrame(
            {
                "n": range(1000),
                "s": [f"v{i}" for i in range(1000)],
                "c": pd.Categorical(["u", "v"] * 500),
                "f": [i / 3 if i % 7 else None for i in range(1000)],
            }
        )
        table = pa.Table.from_pandas(frame, preserve_index=False)
        path = _feather(tmp_path / "rt.feather", table, compression=compression, chunk=64)
        expected = pa.ipc.open_file(path).read_all().to_pandas()
        pd.testing.assert_frame_equal(load_table(path).frame, expected)

    def test_memory_exhaustion_is_a_typed_resource_refusal(self, tmp_path, monkeypatch):
        path = _feather(tmp_path / "x.feather", _strings(10, 10))

        def exhausted(*args, **kwargs):
            raise pa.lib.ArrowMemoryError("malloc failed")

        monkeypatch.setattr(pa.ipc, "open_stream", exhausted)
        with pytest.raises(ResourceLimitError) as caught:
            load_table(path)
        assert not isinstance(caught.value, MalformedInputError)


class TestColumnarFieldLength:
    """SEC-005, columnar part: max_field_length applies to Parquet and Feather strings."""

    @pytest.mark.parametrize("kind", ["parquet-dict", "parquet-plain", "feather", "categorical"])
    def test_an_oversized_string_is_refused(self, tmp_path, kind):
        frame = pd.DataFrame({"s": ["ok", "x" * 50, "fine"]})
        if kind == "categorical":
            frame["s"] = frame["s"].astype("category")
        if kind.startswith("parquet") or kind == "categorical":
            path = tmp_path / "f.parquet"
            frame.to_parquet(path, index=False, use_dictionary=kind != "parquet-plain")
        else:
            path = tmp_path / "f.feather"
            frame.to_feather(path)
        with pytest.raises(FieldLengthLimitError) as caught:
            load_table(path, limits=IngestionLimits(max_field_length=10))
        assert caught.value.observed_value == 50
        assert load_table(path, limits=IngestionLimits(max_field_length=50)).frame.shape == (3, 1)

    def test_characters_not_bytes_are_measured(self, tmp_path):
        path = tmp_path / "ar.parquet"
        pd.DataFrame({"s": ["مرحبا" * 2]}).to_parquet(path, index=False)
        assert load_table(path, limits=IngestionLimits(max_field_length=10)).frame.shape == (1, 1)


class TestColumnarEquivalence:
    """The bounded reader returns what pyarrow's own whole-file reader returns."""

    @pytest.mark.parametrize("index", [False, True])
    def test_parquet_frames_match_pyarrow(self, tmp_path, index):
        frame = pd.DataFrame(
            {
                "n": range(3000),
                "s": [f"v{i % 17}" for i in range(3000)],
                "u": [f"unique-{i}" for i in range(3000)],
                "c": pd.Categorical(["a", "b", "c"] * 1000),
                "t": pd.date_range("2020-01-01", periods=3000, freq="h", tz="UTC"),
                "f": [None if i % 5 == 0 else i / 7 for i in range(3000)],
                "b": [i % 2 == 0 for i in range(3000)],
            },
            index=pd.RangeIndex(3000, 6000) if index else None,
        )
        path = tmp_path / "eq.parquet"
        frame.to_parquet(path, index=index, row_group_size=700)
        pd.testing.assert_frame_equal(load_table(path).frame, pq.read_table(path).to_pandas())

    def test_large_string_and_binary_columns_match_pyarrow(self, tmp_path):
        table = pa.table(
            {
                "ls": pa.array(["a", None, "ccc"] * 10, pa.large_string()),
                "bi": pa.array([b"\x00\x01", b"", None] * 10, pa.binary()),
            }
        )
        path = _parquet(tmp_path / "ls.parquet", table)
        pd.testing.assert_frame_equal(load_table(path).frame, pq.read_table(path).to_pandas())


_CHILD = textwrap.dedent(
    """
    import json, resource, sys
    from pathlib import Path
    from aidatasetkit.ingestion import load_table, IngestionLimits
    def rss():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    import pyarrow, pyarrow.parquet, pyarrow.ipc
    before = rss()
    try:
        load_table(Path(sys.argv[1]), limits=IngestionLimits(max_source_bytes=int(sys.argv[2])))
        outcome, name = "loaded", None
    except Exception as error:
        outcome, name = type(error).__name__, getattr(error, "limit_name", None)
    print(json.dumps({"outcome": outcome, "limit_name": name, "before": before, "after": rss()}))
    """
)


@pytest.mark.parametrize("kind", ["parquet", "feather"])
def test_a_64_mb_amplification_is_refused_in_bounded_memory(tmp_path, kind):
    """The audit's SEC-018 class, scaled down: 64 rows x 1,000,000 chars, a few KB on disk."""
    table = _strings(64, 1_000_000)
    path = tmp_path / f"amp.{kind}"
    if kind == "parquet":
        _parquet(path, table, use_dictionary=True)
    else:
        _feather(path, table, chunk=16)
    del table
    root = Path(__file__).resolve().parents[2]
    command = f"ulimit -v 1500000; exec {sys.executable} -c {shlex.quote(_CHILD)} {path} {4 << 20}"
    done = subprocess.run(
        ["bash", "-c", command], capture_output=True, text=True, timeout=120,
        env={"PYTHONPATH": str(root), "PATH": "/usr/bin:/bin"},
    )
    assert done.returncode == 0, done.stderr[-2000:]
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert result["outcome"] == "ResourceLimitError", result
    assert result["limit_name"] == "max_decoded_bytes", result
    assert result["after"] - result["before"] < 48, result  # MB, against 64 MB decoded


def test_the_file_is_read_from_one_snapshot(tmp_path, monkeypatch):
    """Footer, metadata and data come from the same immutable bytes."""
    path = _parquet(tmp_path / "snap.parquet", _strings(5, 5))
    opened: list[object] = []
    real = pq.ParquetFile.__init__

    def spy(self, source, *args, **kwargs):
        opened.append(source)
        return real(self, source, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "__init__", spy)
    load_table(path)
    assert opened and all(isinstance(source, pa.BufferReader) for source in opened)
