"""R1-A (CTO-037): XML/YAML record limits (TD-MYPY-002/003, SEC-004), text field
length (SEC-005), the process-global CSV field limit (SEC-006) and the CSV
validate-then-parse window (SEC-007).

Boundaries are checked at ``max_records - 1``, ``max_records`` and
``max_records + 1`` for every record-oriented text format; the expected counts
are the ones the test wrote.
"""

from __future__ import annotations

import csv
import threading
import time

import pytest

from aidatasetkit.core.exceptions import (
    FieldLengthLimitError,
    MalformedInputError,
    RecordLimitError,
)
from aidatasetkit.ingestion import IngestionLimits, load_table
from aidatasetkit.ingestion import xml_table


def _xml(count: int) -> str:
    return "<rows>" + "".join(f'<row><a>{i}</a><b>x{i}</b></row>' for i in range(count)) + "</rows>"


def _yaml(count: int) -> str:
    return "".join(f"- a: {i}\n  b: x{i}\n" for i in range(count))


def _json(count: int) -> str:
    return "[" + ",".join(f'{{"a": {i}, "b": "x{i}"}}' for i in range(count)) + "]"


def _jsonl(count: int) -> str:
    return "".join(f'{{"a": {i}, "b": "x{i}"}}\n' for i in range(count))


WRITERS = {"xml": _xml, "yaml": _yaml, "json": _json, "jsonl": _jsonl}


@pytest.mark.parametrize("suffix", sorted(WRITERS))
@pytest.mark.parametrize("limit", [1, 2, 5])
class TestRecordLimitBoundary:
    def test_below_and_at_the_limit_load(self, tmp_path, suffix, limit):
        for count in (limit - 1, limit):
            if count == 0:
                continue
            path = tmp_path / f"{count}.{suffix}"
            path.write_text(WRITERS[suffix](count), encoding="utf-8")
            assert load_table(path, limits=IngestionLimits(max_records=limit)).frame.shape == (count, 2)

    def test_one_over_the_limit_is_a_complete_record_limit_error(self, tmp_path, suffix, limit):
        path = tmp_path / f"over.{suffix}"
        path.write_text(WRITERS[suffix](limit + 1), encoding="utf-8")
        with pytest.raises(RecordLimitError) as caught:
            load_table(path, limits=IngestionLimits(max_records=limit))
        error = caught.value
        assert error.code == "INGESTION_RESOURCE_LIMIT"
        assert error.limit_name == "max_records"
        assert error.configured_limit == limit
        assert error.observed_value == limit + 1
        assert error.input_kind == "file"


class TestXmlStreaming:
    def test_the_record_limit_fires_before_the_rest_of_the_document_is_parsed(self, tmp_path):
        """Three rows and then broken XML: a whole-document parse would report the
        breakage; a streaming reader stops at the third row."""
        path = tmp_path / "tail.xml"
        path.write_text("<rows><row a='1'/><row a='2'/><row a='3'/><broken", encoding="utf-8")
        with pytest.raises(RecordLimitError):
            load_table(path, limits=IngestionLimits(max_records=2))

    def test_rows_past_the_limit_are_never_built(self, tmp_path, monkeypatch):
        built: list[int] = []
        real = xml_table._row_record

        def spy(element, source_name):
            built.append(1)
            return real(element, source_name)

        monkeypatch.setattr(xml_table, "_row_record", spy)
        path = tmp_path / "many.xml"
        path.write_text(_xml(1000), encoding="utf-8")
        with pytest.raises(RecordLimitError):
            load_table(path, limits=IngestionLimits(max_records=10))
        assert len(built) == 10

    def test_external_entities_are_still_refused(self, tmp_path):
        secret = tmp_path / "secret.txt"
        secret.write_text("TOP-SECRET", encoding="utf-8")
        path = tmp_path / "xxe.xml"
        path.write_text(
            f'<?xml version="1.0"?><!DOCTYPE r [<!ENTITY x SYSTEM "file://{secret}">]>'
            "<rows><row><a>&x;</a></row></rows>",
            encoding="utf-8",
        )
        with pytest.raises(MalformedInputError):
            load_table(path)

    def test_entity_expansion_is_still_refused(self, tmp_path):
        levels = ['<!ENTITY e0 "lol">'] + [
            f'<!ENTITY e{i} "{("&e" + str(i - 1) + ";") * 10}">' for i in range(1, 10)
        ]
        path = tmp_path / "laughs.xml"
        path.write_text(
            f'<?xml version="1.0"?><!DOCTYPE r [{"".join(levels)}]><rows><row><a>&e9;</a></row></rows>',
            encoding="utf-8",
        )
        with pytest.raises(MalformedInputError):
            load_table(path)

    def test_nested_rows_are_still_refused(self, tmp_path):
        path = tmp_path / "nested.xml"
        path.write_text("<rows><row><a><b>1</b></a></row></rows>", encoding="utf-8")
        with pytest.raises(MalformedInputError):
            load_table(path)

    def test_an_xml_table_round_trips(self, tmp_path):
        path = tmp_path / "ok.xml"
        path.write_text("<rows><row id='1'><v>a</v></row><row id='2'><v/></row></rows>", encoding="utf-8")
        frame = load_table(path).frame
        assert frame["id"].tolist() == ["1", "2"]
        assert frame["v"].iloc[0] == "a" and frame["v"].isna().iloc[1]


@pytest.mark.parametrize(
    ("suffix", "text"),
    [
        ("json", '[{"a": "%s"}]'),
        ("jsonl", '{"a": "%s"}\n'),
        ("yaml", "- a: %s\n"),
        ("xml", "<rows><row><a>%s</a></row></rows>"),
    ],
)
def test_text_formats_enforce_max_field_length(tmp_path, suffix, text):
    """SEC-005: the limit every reader shares, not only CSV and xlsx."""
    path = tmp_path / f"long.{suffix}"
    path.write_text(text % ("x" * 50), encoding="utf-8")
    with pytest.raises(FieldLengthLimitError) as caught:
        load_table(path, limits=IngestionLimits(max_field_length=10))
    assert (caught.value.configured_limit, caught.value.observed_value) == (10, 50)
    assert load_table(path, limits=IngestionLimits(max_field_length=50)).frame.shape == (1, 1)


class TestCsvGlobalFieldLimit:
    """SEC-006: the csv module's limit is process-global; loading must not leak it."""

    def test_a_single_load_leaves_the_global_untouched(self, tmp_path):
        original = csv.field_size_limit()
        path = tmp_path / "f.csv"
        path.write_text("a,b\n" + "x" * 200_000 + ",1\n", encoding="utf-8")
        assert load_table(path).frame.shape == (1, 2)
        with pytest.raises(FieldLengthLimitError):
            load_table(path, limits=IngestionLimits(max_field_length=10))
        assert csv.field_size_limit() == original

    def test_concurrent_loads_enforce_their_own_limits_and_restore_the_global(self, tmp_path):
        original = csv.field_size_limit()
        big = tmp_path / "big.csv"
        big.write_text("a,b\n" + "".join(f"r{i},{i}\n" for i in range(2000)) + "Z" * 20_000 + ",1\n")
        mid = tmp_path / "mid.csv"
        mid.write_text("a,b\n" + "".join(f"r{i},{i}\n" for i in range(2000)) + "Y" * 5000 + ",1\n")
        tiny = tmp_path / "tiny.csv"
        tiny.write_text("a,b\n" + "".join(f"{i},{i}\n" for i in range(500)))

        stop = threading.Event()
        seen: set[int] = set()
        failures: list[str] = []
        counts = {"big_accepted": 0, "big_refused": 0, "mid_loaded": 0, "mid_refused": 0}

        def watch():
            while not stop.is_set():
                seen.add(csv.field_size_limit())

        def strict():
            while not stop.is_set():
                try:
                    load_table(tiny, limits=IngestionLimits(max_field_length=10))
                except Exception as error:  # pragma: no cover - reported below
                    failures.append(type(error).__name__)

        def oversize():
            while not stop.is_set():
                try:
                    load_table(big, limits=IngestionLimits(max_field_length=1000))
                    counts["big_accepted"] += 1
                except FieldLengthLimitError:
                    counts["big_refused"] += 1

        def valid():
            while not stop.is_set():
                try:
                    load_table(mid)
                    counts["mid_loaded"] += 1
                except FieldLengthLimitError:
                    counts["mid_refused"] += 1

        threads = [threading.Thread(target=t) for t in (watch, strict, strict, oversize, valid)]
        for thread in threads:
            thread.start()
        time.sleep(3.0)
        stop.set()
        for thread in threads:
            thread.join()

        assert failures == []
        assert counts["big_accepted"] == 0 and counts["big_refused"] > 0, counts
        assert counts["mid_refused"] == 0 and counts["mid_loaded"] > 0, counts
        assert csv.field_size_limit() == original
        # No caller's own max_field_length ever becomes the process-wide limit.
        assert seen <= {original, 2**31 - 1}, sorted(seen)


def test_a_csv_rewritten_between_validation_and_parse_is_refused(tmp_path, monkeypatch):
    """SEC-007: the validated file must be the parsed file."""
    from aidatasetkit.ingestion import loader

    path = tmp_path / "swap.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    real = loader.plan_delimited

    def plan_then_swap(*args, **kwargs):
        plan = real(*args, **kwargs)
        path.write_text("a,b\n" + "x" * 5000 + ",2\n", encoding="utf-8")
        return plan

    monkeypatch.setattr(loader, "plan_delimited", plan_then_swap)
    with pytest.raises((MalformedInputError, FieldLengthLimitError)):
        load_table(path, limits=IngestionLimits(max_field_length=10))
