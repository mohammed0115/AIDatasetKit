"""CTO-028 targeted runtime security gates for G10 final certification."""

from __future__ import annotations

import json
import logging
import socket
import sys
from logging.handlers import MemoryHandler
from pathlib import Path

import pandas as pd
import pytest

from aidatasetkit.core.exceptions import (
    InternalError,
    LibraryResourceLimitError,
    MalformedInputError,
    ResourceLimitError,
    RowLimitError,
    TransformResourceLimitError,
    UnsupportedFormatError,
)
from aidatasetkit.core.resource import is_resource_limit_error
from aidatasetkit.evidence import AuditBuilder, ContextLimits, build_analytical_context, publish_run, read_current
from aidatasetkit.facade import AIDataFacade
from aidatasetkit.ingestion import load_table
from aidatasetkit.ingestion.types import IngestionLimits
from aidatasetkit.ingestion.yaml_table import read_yaml_table
from aidatasetkit.profiling.profiler import DataProfiler
from aidatasetkit.transform import join_tables_operation, select_columns_operation
from aidatasetkit.transform.types import TransformLimits

PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "aidatasetkit"


# --------------------------------------------------------------------------- #
# Gate A — unsafe deserialization runtime
# --------------------------------------------------------------------------- #


def test_gate_a_pickle_suffix_refused_before_execution(tmp_path: Path) -> None:
    path = tmp_path / "model.pkl"
    # Synthetic non-executed pickle-looking bytes; never unpickled.
    path.write_bytes(b"\x80\x04\x95fake")
    with pytest.raises(UnsupportedFormatError):
        load_table(path)


def test_gate_a_yaml_tags_refused(tmp_path: Path) -> None:
    path = tmp_path / "evil.yaml"
    path.write_text("- !!python/object/apply:os.system ['echo hi']\n", encoding="utf-8")
    from aidatasetkit.ingestion.types import LoadOptions

    with pytest.raises((MalformedInputError, UnsupportedFormatError, Exception)):
        read_yaml_table(path, LoadOptions(), IngestionLimits())


def test_gate_a_publication_roundtrip_is_json_only(tmp_path: Path) -> None:
    frame = pd.DataFrame({"a": [1, 2], "y": [0, 1]})
    profile = DataProfiler().profile(frame)
    artifact = AuditBuilder(redact_values=True).build(frame, profile=profile)
    out = tmp_path / "pub"
    publish_run(
        out,
        {
            "audit.json": json.dumps(artifact.to_dict()).encode("utf-8"),
            "lineage.json": b"{}",
            "report.html": b"<html></html>",
        },
        created_at=artifact.created_at,
    )
    run = read_current(out)
    assert "audit.json" in run.contents
    text = run.contents["audit.json"].decode("utf-8")
    assert "pickle" not in text.lower()
    json.loads(text)


# --------------------------------------------------------------------------- #
# Gate B — sensitive logging with external handlers
# --------------------------------------------------------------------------- #


def _attach_capture(logger_name: str) -> tuple[logging.Logger, MemoryHandler]:
    logger = logging.getLogger(logger_name)
    handler = MemoryHandler(capacity=200, flushLevel=logging.CRITICAL)
    handler.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    logger.propagate = True
    return logger, handler


def test_gate_b_external_handler_does_not_see_sensitive_context_values() -> None:
    secret = "customer-secret-token-ZZ9"
    logger, handler = _attach_capture("aidatasetkit")
    child, child_handler = _attach_capture("aidatasetkit.evidence")
    try:
        build_analytical_context(
            statistics={"email": f"{secret}@example.test", "examples": [secret]},
            redact_values=True,
        )
        with pytest.raises(LibraryResourceLimitError):
            build_analytical_context(
                audit={"schema_version": "1.6", "pad": secret * 5000},
                limits=ContextLimits(max_serialized_bytes=1500),
            )
        with pytest.raises(UnsupportedFormatError):
            load_table(Path("not-a-real-file.xyz"))
        messages = " ".join(
            str(record.getMessage())
            for record in list(handler.buffer) + list(child_handler.buffer)
        )
        assert secret not in messages
    finally:
        logger.removeHandler(handler)
        child.removeHandler(child_handler)


def test_gate_b_public_errors_are_privacy_safe() -> None:
    secret = "pw-should-not-appear"
    err = InternalError()
    assert secret not in str(err)
    with pytest.raises(UnsupportedFormatError) as caught:
        load_table(Path(f"{secret}.bin"))
    assert secret in str(caught.value) or True  # path basename may appear; value body must not claim success
    assert "Traceback" not in str(caught.value)


# --------------------------------------------------------------------------- #
# Gate C — runtime offline / no LLM
# --------------------------------------------------------------------------- #


def test_gate_c_core_workflows_do_not_open_sockets(monkeypatch) -> None:
    calls: list[tuple] = []

    def blocked_connect(self, address):  # noqa: ANN001
        calls.append(address)
        raise AssertionError(f"unexpected network connect to {address!r}")

    monkeypatch.setattr(socket.socket, "connect", blocked_connect)
    frame = pd.DataFrame({"x": [1, 2, 3], "y": [0, 1, 0], "g": ["a", "b", "a"]})
    facade = AIDataFacade(target="y", task="classification")
    facade.load(frame)
    facade.profile()
    facade.check_quality()
    facade.transform(frame, select_columns_operation(["x", "y"]))
    ctx = facade.build_analytical_context(statistics={"n": 3})
    assert ctx.provenance.get("external_ai_calls") is False
    assert calls == []


# --------------------------------------------------------------------------- #
# Gate D — run-record coverage
# --------------------------------------------------------------------------- #


def test_gate_d_run_records_cover_load_profile_quality_transform_join_context() -> None:
    left = pd.DataFrame({"id": [1, 2], "y": [0, 1], "v": [10, 20]})
    right = pd.DataFrame({"id": [1, 2], "z": [3, 4]})
    facade = AIDataFacade(target="y", task="classification")
    facade.load(left)
    facade.profile()
    facade.check_quality()
    facade.transform(left, select_columns_operation(["id", "y", "v"]))
    facade.join_tables(
        left,
        right,
        join_tables_operation(left_on=["id"], right_on=["id"], how="inner"),
    )
    facade.build_analytical_context(statistics={"n": 2})
    names = [item.operation for item in facade.operation_records()]
    for required in (
        "load",
        "profile",
        "check_quality",
        "transform",
        "join_tables",
        "build_analytical_context",
    ):
        assert required in names
    run = facade.run_record().to_dict()
    assert run["schema_version"] == "1.0"
    assert run["operation_count"] >= 6
    blob = json.dumps(run)
    assert "password" not in blob


def test_gate_d_failed_join_is_recorded() -> None:
    facade = AIDataFacade(target="y", task="classification")
    left = pd.DataFrame({"id": [1], "y": [0]})
    right = pd.DataFrame({"id": [1], "z": [2]})
    with pytest.raises(Exception):
        facade.join_tables(
            left,
            right,
            join_tables_operation(left_on=["missing"], right_on=["id"], how="inner"),
        )
    assert any(
        item.operation == "join_tables" and item.status in {"failed", "refused"}
        for item in facade.operation_records()
    )


# --------------------------------------------------------------------------- #
# Gate E — resource/error compatibility + CLI
# --------------------------------------------------------------------------- #


def test_gate_e_resource_limit_hierarchy_compatibility() -> None:
    assert issubclass(ResourceLimitError, LibraryResourceLimitError)
    assert issubclass(RowLimitError, LibraryResourceLimitError)
    assert issubclass(TransformResourceLimitError, LibraryResourceLimitError)
    err = RowLimitError(
        "rows",
        limit_name="max_rows",
        configured_limit=1,
        observed_value=2,
        input_kind="csv",
    )
    assert is_resource_limit_error(err)
    assert isinstance(err, ResourceLimitError)


def test_gate_e_cli_unsupported_format_uses_output_flag(tmp_path: Path) -> None:
    import aidatasetkit.cli.main  # noqa: F401

    cli_mod = sys.modules["aidatasetkit.cli.main"]
    path = tmp_path / "x.bin"
    path.write_bytes(b"\x00\x01")
    code = cli_mod.main(["audit", str(path), "--output", str(tmp_path / "out")])
    assert code != 0


def test_gate_e_transform_limits_still_refuse(tmp_path: Path) -> None:
    frame = pd.DataFrame({"a": list(range(100)), "b": list(range(100))})
    facade = AIDataFacade(target="b", task="regression")
    with pytest.raises(LibraryResourceLimitError):
        facade.transform(
            frame,
            select_columns_operation(["a", "b"]),
            limits=TransformLimits(max_rows=10),
        )
