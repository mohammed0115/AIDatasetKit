"""G10-W4: deserialization, logs, network, LLM/telemetry guards."""

from __future__ import annotations

import logging
from logging.handlers import MemoryHandler
from pathlib import Path

from aidatasetkit import __name__ as root_name
from aidatasetkit.evidence import build_analytical_context
from aidatasetkit.security import (
    assert_offline_and_safe_deserialization,
    scan_package_for_forbidden_patterns,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "aidatasetkit"


def test_g10_18_no_unsafe_deserialization_in_package() -> None:
    hits = scan_package_for_forbidden_patterns(PACKAGE_ROOT)
    deser = [h for h in hits if "pickle" in h or "eval" in h or "yaml.load" in h or "exec" in h]
    assert deser == []


def test_g10_28_no_network_client_imports() -> None:
    hits = scan_package_for_forbidden_patterns(PACKAGE_ROOT)
    network = [
        h
        for h in hits
        if any(token in h for token in ("urllib", "requests", "httpx", "aiohttp", "socket"))
    ]
    assert network == []


def test_g10_29_no_llm_or_telemetry_clients() -> None:
    hits = scan_package_for_forbidden_patterns(PACKAGE_ROOT)
    llm = [h for h in hits if any(token in h for token in ("openai", "anthropic", "generativeai"))]
    assert llm == []
    context = build_analytical_context(statistics={"n": 1})
    assert context.provenance.get("external_ai_calls") is False


def test_g10_25_default_logger_has_null_handler_and_no_raw_values() -> None:
    logger = logging.getLogger(root_name)
    assert any(isinstance(handler, logging.NullHandler) for handler in logger.handlers)
    # Capturing handler must not receive raw secrets from context assembly by default.
    capture = MemoryHandler(capacity=100, flushLevel=logging.CRITICAL)
    child = logging.getLogger("aidatasetkit.evidence.builder")
    child.addHandler(capture)
    child.setLevel(logging.DEBUG)
    try:
        build_analytical_context(
            statistics={"email": "secret@example.test", "examples": ["raw-row"]},
            redact_values=True,
        )
        messages = " ".join(str(record.getMessage()) for record in capture.buffer)
        assert "secret@example.test" not in messages
        assert "raw-row" not in messages
    finally:
        child.removeHandler(capture)


def test_g10_offline_contract_assertion_helper() -> None:
    assert_offline_and_safe_deserialization(PACKAGE_ROOT)
