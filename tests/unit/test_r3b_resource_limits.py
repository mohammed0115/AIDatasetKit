"""R3-B: resource-limit error contract (ARCH-006 / P13-F02, CTO-039 §9).

Oracles: the declared budget and the measured size of the produced artefact
(computed here from the inputs, not read back from the error), Python's class
hierarchy, and the exception chain.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil

import pytest

import aidatasetkit
from aidatasetkit.core import exceptions as X
from aidatasetkit.core.exceptions import (
    ContextResourceLimitError,
    DecodedSizeLimitError,
    LibraryResourceLimitError,
    MalformedInputError,
    ResourceLimitError,
)

ATTRIBUTES = ("code", "limit_name", "configured_limit", "observed_value")


def _import_optional(name: str):
    """Import a package module, or ``None`` if an optional third-party dependency is absent."""
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        if (error.name or "").startswith("aidatasetkit"):
            raise
        return None


def _resource_classes() -> list[type[LibraryResourceLimitError]]:
    found: set[type[LibraryResourceLimitError]] = set()
    for info in pkgutil.walk_packages(aidatasetkit.__path__, "aidatasetkit."):
        if info.name.endswith("__main__"):
            continue
        module = _import_optional(info.name)
        if module is None:
            continue
        for value in vars(module).values():
            if inspect.isclass(value) and issubclass(value, LibraryResourceLimitError):
                found.add(value)
    return sorted(found, key=lambda c: c.__name__)


def _instance(cls: type[LibraryResourceLimitError]) -> LibraryResourceLimitError:
    params = inspect.signature(cls.__init__).parameters
    kwargs: dict[str, object] = {}
    for name, param in params.items():
        if name in ("self", "message") or param.kind in (param.VAR_KEYWORD, param.VAR_POSITIONAL):
            continue
        if param.default is param.empty:
            kwargs[name] = {"limit_name": "max_rows", "input_kind": "file"}.get(name, 7)
    if "configured_limit" in params:
        kwargs["configured_limit"] = 7
        kwargs["observed_value"] = 9
    return cls("refused", **kwargs)


@pytest.mark.parametrize("cls", _resource_classes(), ids=lambda c: c.__name__)
def test_every_resource_error_exposes_the_uniform_attributes(cls) -> None:
    error = _instance(cls)
    for name in ATTRIBUTES:
        assert hasattr(error, name), f"{cls.__name__}.{name}"
    assert isinstance(error.code, str) and error.code


@pytest.mark.parametrize(
    "cls",
    [c for c in _resource_classes() if "configured_limit" in inspect.signature(c.__init__).parameters],
    ids=lambda c: c.__name__,
)
def test_configured_and_observed_round_trip(cls) -> None:
    error = _instance(cls)
    assert (error.configured_limit, error.observed_value) == (7, 9)


def test_the_context_error_constructor_uses_the_family_names() -> None:
    params = inspect.signature(ContextResourceLimitError.__init__).parameters
    assert "configured_limit" in params and "observed_value" in params
    error = ContextResourceLimitError("x", configured_limit=1024, observed_value=2048)
    assert (error.code, error.configured_limit, error.observed_value) == (
        "CONTEXT_RESOURCE_LIMIT",
        1024,
        2048,
    )


def test_the_old_context_keywords_are_aliases() -> None:
    error = ContextResourceLimitError("x", limit_value=10, actual_value=20)
    assert (error.configured_limit, error.observed_value) == (10, 20)
    assert (error.limit_value, error.actual_value) == (10, 20)


def test_both_spellings_of_one_value_are_refused() -> None:
    with pytest.raises(TypeError):
        ContextResourceLimitError("x", configured_limit=1, limit_value=1)
    with pytest.raises(TypeError):
        ContextResourceLimitError("x", observed_value=1, actual_value=1)


def test_a_real_context_refusal_reports_its_budget_and_size() -> None:
    """End to end through evidence (which still passes the old keywords)."""
    from aidatasetkit.evidence import build_analytical_context
    from aidatasetkit.evidence.context_types import ContextLimits

    with pytest.raises(ContextResourceLimitError) as caught:
        build_analytical_context(limits=ContextLimits(1024))
    error = caught.value
    unlimited = build_analytical_context()
    assert error.code == "CONTEXT_RESOURCE_LIMIT"
    assert error.configured_limit == 1024
    # Oracle: the empty context's own size, measured independently.
    assert error.observed_value is not None and error.observed_value > 1024
    assert error.observed_value <= unlimited.serialized_size_bytes()
    assert isinstance(error, LibraryResourceLimitError)


# --------------------------------------------------------------------------- #
# DecodedSizeLimitError (R1-A coordination request C2)
# --------------------------------------------------------------------------- #


def test_decoded_size_error_is_a_resource_limit_error() -> None:
    assert issubclass(DecodedSizeLimitError, ResourceLimitError)
    assert issubclass(DecodedSizeLimitError, LibraryResourceLimitError)
    assert DecodedSizeLimitError.code == "INGESTION_RESOURCE_LIMIT"


def _amplifying_parquet(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    table = pa.table({"s": ["a" * 20_000] * 50})  # ~1 MB decoded, a few KB on disk
    path = tmp_path / "amp.parquet"
    pq.write_table(table, path, compression="zstd", use_dictionary=False)
    return path, table.nbytes


def test_a_parquet_over_its_decoded_budget_raises_decoded_size_limit_error(tmp_path) -> None:
    from aidatasetkit.ingestion import IngestionLimits, load_table

    path, decoded = _amplifying_parquet(tmp_path)
    size = path.stat().st_size
    assert decoded > 4 * size  # oracle: the budget is 4 x max_source_bytes
    with pytest.raises(ResourceLimitError) as caught:
        load_table(path, limits=IngestionLimits(max_source_bytes=size))
    error = caught.value
    assert type(error) is DecodedSizeLimitError
    assert error.limit_name == "max_decoded_bytes"
    assert error.configured_limit == 4 * size
    assert error.observed_value > error.configured_limit


def test_memory_exhaustion_keeps_the_memory_error_as_cause(tmp_path, monkeypatch) -> None:
    pq = pytest.importorskip("pyarrow.parquet")
    from aidatasetkit.ingestion import load_table

    path, _ = _amplifying_parquet(tmp_path)

    def exhausted(*_args, **_kwargs):
        raise MemoryError("simulated")

    monkeypatch.setattr(pq, "read_metadata", exhausted)
    with pytest.raises(ResourceLimitError) as caught:
        load_table(path)
    assert caught.value.limit_name == "memory"
    assert isinstance(caught.value.__cause__, MemoryError)


def test_ipc_format_error_is_a_malformed_input_error_and_still_a_value_error() -> None:
    from aidatasetkit.ingestion.arrow_ipc import IpcFormatError

    assert issubclass(IpcFormatError, MalformedInputError)
    assert issubclass(IpcFormatError, ValueError)


def test_the_family_base_declares_the_attribute_contract() -> None:
    for name in ATTRIBUTES:
        assert hasattr(LibraryResourceLimitError, name)
    assert X.LibraryResourceLimitError("x").code == "RESOURCE_LIMIT"
