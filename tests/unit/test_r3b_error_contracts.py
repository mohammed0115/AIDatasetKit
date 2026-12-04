"""R3-B: public error contracts (ARCH-002, NEW-TYPE-002, NEW-CAP-004, CTO-039 §9).

Oracles are independent of the implementation: the package source parsed with
:mod:`ast`, Python's class hierarchy (``issubclass``/``isinstance``), the
pickle round trip, and a snake-case conversion written here from scratch.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import math
import pickle
import pkgutil
import re
from pathlib import Path

import pandas as pd
import pytest

import aidatasetkit
from aidatasetkit.core import exceptions as X
from aidatasetkit.core.exceptions import (
    AIDatasetKitError,
    ValidationError,
    ValidationTypeError,
)

PACKAGE = Path(aidatasetkit.__file__).resolve().parent


def _sources() -> dict[str, ast.Module]:
    return {
        path.relative_to(PACKAGE.parent).as_posix(): ast.parse(path.read_text(encoding="utf-8"))
        for path in sorted(PACKAGE.rglob("*.py"))
    }


# --------------------------------------------------------------------------- #
# ARCH-002 (1): AST -- no ``raise ValueError`` / ``raise TypeError`` in the package
# --------------------------------------------------------------------------- #

#: Permanent, justified exceptions: (file, builtin) -> count. Empty: every
#: remaining site is either converted or pending in another stream's file.
PERMANENT_ALLOWLIST: dict[tuple[str, str], int] = {}

#: Temporary: sites in files owned by other R3 streams (R3-C), with the count
#: on the R3-B base (8741f0b). The integrator deletes each entry once the
#: owning stream's conversion has merged; the test fails if a count grows,
#: and asks for the entry to be deleted once it reaches zero.
PENDING_OTHER_STREAM: dict[tuple[str, str], int] = {
    ("aidatasetkit/contracts/relationship.py", "ValueError"): 9,
    ("aidatasetkit/evidence/context_builder.py", "ValueError"): 1,
    ("aidatasetkit/evidence/context_types.py", "TypeError"): 2,
    ("aidatasetkit/evidence/context_types.py", "ValueError"): 2,
    ("aidatasetkit/evidence/types.py", "ValueError"): 9,
    ("aidatasetkit/trends/segment_compare.py", "ValueError"): 5,
}


def _builtin_raises() -> dict[tuple[str, str], int]:
    counts: dict[tuple[str, str], int] = {}
    for name, tree in _sources().items():
        for node in ast.walk(tree):
            if not isinstance(node, ast.Raise) or node.exc is None:
                continue
            target = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            if isinstance(target, ast.Name) and target.id in ("ValueError", "TypeError"):
                key = (name, target.id)
                counts[key] = counts.get(key, 0) + 1
    return counts


def test_no_builtin_value_or_type_error_is_raised_outside_the_allow_lists() -> None:
    counts = _builtin_raises()
    unexpected = {
        key: n
        for key, n in counts.items()
        if key not in PERMANENT_ALLOWLIST and key not in PENDING_OTHER_STREAM
    }
    assert not unexpected, f"bare builtin raises: {unexpected}"
    for key, limit in {**PERMANENT_ALLOWLIST, **PENDING_OTHER_STREAM}.items():
        assert counts.get(key, 0) <= limit, f"{key}: {counts.get(key, 0)} > {limit}"


def test_pending_other_stream_entries_are_not_stale() -> None:
    counts = _builtin_raises()
    stale = [key for key in PENDING_OTHER_STREAM if counts.get(key, 0) == 0]
    assert not stale, f"converted upstream; delete from PENDING_OTHER_STREAM: {stale}"


# --------------------------------------------------------------------------- #
# Compatibility: callers catching ValueError / TypeError keep working
# --------------------------------------------------------------------------- #


def test_validation_error_is_also_a_value_error() -> None:
    assert issubclass(ValidationError, ValueError)
    assert issubclass(ValidationError, AIDatasetKitError)


def test_validation_type_error_is_a_type_error_and_a_validation_error() -> None:
    assert issubclass(ValidationTypeError, TypeError)
    assert issubclass(ValidationTypeError, ValidationError)
    assert issubclass(ValidationTypeError, ValueError)


@pytest.mark.parametrize(
    "error",
    [
        ValidationError("v"),
        ValidationTypeError("t"),
        X.EmptyDataError("e"),
        X.EmptyInputError("i"),
        X.InternalError(),
        X.ResourceLimitError(
            "r", limit_name="max_rows", configured_limit=1, observed_value=2, input_kind="file"
        ),
        X.TransformResourceLimitError(
            "t", limit_name="max_rows", configured_limit=1, observed_value=2
        ),
        X.ContextResourceLimitError("c", configured_limit=10, observed_value=20),
        X.DecodedSizeLimitError(
            "d",
            limit_name="max_decoded_bytes",
            configured_limit=1,
            observed_value=2,
            input_kind="file",
        ),
    ],
    ids=lambda e: type(e).__name__,
)
def test_errors_survive_a_pickle_round_trip(error: AIDatasetKitError) -> None:
    """NEW-R3B-001: keyword-only constructors made resource errors unpicklable."""
    restored = pickle.loads(pickle.dumps(error))
    assert type(restored) is type(error)
    assert restored.args == error.args
    assert vars(restored) == vars(error)
    assert restored.code == error.code


@pytest.mark.parametrize(
    "call",
    [
        # transform/types.py
        lambda: __import__("aidatasetkit.transform", fromlist=["x"]).rename_columns_operation({}),
        # core/timeout.py
        lambda: __import__("aidatasetkit.core.timeout", fromlist=["x"]).operation_deadline(-1).__enter__(),
        # ingestion/structured.py
        lambda: __import__("aidatasetkit.ingestion.structured", fromlist=["x"]).FlattenLimits(max_records=0),
        # trends/types.py
        lambda: __import__("aidatasetkit.trends.types", fromlist=["x"]).PeriodSpec(frequency="fortnight"),
        # transform/chunked.py
        lambda: __import__("aidatasetkit.transform", fromlist=["x"]).apply_transform_chunked(
            pd.DataFrame({"a": [1]}),
            __import__("aidatasetkit.transform", fromlist=["x"]).select_columns_operation(["a"]),
            chunk_rows=0,
        ),
    ],
    ids=["rename_columns", "timeout", "flatten_limits", "period_spec", "chunk_rows"],
)
def test_converted_sites_raise_a_library_error_that_is_still_a_value_error(call) -> None:
    with pytest.raises(ValueError) as caught:
        call()
    assert isinstance(caught.value, ValidationError), type(caught.value)


def test_a_missing_numeric_cutoff_is_still_refused() -> None:
    """Guard for the hazard of making ValidationError a ValueError.

    ``_coerce_cutoff`` raised its refusal inside ``try: ... except (TypeError,
    ValueError)``; with the new bases that handler would swallow it and a NaN
    cutoff would be accepted. The raise now sits outside the ``try``.
    """
    from aidatasetkit.trends import forecast

    frame = pd.DataFrame({"t": list(range(10)), "v": [float(i) for i in range(10)]})
    with pytest.raises(ValidationError, match="missing value"):
        forecast(frame, value_column="v", order_by="t", method="naive", horizon=1,
                 train_cutoff=math.nan)


def _handler_catches_builtin(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return True
    names = {n.id for n in ast.walk(handler.type) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(handler.type) if isinstance(n, ast.Attribute)}
    return bool(names & {"ValueError", "TypeError", "Exception"}) and not (
        names & {"AIDatasetKitError", "ValidationError"}
    )


def test_no_library_refusal_is_raised_inside_a_try_that_swallows_value_errors() -> None:
    """Statically: a ``raise`` directly in a ``try`` body whose handler catches
    ``ValueError``/``TypeError`` would now be caught by that handler."""
    offenders = []
    for name, tree in _sources().items():
        for node in ast.walk(tree):
            if not isinstance(node, ast.Try):
                continue
            if not any(_handler_catches_builtin(h) for h in node.handlers):
                continue
            swallowing = [
                h for h in node.handlers
                if _handler_catches_builtin(h)
                and not any(isinstance(s, ast.Raise) for s in ast.walk(h))
            ]
            if not swallowing:
                continue  # every catching handler re-raises
            for statement in node.body:
                for inner in ast.walk(statement):
                    if isinstance(inner, ast.Raise) and isinstance(inner.exc, ast.Call):
                        offenders.append(f"{name}:{inner.lineno}")
    pending = {f for f, _ in PENDING_OTHER_STREAM}
    offenders = [o for o in offenders if o.split(":")[0] not in pending]
    assert not offenders, offenders


# --------------------------------------------------------------------------- #
# CTO-039 §9: diagnostics preserved -- raises inside handlers are chained
# --------------------------------------------------------------------------- #


def test_every_raise_inside_an_except_handler_is_chained() -> None:
    """``raise X(...)`` in a handler must say ``from error`` (or ``from None``)."""
    offenders = []
    for name, tree in _sources().items():
        for handler in (n for n in ast.walk(tree) if isinstance(n, ast.ExceptHandler)):
            for statement in handler.body:
                for inner in ast.walk(statement):
                    if (
                        isinstance(inner, ast.Raise)
                        and isinstance(inner.exc, ast.Call)
                        and inner.cause is None
                    ):
                        offenders.append(f"{name}:{inner.lineno}")
    assert not offenders, offenders


def test_resource_limit_errors_raised_in_handlers_keep_their_cause() -> None:
    """A resource refusal built from a caught error keeps it as ``__cause__``."""
    offenders = []
    for name, tree in _sources().items():
        for handler in (n for n in ast.walk(tree) if isinstance(n, ast.ExceptHandler)):
            for inner in ast.walk(handler):
                if not (isinstance(inner, ast.Raise) and isinstance(inner.exc, ast.Call)):
                    continue
                func = inner.exc.func
                label = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
                if label.endswith(("LimitError", "limit_error")) and (
                    isinstance(inner.cause, ast.Constant) and inner.cause.value is None
                ):
                    offenders.append(f"{name}:{inner.lineno}")
    pending = set(PENDING_CAUSE_OTHER_STREAM)
    offenders = [o for o in offenders if o.split(":")[0] not in pending]
    assert not offenders, offenders


#: Resource refusals raised ``from None`` in files R3-C owns (a
#: FieldLengthLimitError built from a ``csv.Error``). Temporary; the integrator
#: empties it once R3-C has merged.
PENDING_CAUSE_OTHER_STREAM: tuple[str, ...] = ("aidatasetkit/ingestion/delimited.py",)


# --------------------------------------------------------------------------- #
# NEW-CAP-004: star import and every public __all__
# --------------------------------------------------------------------------- #


def test_star_import_from_core_works() -> None:
    namespace: dict[str, object] = {}
    exec("from aidatasetkit.core import *", namespace)  # noqa: S102 - the import is the test
    assert "ClusterEstimator" in namespace and "Fittable" in namespace


def _import_optional(name: str):
    """Import a package module, or ``None`` if an optional third-party dependency is absent."""
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        if (error.name or "").startswith("aidatasetkit"):
            raise
        return None


def _modules():
    for info in pkgutil.walk_packages(aidatasetkit.__path__, "aidatasetkit."):
        if info.name.rsplit(".", 1)[-1] == "__main__":
            continue
        yield info.name


@pytest.mark.parametrize("module_name", ["aidatasetkit", *_modules()])
def test_every_name_in_every_public_all_resolves(module_name: str) -> None:
    module = _import_optional(module_name)
    if module is None:
        pytest.skip("optional dependency not installed")
    names = getattr(module, "__all__", None)
    if names is None:
        pytest.skip("no __all__")
    missing = [name for name in names if not hasattr(module, name)]
    assert not missing, f"{module_name}.__all__ lists unresolvable names: {missing}"


# --------------------------------------------------------------------------- #
# CTO-039 §9: every library exception carries a consistent error code
# --------------------------------------------------------------------------- #


def _library_error_classes() -> list[type[AIDatasetKitError]]:
    found: set[type[AIDatasetKitError]] = set()
    for module_name in ["aidatasetkit", *_modules()]:
        module = _import_optional(module_name)
        if module is None:
            continue
        for value in vars(module).values():
            if inspect.isclass(value) and issubclass(value, AIDatasetKitError):
                found.add(value)
    return sorted(found, key=lambda cls: (cls.__module__, cls.__name__))


def _snake(name: str) -> str:
    out = []
    for index, char in enumerate(name):
        boundary = index > 0 and char.isupper() and (
            not name[index - 1].isupper()
            or (index + 1 < len(name) and name[index + 1].islower())
        )
        out.append(("_" if boundary else "") + char.upper())
    return "".join(out)


#: Family codes pinned by class: every subclass shares them.
FAMILY_CODES = {
    "AIDatasetKitError": "AIDATASETKIT_ERROR",
    "InternalError": "INTERNAL_ERROR",
    "LibraryResourceLimitError": "RESOURCE_LIMIT",
    "TransformResourceLimitError": "TRANSFORM_RESOURCE_LIMIT",
    "TrendsResourceLimitError": "TRENDS_RESOURCE_LIMIT",
    "ContextResourceLimitError": "CONTEXT_RESOURCE_LIMIT",
    "ResourceLimitError": "INGESTION_RESOURCE_LIMIT",
    "DiscoveryResourceLimitError": "DISCOVERY_RESOURCE_LIMIT",
    "OperationTimeoutError": "OPERATION_TIMEOUT",
}


@pytest.mark.parametrize("cls", _library_error_classes(), ids=lambda c: c.__name__)
def test_every_library_error_class_has_a_code(cls: type[AIDatasetKitError]) -> None:
    code = cls.__dict__.get("code", getattr(cls, "code", None))
    assert isinstance(code, str) and re.fullmatch(r"[A-Z][A-Z0-9_]*", code), code
    family = next(
        (base.__name__ for base in cls.__mro__ if base.__name__ in FAMILY_CODES), None
    )
    if cls is AIDatasetKitError:
        assert code == FAMILY_CODES["AIDatasetKitError"]
    elif family is not None and family != "AIDatasetKitError":
        assert code == FAMILY_CODES[family]
    else:
        assert code == _snake(cls.__name__)


def test_a_resource_family_code_is_the_instance_code() -> None:
    error = X.FileSizeLimitError(
        "f", limit_name="max_source_bytes", configured_limit=1, observed_value=2, input_kind="file"
    )
    assert error.code == "INGESTION_RESOURCE_LIMIT"
    assert ValidationError("x").code == "VALIDATION_ERROR"
    assert X.SchemaError("x").code == "SCHEMA_ERROR"
