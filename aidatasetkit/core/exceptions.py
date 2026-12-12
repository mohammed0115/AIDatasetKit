"""Exception hierarchy for the whole library.

Every error raised by ``aidatasetkit`` derives from :class:`AIDatasetKitError`, so
callers can catch library failures without also swallowing unrelated bugs.

The library never silences a problem: invalid input raises rather than returning
``NaN``, an empty frame, or a silently-dropped row.
"""

from __future__ import annotations

import re
from typing import Any

__all__ = [
    "AIDatasetKitError",
    "ValidationError",
    "ValidationTypeError",
    "EmptyDataError",
    "ShapeError",
    "NonNumericDataError",
    "MissingValueError",
    "NonFiniteValueError",
    "DomainError",
    "ConfigurationError",
    "SchemaError",
    "TaskError",
    "AmbiguousTaskError",
    "UnsupportedTaskError",
    "IncompatibleModelError",
    "ModelError",
    "UnknownModelError",
    "DuplicateModelError",
    "InvalidModelParameterError",
    "AmbiguousModelAliasError",
    "MissingDependencyError",
    "PreprocessingError",
    "TransformError",
    "TransformResourceLimitError",
    "TrendsError",
    "TrendsResourceLimitError",
    "AmbiguousFeatureRoleError",
    "MissingOrdinalOrderError",
    "NoUsableFeaturesError",
    "VisualizationError",
    "InvalidVisualizationRequest",
    "UnsupportedChartError",
    "EvidenceError",
    "ContextResourceLimitError",
    "ContextSchemaError",
    "SerializationError",
    "PublicationError",
    "NoPublishedRunError",
    "CorruptPublicationError",
    "IngestionError",
    "InputNotFoundError",
    "UnsupportedFormatError",
    "InvalidIngestionOptionsError",
    "EncodingError",
    "MalformedInputError",
    "AmbiguousDelimiterError",
    "EmptyInputError",
    "DuplicateHeadersError",
    "LibraryResourceLimitError",
    "ResourceLimitError",
    "FileSizeLimitError",
    "DecodedSizeLimitError",
    "RowLimitError",
    "ColumnLimitError",
    "CellLimitError",
    "FieldLengthLimitError",
    "RecordLimitError",
    "KeyLimitError",
    "InternalError",
    "TrainingError",
    "CrossValidationError",
    "SearchError",
    "SearchSpaceError",
    "HeldOutRowsError",
    "ExplanationError",
    "DiagnosticsError",
    "ModelArtifactError",
    "ArtifactIntegrityError",
    "UntrustedTypeError",
    "ModelVersionError",
    "InputSignatureError",
    "MonitoringError",
    "GovernanceError",
    "ForecastingError",
    "DeepLearningError",
    "CheckpointError",
    "DeepResourceLimitError",
    "PlanError",
    "PlanValidationError",
    "ApprovalError",
    "InteropError",
    "RecordsSchemaError",
    "UnknownRoleError",
    "RecordsIntegrityError",
    "AlignmentError",
    "WorkflowStateError",
    "PredictionValidationError",
]


def error_code_for(name: str) -> str:
    """The default error code of an exception class name: ``UPPER_SNAKE_CASE``.

    ``ValidationError`` -> ``VALIDATION_ERROR``,
    ``InvalidVisualizationRequest`` -> ``INVALID_VISUALIZATION_REQUEST``.
    """
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", name)
    return spaced.upper()


class AIDatasetKitError(Exception):
    """Base class for every error raised by this library.

    Error codes (R3-B): every instance carries ``code``, a stable
    ``UPPER_SNAKE_CASE`` string for programmatic handling. A class that sets
    ``code`` in its own body starts a *family*: its subclasses share that code
    (every ingestion resource-limit refusal is ``INGESTION_RESOURCE_LIMIT``,
    told apart by ``limit_name``). Every other class gets the code derived from
    its own name by :func:`error_code_for` -- ``SchemaError`` is
    ``SCHEMA_ERROR``. Codes are part of the public contract; renaming a class
    changes its derived code, so a rename must pin the old code explicitly.
    """

    code: str = "AIDATASETKIT_ERROR"
    _family_code: bool = False

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        if "code" in cls.__dict__:
            cls._family_code = True
        elif not cls._family_code:
            cls.code = error_code_for(cls.__name__)

    def __reduce__(self) -> tuple[Any, ...]:
        """Pickle without calling ``__init__`` again (NEW-R3B-001).

        ``BaseException`` pickles as ``cls(*args)`` plus ``__dict__``, which
        fails for every subclass whose constructor takes required keyword-only
        arguments (all resource-limit errors), so such an error raised in a
        worker process could not cross back to the parent. Rebuilding from
        ``args`` and ``__dict__`` works for any constructor signature.
        """
        return (_restore_error, (type(self), self.args, dict(self.__dict__)))


def _restore_error(
    cls: type[AIDatasetKitError], args: tuple[Any, ...], state: dict[str, Any]
) -> AIDatasetKitError:
    error = cls.__new__(cls)
    error.args = args
    error.__dict__.update(state)
    return error


class LibraryResourceLimitError(AIDatasetKitError):
    """Common base for every resource-budget refusal in the library (G10-14).

    Domain subclasses keep their existing inheritance (ingestion, transform,
    trends, evidence, discovery) while remaining catchable through this type.
    Raising configured limits expands the caller trust boundary; this is not a
    multi-tenant SaaS isolation guarantee.

    Attribute contract (R3-B, ARCH-006): every instance exposes ``code``,
    ``limit_name``, ``configured_limit`` and ``observed_value``. Subclasses set
    them in their constructors; the class-level defaults below guarantee the
    attributes exist (as ``None`` / the generic code) even on a subclass that
    does not, so a handler can read them without ``getattr`` guards.
    """

    code: str = "RESOURCE_LIMIT"
    limit_name: str | None = None
    configured_limit: int | float | None = None
    observed_value: int | float | None = None


class InternalError(AIDatasetKitError):
    """Unexpected failure that is not a validated domain refusal (G10-16).

    Carries a safe public message. Detailed traces belong in logs under operator
    control, not in the default CLI message.
    """

    code = "INTERNAL_ERROR"

    def __init__(self, message: str = "An unexpected internal error occurred.") -> None:
        super().__init__(message)


# --------------------------------------------------------------------------- #
# Input validation
# --------------------------------------------------------------------------- #


class ValidationError(AIDatasetKitError, ValueError):
    """Input did not satisfy a documented precondition.

    Also a :class:`ValueError` (R3-B, ARCH-002). The public API used to raise
    bare ``ValueError`` for many argument refusals; those sites now raise this
    class, and keeping ``ValueError`` in its bases means a caller's existing
    ``except ValueError`` still catches them. New code should catch
    :class:`AIDatasetKitError` or this class.
    """


class ValidationTypeError(ValidationError, TypeError):
    """An argument had the wrong type for a documented precondition.

    A :class:`ValidationError` that is also a :class:`TypeError`, for refusals
    that were raised as bare ``TypeError`` before R3-B, so ``except TypeError``
    keeps catching them.
    """


class EmptyDataError(ValidationError):
    """Input contained no usable observations."""


class ShapeError(ValidationError):
    """Input had the wrong dimensionality."""


class NonNumericDataError(ValidationError):
    """Input could not be interpreted as numeric values."""


class MissingValueError(ValidationError):
    """Input contained missing values under ``nan_policy="raise"``."""


class NonFiniteValueError(ValidationError):
    """Input contained ``inf`` or ``-inf`` where finite values were required."""


class DomainError(ValidationError):
    """Values fell outside the mathematical domain of the requested operation.

    Raised, for example, by the geometric and harmonic means when the input
    contains non-positive values.
    """


# --------------------------------------------------------------------------- #
# Configuration and dataset structure
# --------------------------------------------------------------------------- #


class ConfigurationError(AIDatasetKitError):
    """A :class:`~aidatasetkit.core.config.KitConfig` value was invalid."""


class SchemaError(AIDatasetKitError):
    """The dataset structure was unusable (missing or duplicated columns)."""


# --------------------------------------------------------------------------- #
# Task resolution
# --------------------------------------------------------------------------- #


class TaskError(AIDatasetKitError):
    """Base class for machine-learning task resolution failures."""


class AmbiguousTaskError(TaskError):
    """The task could not be inferred from the target and no override was given.

    The library refuses to guess between, say, multiclass classification and
    regression for an integer target; pass ``task=`` explicitly instead.
    """


class UnsupportedTaskError(TaskError):
    """The requested task family is not implemented in this version."""


class IncompatibleModelError(TaskError):
    """A model's declared capabilities do not match the resolved task."""


# --------------------------------------------------------------------------- #
# Model registry
# --------------------------------------------------------------------------- #


class ModelError(AIDatasetKitError):
    """Base class for model registry and construction failures."""


class UnknownModelError(ModelError):
    """No model is registered under the requested name or alias."""


class DuplicateModelError(ModelError):
    """A registration would overwrite or shadow an existing model.

    The registry never replaces silently: a clashing canonical name or an alias
    that could not be resolved unambiguously is refused at registration time.
    """


class InvalidModelParameterError(ModelError):
    """A parameter was passed that the underlying estimator does not accept."""


class AmbiguousModelAliasError(ModelError):
    """A short alias matched more than one model and no task narrowed it down."""


# --------------------------------------------------------------------------- #
# Optional dependencies
# --------------------------------------------------------------------------- #


class MissingDependencyError(AIDatasetKitError):
    """An optional package this feature needs is not installed.

    Raised by the model registry for an absent backend and by the renderer
    registry for an absent plotting library. It hangs directly off the base
    error rather than under :class:`ModelError`, because a missing plotting
    library is not a model failure and ``except ModelError`` should not swallow
    it.
    """


# --------------------------------------------------------------------------- #
# Workflow and output
# --------------------------------------------------------------------------- #


class PreprocessingError(AIDatasetKitError):
    """Base class for preprocessing planning and building failures."""


class TransformError(AIDatasetKitError):
    """Base class for general-purpose tabular transformation failures.

    Distinct from :class:`PreprocessingError`: transforms reshape analyst tables;
    preprocessing builds model matrices.
    """


class TransformResourceLimitError(LibraryResourceLimitError, TransformError):
    """An in-memory transform exceeded a configured resource limit."""

    code = "TRANSFORM_RESOURCE_LIMIT"

    def __init__(
        self,
        message: str,
        *,
        limit_name: str,
        configured_limit: int,
        observed_value: int,
    ) -> None:
        self.limit_name = limit_name
        self.configured_limit = configured_limit
        self.observed_value = observed_value
        super().__init__(message)


class TrendsError(AIDatasetKitError):
    """Base class for temporal analytics (G5) failures."""


class TrendsResourceLimitError(LibraryResourceLimitError, TrendsError):
    """A temporal analytics operation exceeded a configured resource limit."""

    code = "TRENDS_RESOURCE_LIMIT"

    def __init__(
        self,
        message: str,
        *,
        limit_name: str,
        configured_limit: int,
        observed_value: int,
    ) -> None:
        self.limit_name = limit_name
        self.configured_limit = configured_limit
        self.observed_value = observed_value
        super().__init__(message)


class AmbiguousFeatureRoleError(PreprocessingError):
    """A feature was assigned two incompatible roles.

    Raised when overrides contradict each other -- a column declared both
    numeric and ordinal, say -- rather than letting one silently win.
    """


class MissingOrdinalOrderError(PreprocessingError):
    """A feature was declared ordinal without the order its encoding needs.

    The library never infers an ordering from the alphabet, from first
    appearance, or from frequency: those produce a number that looks like a
    measurement and means nothing.
    """


class NoUsableFeaturesError(PreprocessingError):
    """Every column was excluded or held back for review, leaving nothing to fit."""


class VisualizationError(AIDatasetKitError):
    """Base class for visualization planning and rendering failures."""


class InvalidVisualizationRequest(VisualizationError):
    """A manually requested chart does not suit the data it was given.

    Raised instead of letting the plotting library fail deep inside its own
    stack, where the message names an array shape rather than the column.
    """


class UnsupportedChartError(VisualizationError):
    """The requested chart type is not implemented by the selected renderer."""


class EvidenceError(AIDatasetKitError):
    """Raised when an audit artifact cannot be built or recorded truthfully."""


class ContextResourceLimitError(LibraryResourceLimitError, EvidenceError):
    """Raised when a G9 analytical context cannot fit its declared size budget.

    Mandatory schema fields are never dropped to satisfy the budget. Optional
    analytical sections may be omitted with an explicit ``omitted`` status when
    the approved contract allows; if the remaining mandatory content still
    exceeds the limit, assembly fails with this error.

    The limit attributes follow the family contract (R3-B, ARCH-006):
    ``configured_limit`` and ``observed_value``, plus ``code`` =
    ``"CONTEXT_RESOURCE_LIMIT"``. The former keywords ``limit_value`` and
    ``actual_value`` are still accepted and readable as aliases of the new
    names; passing both spellings of one value is refused.
    """

    code = "CONTEXT_RESOURCE_LIMIT"

    def __init__(
        self,
        message: str,
        *,
        limit_name: str = "max_serialized_bytes",
        configured_limit: int | None = None,
        observed_value: int | None = None,
        limit_value: int | None = None,
        actual_value: int | None = None,
    ) -> None:
        if configured_limit is not None and limit_value is not None:
            raise ValidationTypeError(
                "Pass configured_limit or its alias limit_value, not both."
            )
        if observed_value is not None and actual_value is not None:
            raise ValidationTypeError(
                "Pass observed_value or its alias actual_value, not both."
            )
        self.limit_name = limit_name
        self.configured_limit = configured_limit if configured_limit is not None else limit_value
        self.observed_value = observed_value if observed_value is not None else actual_value
        super().__init__(message)

    @property
    def limit_value(self) -> int | float | None:
        """Alias of :attr:`configured_limit` (the pre-R3-B attribute name)."""
        return self.configured_limit

    @property
    def actual_value(self) -> int | float | None:
        """Alias of :attr:`observed_value` (the pre-R3-B attribute name)."""
        return self.observed_value


class ContextSchemaError(EvidenceError):
    """Raised when a G9 analytical context fails its published JSON Schema."""


class SerializationError(EvidenceError):
    """Raised when a value has no honest canonical form in an artifact.

    Almost always an object that should never have reached the artifact at all --
    an estimator, a DataFrame, an array. Coercing it to text would put something
    that looks like a record into a document whose whole purpose is to be one.
    """


class PublicationError(EvidenceError):
    """Raised when a run's artifacts could not be published as one complete set.

    Whatever was published before is left exactly as it was: the failure happened
    before the single step that makes a new run current, or that step itself did
    not complete.
    """


class NoPublishedRunError(PublicationError):
    """Raised when an output directory has no completed run to read."""


class CorruptPublicationError(PublicationError):
    """Raised when the current run does not match its own manifest.

    A missing, extra, resized or altered file, a manifest that is not the one the
    pointer names, or a pointer that cannot be read. The set is refused whole: a
    reader handed part of a run, or a run from two generations, would be handed a
    record that never existed.
    """


# --------------------------------------------------------------------------- #
# Ingestion
# --------------------------------------------------------------------------- #


class IngestionError(AIDatasetKitError):
    """A table could not be loaded as the one it claims to be.

    Every refusal of :func:`aidatasetkit.ingestion.load_table` is one of these.
    Messages name the cause and what to do about it; none of them quotes a cell
    value, because the input may be anyone's data.
    """


class InputNotFoundError(IngestionError):
    """The path to load does not exist, or is not a regular file."""


class UnsupportedFormatError(IngestionError):
    """The source is of a kind or format this version cannot load."""


class InvalidIngestionOptionsError(IngestionError, ConfigurationError):
    """A :class:`~aidatasetkit.ingestion.LoadOptions` value is invalid or does not apply."""


class EncodingError(IngestionError):
    """The bytes could not be decoded with the encoding in force."""


class MalformedInputError(IngestionError):
    """The content is not a well-formed table of the declared format.

    Inconsistent field counts, broken quoting, binary content, or two parsers
    disagreeing about how many rows there are. Refused rather than repaired: a
    table guessed out of a broken file would be evidence about a file nobody has.
    """


class AmbiguousDelimiterError(MalformedInputError):
    """More than one supported delimiter yields a consistent table.

    Picking one would be a guess with a coin-flip chance of silently producing
    the wrong columns. The caller says which one instead.
    """


class EmptyInputError(IngestionError, EmptyDataError):
    """There is no data row to load: no bytes, only whitespace, or only a header."""


class DuplicateHeadersError(IngestionError, SchemaError):
    """Two columns share a name.

    Detected before pandas can rename them to ``a.1``, ``a.2``: an audit of
    renamed columns would describe a dataset that does not exist.
    """


#: Ingestion limit -> the CLI option that sets it (02-F5, 06-H5, 07-S5, D-137).
#: The decoded-size budget of compressed inputs is derived from the source
#: byte limit, so the same option raises it.
_LIMIT_OPTIONS: dict[str, tuple[str, str]] = {
    "max_source_bytes": ("--max-input-bytes", "max_source_bytes"),
    "max_decoded_bytes": ("--max-input-bytes", "max_source_bytes"),
    "max_rows": ("--max-rows", "max_rows"),
    "max_columns": ("--max-columns", "max_columns"),
    "max_cells": ("--max-cells", "max_cells"),
    "max_field_length": ("--max-field-length", "max_field_length"),
}


def _roomier(observed: int) -> int:
    """A round value above ``observed``: two significant digits, rounded up."""
    step = 10 ** max(len(str(int(observed))) - 2, 0)
    return (int(observed) // step + 1) * step


def limit_hint(limit_name: str, configured: Any, observed: Any) -> str:
    """How to raise an ingestion limit, from the CLI and from Python.

    Empty for a limit with no user-facing setting (the compression ratio guard).
    The defaults stay as they are; raising one widens what the caller trusts.
    """
    if limit_name in _LIMIT_OPTIONS:
        option, parameter = _LIMIT_OPTIONS[limit_name]
    elif limit_name in {"max_records", "max_keys_per_record", "max_record_chars"}:
        option, parameter = "", limit_name
    else:
        return ""
    numbers = isinstance(observed, int) and isinstance(configured, int)
    # The file size is measured exactly; row, column and cell counts may stop
    # at the first value past the limit, so no value is suggested for them.
    exact = limit_name == "max_source_bytes" and numbers
    shown: object = _roomier(observed) if exact else "N"
    cli = f"the CLI option {option} {shown}" if option else "no CLI option"
    size = (
        f"Measured {observed:,}{'' if exact else ' (at least)'}, limit {configured:,}. "
        if numbers else ""
    )
    return (
        f" {size}To accept this input, raise the limit: {cli}; in Python, "
        f"IngestionLimits({parameter}={shown}) passed as limits= (for example "
        "load_table(path, limits=...)). Raise it only for a file you trust."
    )


class ResourceLimitError(LibraryResourceLimitError, IngestionError):
    """A configured ingestion resource limit was exceeded.

    The message ends with how to raise the limit -- the CLI option and the
    ``IngestionLimits`` parameter -- and the measured size (D-137).
    """

    code = "INGESTION_RESOURCE_LIMIT"

    def __init__(
        self,
        message: str,
        *,
        limit_name: str,
        configured_limit: int,
        observed_value: int,
        input_kind: str,
    ) -> None:
        self.limit_name = limit_name
        self.configured_limit = configured_limit
        self.observed_value = observed_value
        self.input_kind = input_kind
        super().__init__(message + limit_hint(limit_name, configured_limit, observed_value))


class FileSizeLimitError(ResourceLimitError):
    """The source file is larger than allowed."""


class DecodedSizeLimitError(ResourceLimitError):
    """A compressed input declares or decodes to more than its decoded budget.

    Raised for ``.xlsx`` archives, Parquet and Feather/Arrow IPC files with
    ``limit_name`` ``"max_decoded_bytes"`` (declared or measured decoded size
    over the budget) or ``"max_compression_ratio"`` (an ``.xlsx`` member whose
    declared ratio marks a deflate bomb). The budget is derived from
    ``max_source_bytes`` (see :mod:`aidatasetkit.ingestion.decoded`). A
    :class:`ResourceLimitError`, so existing handlers still catch it (R3-B).
    """


class RowLimitError(ResourceLimitError):
    """The input contains more rows than allowed."""


class ColumnLimitError(ResourceLimitError):
    """The input contains more columns than allowed."""


class CellLimitError(ResourceLimitError):
    """The input contains more cells than allowed."""


class FieldLengthLimitError(ResourceLimitError):
    """A delimited field is longer than allowed."""


class RecordLimitError(ResourceLimitError):
    """The records input contains more records than allowed."""


class KeyLimitError(ResourceLimitError):
    """A record contains more keys than allowed."""


class TrainingError(AIDatasetKitError):
    """Raised when a run cannot be trained, split, or compared as asked.

    Conditions this library owns: too few rows to divide, a split that would
    leave one side empty, evaluation data whose columns do not match what
    training saw, a model that cannot serve the resolved target. Not for a
    backend's own refusal -- an estimator that declines its input raises its own
    error, and wrapping every one of those would hide real defects behind a
    uniform message.
    """


class CrossValidationError(TrainingError):
    """A cross-validation strategy was refused for this data (Gen II, W1).

    Raised before any fold is fitted, when the requested strategy cannot give an
    honest estimate: a shuffled split of rows ordered in time, stratification of
    a continuous target, a group strategy without groups or with fewer groups
    than folds, more folds than rows or than members of the smallest class.
    The message names the fact that triggered the refusal and the fix. A
    subclass of :class:`TrainingError`, so code that already catches training
    refusals keeps catching these.
    """


class SearchSpaceError(ValidationError):
    """A hyper-parameter search space was refused (Gen II, W2).

    Raised before any trial runs: a parameter the model does not accept, an
    empty or reversed range, a choice that is not a plain JSON value, a
    continuous range given to a method that needs a finite list, or a model
    that has no default space. The message names the parameter and the fix.
    """


class SearchError(TrainingError):
    """A hyper-parameter search could not produce a result (Gen II, W2).

    Raised when every trial failed, when the search was cancelled before any
    trial finished, or when a budget or method is invalid. A single failed
    trial is never raised: it is recorded in the result with its error class
    and message.
    """


class HeldOutRowsError(ValidationError):
    """Rows offered as held-out are rows the model was trained on (Gen II, W3).

    Explanations, calibration curves, thresholds and subgroup metrics are read
    on rows the model has not seen. Raised when every row of the frame passed
    for that purpose is an exact copy of a training row (same feature values),
    or when a threshold would be scored on the very rows that chose it. A
    partial overlap is reported as a caveat instead.
    """


class ExplanationError(ValidationError):
    """An explanation was refused (Gen II, W3, ``aidatasetkit.explain``).

    Raised before any computation: a model with no native importance, a feature
    the model never received, too few runs or features to compare rankings, or
    an option that does not apply to this task. The message names the fix.
    """


class DiagnosticsError(ValidationError):
    """A calibration, threshold or subgroup request was refused (Gen II, W3).

    Raised before any computation: a model without probabilities, a multiclass
    target where only binary is defined, a single class on the evaluation rows,
    an invalid cost matrix, a grouping column with too many values, or a
    threshold applied to a model other than the one it was chosen for.
    """


class ModelArtifactError(AIDatasetKitError):
    """A saved model could not be written or read (Gen II, W4, ``aidatasetkit.lifecycle``).

    The base of every refusal about a model artifact: a malformed or unknown
    manifest, a path that already holds something else, an object that is not
    a fitted model. The subclasses name the specific checks.
    """


class ArtifactIntegrityError(ModelArtifactError):
    """The artifact's files are not the files its manifest describes (Gen II, W4).

    Raised before anything is deserialised: a SHA-256 that does not match, a
    missing or extra file, a file name that is not a plain name inside the
    artifact directory (``..``, an absolute path, a separator), or a symbolic
    link.
    """


class UntrustedTypeError(ModelArtifactError):
    """The model file holds types nobody declared as trusted (Gen II, W4).

    ``skops`` lists every type it would have to construct that is not on its
    own safe list; the library refuses each one that is neither on its
    explicit default list nor in the caller's ``trusted=``. ``types`` names
    them, so the caller can inspect and decide.
    """

    def __init__(self, message: str, *, types: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.types = tuple(types)


class ModelVersionError(ModelArtifactError):
    """The model was saved with a different major version of a backend (Gen II, W4).

    A different major version of scikit-learn or NumPy (or a manifest schema
    this library does not know) can change what the stored state means. The
    caller may accept the risk explicitly; the library does not by default.
    """


class InputSignatureError(ValidationError):
    """Rows offered for prediction do not fit the model's input signature (Gen II, W4).

    Raised when a column the model needs is missing (all of them are named), or
    when a value cannot be coerced to the type the model was trained on.
    Extra columns, unseen categories and out-of-range values are reported, not
    refused.
    """


class MonitoringError(ValidationError):
    """A drift or performance check was refused (Gen II, W5, ``aidatasetkit.monitoring``).

    Raised before any computation: frames without rows or shared columns, a
    reference the engine cannot read, a metric it does not support, or a
    baseline that is missing or measured with another metric.
    """


class GovernanceError(ValidationError):
    """A fairness report or data card was refused (Gen II, W5, ``aidatasetkit.governance``).

    Raised before any computation: no sensitive column named (it is never
    inferred), a model that is not a binary classifier, too many groups, or a
    source the data card cannot describe.
    """


class ForecastingError(ValidationError):
    """A forecast or backtest was refused (Gen II, W6, ``aidatasetkit.forecasting``).

    Raised before any model is fitted: timestamps out of order, repeated or
    irregular, missing values in the series, a seasonal model without a
    seasonal period or with fewer than two full seasons of history, an option
    that does not apply, or more backtest origins than the guard allows. Also
    raised when the statistical backend fails to fit at a backtest origin (the
    origin is named; no partial backtest is returned).
    """


class DeepLearningError(ValidationError):
    """A deep-learning request was refused (Gen II, W7, ``aidatasetkit.deep``).

    Raised before any training step: a parameter outside its allowed range or
    an option that does not apply. A subclass of ``ValueError`` (through
    :class:`ValidationError`), as scikit-learn estimators raise for invalid
    parameters at ``fit``.
    """


class CheckpointError(DeepLearningError):
    """A training checkpoint could not be written, read or resumed from (Gen II, W7).

    Raised when the file is not a checkpoint of this library, when it was
    written for other data or other training parameters (its fingerprint does
    not match), or when it cannot be read with ``torch.load(weights_only=True)``.
    """


class DeepResourceLimitError(LibraryResourceLimitError, DeepLearningError):
    """Deep training would exceed its memory budget (Gen II, W7, ``max_memory_mb``).

    Raised before any tensor is allocated, from an estimate of the training
    tensors, the parameters, their gradients and the optimiser state.
    """

    code = "DEEP_RESOURCE_LIMIT"

    def __init__(
        self,
        message: str,
        *,
        limit_name: str,
        configured_limit: int | float,
        observed_value: int | float,
    ) -> None:
        self.limit_name = limit_name
        self.configured_limit = configured_limit
        self.observed_value = observed_value
        super().__init__(message)


class PlanError(ValidationError):
    """A workflow plan could not be read, built or run (Gen II, W8, orchestration).

    Raised for a plan document that is not a plan, a capability id or argument
    that the registry does not know, data that was not supplied for a declared
    role, or a path that would leave the run's workspace.
    """


class PlanValidationError(PlanError):
    """A plan was refused by :func:`aidatasetkit.orchestration.validate_plan`.

    ``issues`` holds every finding as ``{"code", "step", "message", "fix"}``
    mappings; the codes are stable (``aidatasetkit.orchestration.RULES``).
    Nothing in the plan was executed.
    """

    def __init__(self, message: str, *, issues: tuple[dict[str, object], ...] = ()) -> None:
        self.issues = tuple(issues)
        super().__init__(message)


class ApprovalError(PlanError):
    """A gated plan step has no matching approval (Gen II, W8).

    Raised before any step runs: a gated step that no approval names, an
    approval given for another version of the plan (its hash differs), or an
    approval record that was edited after it was issued.
    """


class InteropError(ValidationError):
    """Data handed over by another library was refused (Gen II, W9, ``aidatasetkit.interop``).

    Raised for an object that does not satisfy a protocol it is passed as
    (``DatasetReference``, ``TensorBatch``), and for records whose content
    contradicts their schema. A subclass of ``ValueError`` through
    :class:`ValidationError`.
    """


class RecordsSchemaError(InteropError):
    """A records schema (the ``schema.json`` sidecar) or its CSV was refused (Gen II, W9).

    Raised for a sidecar that is not a records schema, an unsupported schema
    version, a column without a name, role or known dtype, a role that may
    appear once appearing twice, a CSV header that differs from the declared
    columns, or a cell that cannot be read as its declared dtype.
    """


class UnknownRoleError(RecordsSchemaError):
    """A records schema gives a column a role outside the closed set (Gen II, W9).

    The roles are ``id``, ``path``, ``target``, ``group``, ``split``,
    ``feature``, ``qa`` and ``meta``. An unknown role is refused rather than
    guessed, because a guess could put a label or a QA verdict among the model
    inputs. ``column`` and ``role`` name the offending entry.
    """

    def __init__(self, message: str, *, column: str, role: object) -> None:
        self.column = column
        self.role = role
        super().__init__(message)


class RecordsIntegrityError(RecordsSchemaError):
    """A records CSV does not match the fingerprint or row count its schema records.

    The sidecar written by the producing library holds the SHA-256 and the row
    count of the CSV; a difference means the CSV was edited or replaced after
    the schema was written (Gen II, W9).
    """


class AlignmentError(InteropError):
    """Samples of several modalities could not be aligned by sample id (Gen II, W9).

    Raised for a repeated sample id inside one modality, an empty or invalid
    id, no shared sample, a missing sample when completeness was required, or a
    split assignment that puts one sample or one group on two sides.
    """


class WorkflowStateError(AIDatasetKitError):
    """A facade method was called before its prerequisites were satisfied."""


class PredictionValidationError(AIDatasetKitError):
    """A prediction frame failed its output contract."""
