"""Records of the model lifecycle engine: manifest, signature, handles and reports.

Every record is a frozen dataclass. Those that describe something have a
``to_dict()`` that is JSON-safe and states its ``schema``; none of them carries
a row of data. Fitted objects travel only in :class:`LoadedModel` and are
excluded from ``to_dict``, equality and ``repr``.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.exceptions import ModelArtifactError
from aidatasetkit.core.types import TaskType
from aidatasetkit.evidence.guidance import Guidance

__all__ = [
    "BATCH_PREDICTION_SCHEMA",
    "LOADED_MODEL_SCHEMA",
    "MANIFEST_SCHEMA",
    "MODEL_CARD_SCHEMA",
    "SAVED_MODEL_SCHEMA",
    "SIGNATURE_REPORT_SCHEMA",
    "SIGNATURE_SCHEMA",
    "BatchPrediction",
    "CardField",
    "CardSection",
    "ColumnSignature",
    "LoadedModel",
    "ModelCard",
    "ModelManifest",
    "ModelSignature",
    "ModelVersionWarning",
    "SavedModel",
    "SignatureReport",
]

MANIFEST_SCHEMA = "aidatasetkit.lifecycle.manifest/1"
SIGNATURE_SCHEMA = "aidatasetkit.lifecycle.signature/1"
SAVED_MODEL_SCHEMA = "aidatasetkit.lifecycle.saved_model/1"
LOADED_MODEL_SCHEMA = "aidatasetkit.lifecycle.loaded_model/1"
SIGNATURE_REPORT_SCHEMA = "aidatasetkit.lifecycle.signature_report/1"
BATCH_PREDICTION_SCHEMA = "aidatasetkit.lifecycle.batch_prediction/1"
MODEL_CARD_SCHEMA = "aidatasetkit.lifecycle.model_card/1"


class ModelVersionWarning(UserWarning):
    """A model was loaded under different backend versions than it was saved with.

    Issued for a different *minor* version of scikit-learn (a major difference
    is refused unless the caller allows it). Predictions may differ; re-check
    the loaded model on held-out rows before relying on it.
    """


# --------------------------------------------------------------------------- #
# Signature
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class ColumnSignature:
    """What the model expects of one input column.

    Attributes:
        name: The column label, as text.
        dtype: The pandas dtype the training column had.
        kind: ``"numeric"``, ``"categorical"`` or ``"unused"`` (the model does
            not read it; its absence is not an error).
        required: Whether the fitted preprocessor reads the column.
        nullable: Whether the training column had missing values.
        minimum, maximum: Training range of a numeric column.
        categories: Categories seen in training (as text), or ``None`` when
            there were too many to list or the column is not categorical.
        category_count: Distinct categories seen in training.
    """

    name: str
    dtype: str
    kind: str
    required: bool
    nullable: bool
    minimum: float | None = None
    maximum: float | None = None
    categories: tuple[str, ...] | None = None
    category_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {
            "name": self.name,
            "dtype": self.dtype,
            "kind": self.kind,
            "required": self.required,
            "nullable": self.nullable,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "categories": None if self.categories is None else list(self.categories),
            "category_count": self.category_count,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ColumnSignature:
        """Rebuild from :meth:`to_dict` output."""
        categories = data.get("categories")
        return cls(
            name=str(data["name"]),
            dtype=str(data["dtype"]),
            kind=str(data["kind"]),
            required=bool(data["required"]),
            nullable=bool(data["nullable"]),
            minimum=_optional_float(data.get("minimum")),
            maximum=_optional_float(data.get("maximum")),
            categories=None if categories is None else tuple(str(c) for c in categories),
            category_count=(
                None if data.get("category_count") is None else int(data["category_count"])
            ),
        )


@dataclass(frozen=True, slots=True)
class ModelSignature:
    """The input schema of a saved model (G2-LIF-03).

    Attributes:
        columns: One entry per feature column of the training frame, in order.
        target: The target column's name; ignored when present at inference.
    """

    columns: tuple[ColumnSignature, ...]
    target: str | None = None

    @property
    def required_columns(self) -> tuple[str, ...]:
        """Columns the fitted preprocessor reads; each must be present."""
        return tuple(c.name for c in self.columns if c.required)

    def column(self, name: str) -> ColumnSignature:
        """The entry for ``name``."""
        for entry in self.columns:
            if entry.name == name:
                return entry
        raise ModelArtifactError(f"The signature has no column {name!r}.")

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key."""
        return {
            "schema": SIGNATURE_SCHEMA,
            "target": self.target,
            "columns": [c.to_dict() for c in self.columns],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelSignature:
        """Rebuild from :meth:`to_dict` output."""
        if data.get("schema") != SIGNATURE_SCHEMA:
            raise ModelArtifactError(
                f"Unknown signature schema {data.get('schema')!r}; expected {SIGNATURE_SCHEMA!r}."
            )
        target = data.get("target")
        return cls(
            columns=tuple(ColumnSignature.from_dict(c) for c in data["columns"]),
            target=None if target is None else str(target),
        )


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class ModelManifest:
    """Everything ``manifest.json`` says about a saved model (G2-LIF-01).

    The sections are plain JSON values (copied on the way in and out, so a
    caller cannot change a manifest through a dictionary it holds). The keys
    of :meth:`to_dict` are the contract: the model card cites them.
    """

    created_at: str
    library: Mapping[str, Any]
    environment: Mapping[str, Any]
    model: Mapping[str, Any]
    target: Mapping[str, Any]
    signature: ModelSignature
    preprocessing: Mapping[str, Any]
    training: Mapping[str, Any]
    calibration: Mapping[str, Any] | None
    evidence: tuple[Mapping[str, Any], ...]
    metadata: Mapping[str, Any]
    files: Mapping[str, Any]
    trust: Mapping[str, Any]

    @property
    def model_sha256(self) -> str:
        """The SHA-256 recorded for ``model.skops``."""
        return str(self.files["model.skops"]["sha256"])

    @property
    def task_type(self) -> TaskType:
        """The task the model serves."""
        return TaskType(self.model["task_type"])

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key (exactly ``manifest.json``)."""
        return copy.deepcopy({
            "schema": MANIFEST_SCHEMA,
            "created_at": self.created_at,
            "library": dict(self.library),
            "environment": dict(self.environment),
            "model": dict(self.model),
            "target": dict(self.target),
            "signature": self.signature.to_dict(),
            "preprocessing": dict(self.preprocessing),
            "training": dict(self.training),
            "calibration": None if self.calibration is None else dict(self.calibration),
            "evidence": [dict(item) for item in self.evidence],
            "metadata": dict(self.metadata),
            "files": dict(self.files),
            "trust": dict(self.trust),
        })

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelManifest:
        """Rebuild from ``manifest.json``; an unknown schema is refused."""
        if not isinstance(data, Mapping) or data.get("schema") != MANIFEST_SCHEMA:
            found = data.get("schema") if isinstance(data, Mapping) else type(data).__name__
            raise ModelArtifactError(
                f"manifest.json has schema {found!r}; this library reads "
                f"{MANIFEST_SCHEMA!r}. It was not written by save_model, or by a "
                "version of the library this one cannot read."
            )
        data = copy.deepcopy(dict(data))
        try:
            _require_sections(data)
            TaskType(data["model"]["task_type"])
            return cls(
                created_at=str(data["created_at"]),
                library=data["library"],
                environment=data["environment"],
                model=data["model"],
                target=data["target"],
                signature=ModelSignature.from_dict(data["signature"]),
                preprocessing=data["preprocessing"],
                training=data["training"],
                calibration=data["calibration"],
                evidence=tuple(data["evidence"]),
                metadata=data["metadata"],
                files=data["files"],
                trust=data["trust"],
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ModelArtifactError(
                f"manifest.json is incomplete or malformed ({type(error).__name__}: {error})."
            ) from error


# --------------------------------------------------------------------------- #
# Handles
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class SavedModel:
    """Where a model was saved, and how to check it later."""

    path: str
    sha256: str
    model_bytes: int
    manifest: ModelManifest
    guidance: Guidance

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key."""
        return {
            "schema": SAVED_MODEL_SCHEMA,
            "path": self.path,
            "sha256": self.sha256,
            "model_bytes": self.model_bytes,
            "manifest": self.manifest.to_dict(),
            "guidance": self.guidance.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class LoadedModel:
    """A verified, deserialised model with its manifest (G2-LIF-02).

    ``training`` is a :class:`~aidatasetkit.training.TrainingResult` rebuilt
    from the stored estimator, preprocessor and target encoder; use it wherever
    a fitted model is accepted. It carries no training-row hashes (they are
    never saved), so held-out guards cannot recognise training rows for it.
    """

    path: str
    manifest: ModelManifest
    trusted_types: tuple[str, ...]
    trusted_by_caller: tuple[str, ...]
    version_notes: tuple[str, ...]
    guidance: Guidance
    training: Any = field(repr=False, compare=False)

    @property
    def signature(self) -> ModelSignature:
        """The input signature from the manifest."""
        return self.manifest.signature

    @property
    def model_name(self) -> str:
        """The canonical model name."""
        return str(self.manifest.model["name"])

    @property
    def task_type(self) -> TaskType:
        """The task the model serves."""
        return self.manifest.task_type

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key; no fitted object."""
        return {
            "schema": LOADED_MODEL_SCHEMA,
            "path": self.path,
            "sha256": self.manifest.model_sha256,
            "model_name": self.model_name,
            "task_type": self.task_type.value,
            "trusted_types": list(self.trusted_types),
            "trusted_by_caller": list(self.trusted_by_caller),
            "version_notes": list(self.version_notes),
            "guidance": self.guidance.to_dict(),
        }


# --------------------------------------------------------------------------- #
# Inference reports
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class SignatureReport:
    """How incoming rows compared with the model's signature (G2-LIF-03).

    Attributes:
        rows: Rows checked.
        extra_columns: Columns the signature does not know; ignored.
        target_present: The target column was present; ignored.
        absent_unused: Training columns the model does not read that were
            absent (not an error).
        coerced: ``(column, from_dtype, to_dtype, rule)`` per coerced column.
        unseen_categories: ``(column, rows, distinct, examples)`` per
            categorical column with values never seen in training.
        out_of_range: ``(column, rows_below, rows_above)`` per numeric column
            with values outside the training range.
        rows_out_of_range: Rows with at least one numeric value outside the
            training range.
        new_missing: ``(column, rows)`` per column that had no missing value in
            training and has some now.
    """

    rows: int
    extra_columns: tuple[str, ...]
    target_present: bool
    absent_unused: tuple[str, ...]
    coerced: tuple[tuple[str, str, str, str], ...]
    unseen_categories: tuple[tuple[str, int, int, tuple[str, ...]], ...]
    out_of_range: tuple[tuple[str, int, int], ...]
    rows_out_of_range: int
    new_missing: tuple[tuple[str, int], ...]
    guidance: Guidance

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key."""
        return {
            "schema": SIGNATURE_REPORT_SCHEMA,
            "rows": self.rows,
            "extra_columns": list(self.extra_columns),
            "target_present": self.target_present,
            "absent_unused": list(self.absent_unused),
            "coerced": [
                {"column": c, "from": f, "to": t, "rule": r} for c, f, t, r in self.coerced
            ],
            "unseen_categories": [
                {"column": c, "rows": n, "distinct": d, "examples": list(e)}
                for c, n, d, e in self.unseen_categories
            ],
            "out_of_range": [
                {"column": c, "rows_below": lo, "rows_above": hi}
                for c, lo, hi in self.out_of_range
            ],
            "rows_out_of_range": self.rows_out_of_range,
            "new_missing": [{"column": c, "rows": n} for c, n in self.new_missing],
            "guidance": self.guidance.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class BatchPrediction:
    """Predictions for many rows, made chunk by chunk (G2-LIF-04).

    ``predictions`` (and ``probabilities``, columns named by class) are equal
    to a one-shot prediction on the same rows. Arrays are not part of
    :meth:`to_dict`; use :meth:`to_frame` to write them out.
    """

    model_name: str
    task_type: TaskType
    row_count: int
    chunk_size: int
    chunk_count: int
    signature: SignatureReport
    guidance: Guidance
    predictions: np.ndarray = field(repr=False, compare=False)
    probabilities: pd.DataFrame | None = field(default=None, repr=False, compare=False)
    ids: np.ndarray | None = field(default=None, repr=False, compare=False)
    id_name: str | None = None

    def to_frame(self) -> pd.DataFrame:
        """Predictions (and identifiers, probabilities) as one frame."""
        frame = pd.DataFrame({"prediction": self.predictions})
        if self.ids is not None:
            frame.insert(0, self.id_name or "id", self.ids)
        if self.probabilities is not None:
            renamed = self.probabilities.add_prefix("probability_")
            frame = pd.concat([frame, renamed.reset_index(drop=True)], axis=1)
        return frame

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key; no prediction values."""
        return {
            "schema": BATCH_PREDICTION_SCHEMA,
            "model_name": self.model_name,
            "task_type": self.task_type.value,
            "row_count": self.row_count,
            "chunk_size": self.chunk_size,
            "chunk_count": self.chunk_count,
            "has_probabilities": self.probabilities is not None,
            "id_name": self.id_name,
            "signature": self.signature.to_dict(),
            "guidance": self.guidance.to_dict(),
        }


# --------------------------------------------------------------------------- #
# Model card
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class CardField:
    """One line of a model card and the manifest key it was read from.

    ``key`` is a dotted path into ``manifest.json`` (``"model.name"``,
    ``"signature.columns"``); ``value`` is the manifest's value there,
    unchanged. Nothing on a card is computed or invented.
    """

    label: str
    key: str
    value: Any

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {"label": self.label, "key": self.key, "value": copy.deepcopy(self.value)}


@dataclass(frozen=True, slots=True)
class CardSection:
    """A titled group of card fields."""

    title: str
    fields: tuple[CardField, ...]

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {"title": self.title, "fields": [f.to_dict() for f in self.fields]}


@dataclass(frozen=True, slots=True)
class ModelCard:
    """A model card generated only from a manifest (G2-LIF-05)."""

    model_name: str
    sha256: str
    sections: tuple[CardSection, ...]
    guidance: Guidance
    markdown: str = field(repr=False)

    def fields(self) -> tuple[CardField, ...]:
        """Every field of every section, in order."""
        return tuple(f for section in self.sections for f in section.fields)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key."""
        return {
            "schema": MODEL_CARD_SCHEMA,
            "model_name": self.model_name,
            "sha256": self.sha256,
            "sections": [s.to_dict() for s in self.sections],
            "guidance": self.guidance.to_dict(),
        }


#: Manifest sections that must be JSON objects.
_OBJECT_SECTIONS = (
    "library", "environment", "model", "target", "preprocessing", "training",
    "metadata", "files", "trust",
)


def _require_sections(data: Mapping[str, Any]) -> None:
    """Refuse a manifest whose sections do not have the shape save_model writes."""
    wrong = [key for key in _OBJECT_SECTIONS if not isinstance(data[key], Mapping)]
    if data["calibration"] is not None and not isinstance(data["calibration"], Mapping):
        wrong.append("calibration")
    if not isinstance(data["evidence"], list) or not all(
        isinstance(item, Mapping) for item in data["evidence"]
    ):
        wrong.append("evidence")
    if wrong:
        raise ModelArtifactError(f"manifest.json sections {wrong} do not have the expected shape.")


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)
