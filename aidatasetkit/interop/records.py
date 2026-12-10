"""Records with column roles, as the image, text and audio kits write them (G2-INT-01).

A *records* export is two files: a CSV with one row per sample and a sidecar
``schema.json`` that gives every column a **role** from a closed set:

=========  ==========================================================  ===============
role       meaning                                                     model input?
=========  ==========================================================  ===============
``id``     the sample id (exactly one column)                          no
``path``   where the source file is (at most one)                      no
``target`` what to predict (at most one)                               no (it is ``y``)
``group``  rows that must stay on one side of every split (at most     no (it decides
           one); near-duplicates and declared groups                   the folds)
``split``  the producer's own train/val/test assignment (at most one)  no
``feature`` a model input                                              **yes**
``qa``     a quality check of the row (for filtering, never learning)  no
``meta``   a fact about the file (size, format, ...)                   no
=========  ==========================================================  ===============

:func:`load_records` reads both files, refuses anything it cannot read exactly
(typed errors, never a guess), and returns a :class:`RecordsFrame` that maps
the roles onto what the engines take: the feature columns (``X``), the target
(``y``), the group column (used automatically for group-aware folds), and the
predefined split. ``qa`` and ``meta`` columns never reach the model inputs.

The sidecar format is the one the kits share (schema id ``<producer>.records``,
``schema_version`` ``1.x.y``, ``columns`` with ``name``/``role``/``dtype``/
``nullable``/``family``, an optional ``csv`` dialect with a text-escape rule,
``feature_families``, ``rows`` and ``files.csv.sha256``). Nothing from a kit is
imported: the contract is the file.

**Feature families as descriptor blocks.** A feature column's ``family`` (or,
when the sidecar gives none, the ``<family>`` of a ``feat.<family>.<name>``
column name) groups dense descriptors -- colour histograms, texture, edge and
HOG cells, hashed n-grams, spectral bands. Every family of two or more columns
is a *descriptor block* unless its ``feature_families`` entry says
``"descriptor_block": false``. :attr:`RecordsFrame.feature_groups` passes the
blocks to the leakage pre-check, which then reports their weak, per-feature
determinism signals as one grouped advisory (D-111).

What it does not do: decode the files the ``path`` column points to, repair a
cell, drop a row silently, or write anything.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.exceptions import (
    AlignmentError,
    ColumnLimitError,
    FileSizeLimitError,
    InputNotFoundError,
    InteropError,
    RecordsIntegrityError,
    RecordsSchemaError,
    RowLimitError,
    UnknownRoleError,
)
from aidatasetkit.core.guidance import Guidance, build_guidance
from aidatasetkit.core.limits import KitLimits
from aidatasetkit.interop.protocols import DatasetRef, check_sample_ids

__all__ = [
    "DTYPES",
    "RECORDS_FRAME_SCHEMA",
    "RECORDS_SCHEMA_SCHEMA",
    "ROLES",
    "SINGLE_ROLES",
    "SUPPORTED_SCHEMA_MAJOR",
    "FeatureFamily",
    "RecordsColumn",
    "RecordsFrame",
    "RecordsSchema",
    "load_records",
    "read_records_schema",
]

#: Schema id of :meth:`RecordsFrame.to_dict`.
RECORDS_FRAME_SCHEMA = "aidatasetkit.interop.records/1"
#: Schema id of :meth:`RecordsSchema.to_dict`.
RECORDS_SCHEMA_SCHEMA = "aidatasetkit.interop.records_schema/1"
#: The closed set of column roles.
ROLES: tuple[str, ...] = ("id", "path", "target", "group", "split", "feature", "qa", "meta")
#: Roles at most one column may carry (``id``: exactly one).
SINGLE_ROLES: tuple[str, ...] = ("id", "path", "target", "group", "split")
#: Column value types of the sidecar.
DTYPES: tuple[str, ...] = ("string", "float64", "int64", "bool")
#: The sidecar ``schema_version`` major this reader understands.
SUPPORTED_SCHEMA_MAJOR = 1

_SCHEMA_ID = re.compile(r"^[a-z][a-z0-9_]*\.records$")
_VERSION = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
_FEAT_NAME = re.compile(r"^feat\.([A-Za-z0-9_]+)\.")
_SIDECAR_MAX_BYTES = 8 * 1024 * 1024
_DEFAULT_DIALECT: dict[str, Any] = {
    "encoding": "utf-8", "delimiter": ",", "quotechar": '"', "header": True,
    "null": "", "true": "true", "false": "false",
}
_MODALITY_BY_PRODUCER = {"aiimagekit": "image", "aitextkit": "text", "aiaudiokit": "audio"}
_SPLIT_ORDER = ("train", "val", "validation", "dev", "test")


@dataclass(frozen=True, slots=True)
class RecordsColumn:
    """One declared column: name, role, dtype, nullability and feature family."""

    name: str
    role: str
    dtype: str
    nullable: bool
    family: str | None = None
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {"name": self.name, "role": self.role, "dtype": self.dtype,
                "nullable": self.nullable, "family": self.family,
                "description": self.description}


@dataclass(frozen=True, slots=True)
class FeatureFamily:
    """A family of feature columns (one descriptor such as a colour histogram)."""

    name: str
    columns: tuple[str, ...]
    descriptor_block: bool
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {"name": self.name, "dims": len(self.columns),
                "descriptor_block": self.descriptor_block, "description": self.description}


@dataclass(frozen=True, slots=True)
class RecordsSchema:
    """A validated records sidecar.

    Attributes:
        schema_id: ``<producer>.records``.
        schema_version: ``1.x.y``.
        producer: ``{"name", "version"}`` of the writing library, when given.
        columns: The declared columns, in CSV order.
        families: Feature families, in first-seen column order.
        rows: Row count the producer recorded, when given.
        csv_sha256: SHA-256 of the CSV the producer recorded, when given.
        escape_mark: Text-escape mark of string cells (``None``: no escaping).
        guidance: What the schema declares and what it means for modelling.
    """

    schema_id: str
    schema_version: str
    producer: Mapping[str, str]
    columns: tuple[RecordsColumn, ...]
    families: tuple[FeatureFamily, ...]
    rows: int | None
    csv_sha256: str | None
    escape_mark: str | None
    guidance: Guidance

    def columns_with_role(self, role: str) -> tuple[str, ...]:
        """Names of the columns with ``role``, in CSV order."""
        if role not in ROLES:
            raise UnknownRoleError(f"Unknown role {role!r}; roles: {list(ROLES)}.",
                                   column="", role=role)
        return tuple(c.name for c in self.columns if c.role == role)

    def single(self, role: str) -> str | None:
        """The one column with ``role`` (``id``, ``path``, ``target``, ``group``, ``split``)."""
        found = self.columns_with_role(role)
        return found[0] if found else None

    @property
    def feature_groups(self) -> dict[str, tuple[str, ...]]:
        """Descriptor blocks: family name -> its feature columns (D-111)."""
        return {f.name: f.columns for f in self.families if f.descriptor_block}

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key."""
        return {
            "schema": RECORDS_SCHEMA_SCHEMA,
            "records_schema": self.schema_id,
            "schema_version": self.schema_version,
            "producer": dict(self.producer),
            "rows": self.rows,
            "csv_sha256": self.csv_sha256,
            "columns": [c.to_dict() for c in self.columns],
            "roles": {role: list(self.columns_with_role(role)) for role in ROLES},
            "feature_families": [f.to_dict() for f in self.families],
            "guidance": self.guidance.to_dict(),
        }


# --------------------------------------------------------------------------- #
# Reading and validating the sidecar
# --------------------------------------------------------------------------- #


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RecordsSchemaError(message)


def _parse_columns(raw: Any) -> tuple[RecordsColumn, ...]:
    _require(isinstance(raw, list) and bool(raw),
             "'columns' must be a non-empty list of column objects.")
    columns: list[RecordsColumn] = []
    for i, item in enumerate(raw):
        _require(isinstance(item, dict), f"columns[{i}] is not an object.")
        name = item.get("name")
        _require(isinstance(name, str) and bool(name),
                 f"columns[{i}] needs a non-empty string 'name'.")
        role = item.get("role")
        if role not in ROLES:
            raise UnknownRoleError(
                f"Column {name!r} has role {role!r}, which is not one of {list(ROLES)}. "
                "The role decides whether a column is a model input, so an unknown one "
                "is refused rather than guessed; fix the producer or the sidecar.",
                column=str(name), role=role)
        dtype = item.get("dtype")
        _require(dtype in DTYPES,
                 f"Column {name!r} has dtype {dtype!r}; supported: {list(DTYPES)}.")
        nullable = item.get("nullable", True)
        _require(isinstance(nullable, bool), f"Column {name!r}: 'nullable' must be a boolean.")
        family = item.get("family")
        _require(family is None or (isinstance(family, str) and bool(family)),
                 f"Column {name!r}: 'family' must be a non-empty string or null.")
        if family is not None and role != "feature":
            raise RecordsSchemaError(
                f"Column {name!r} has a feature family but role {role!r}; only feature "
                "columns belong to a family.")
        description = item.get("description", "")
        columns.append(RecordsColumn(str(name), str(role), str(dtype), nullable,
                                     family if isinstance(family, str) else None,
                                     description if isinstance(description, str) else ""))
    names = [c.name for c in columns]
    repeated = sorted(n for n, k in Counter(names).items() if k > 1)
    _require(not repeated, f"Column name(s) {repeated} are declared more than once.")
    roles = Counter(c.role for c in columns)
    _require(roles["id"] == 1,
             f"Exactly one column must have role 'id'; the sidecar has {roles['id']}.")
    for role in SINGLE_ROLES:
        _require(roles[role] <= 1, f"At most one column may have role {role!r}; the "
                 f"sidecar has {roles[role]}: {[c.name for c in columns if c.role == role]}.")
    id_column = next(c for c in columns if c.role == "id")
    _require(id_column.dtype == "string" and not id_column.nullable,
             f"The id column {id_column.name!r} must be a non-nullable string column.")
    return tuple(columns)


def _families(columns: Sequence[RecordsColumn], declared: Any) -> tuple[FeatureFamily, ...]:
    entries: dict[str, Mapping[str, Any]] = {}
    if declared is not None:
        _require(isinstance(declared, list), "'feature_families' must be a list.")
        for i, item in enumerate(declared):
            _require(isinstance(item, dict) and isinstance(item.get("name"), str),
                     f"feature_families[{i}] needs a string 'name'.")
            block = item.get("descriptor_block", True)
            _require(isinstance(block, bool),
                     f"feature_families[{i}].descriptor_block must be a boolean.")
            entries[item["name"]] = item
    members: dict[str, list[str]] = {}
    for column in columns:
        if column.role != "feature":
            continue
        family = column.family
        if family is None:
            match = _FEAT_NAME.match(column.name)
            family = match.group(1) if match else None
        if family is not None:
            members.setdefault(family, []).append(column.name)
    unknown = sorted(set(entries) - set(members))
    _require(not unknown, f"feature_families names {unknown}, which no feature column uses.")
    out = []
    for name, cols in members.items():
        entry = entries.get(name, {})
        dims = entry.get("dims")
        if dims is not None:
            _require(dims == len(cols), f"Feature family {name!r} declares {dims} dims but "
                     f"{len(cols)} column(s) belong to it.")
        block = bool(entry.get("descriptor_block", True)) and len(cols) >= 2
        description = entry.get("description", "")
        out.append(FeatureFamily(name, tuple(cols), block,
                                 description if isinstance(description, str) else ""))
    return tuple(out)


def _dialect(raw: Any) -> str | None:
    """Check the CSV dialect; return the text-escape mark (or ``None``)."""
    if raw is None:
        return None
    _require(isinstance(raw, dict), "'csv' must be an object describing the dialect.")
    for key, expected in _DEFAULT_DIALECT.items():
        if key in raw:
            _require(raw[key] == expected,
                     f"csv.{key} is {raw[key]!r}; this reader supports {expected!r} only.")
    escape = raw.get("text_escape")
    if escape is None:
        return None
    _require(isinstance(escape, dict) and isinstance(escape.get("mark"), str)
             and len(escape["mark"]) == 1,
             "csv.text_escape needs a one-character 'mark'.")
    return str(escape["mark"])


def _validate_sidecar(document: Any) -> RecordsSchema:
    _require(isinstance(document, dict), "The records schema must be a JSON object.")
    schema_id = document.get("schema")
    _require(isinstance(schema_id, str) and bool(_SCHEMA_ID.match(schema_id)),
             f"'schema' must name a records schema such as 'aiimagekit.records'; got "
             f"{schema_id!r}.")
    version = document.get("schema_version")
    match = _VERSION.match(version) if isinstance(version, str) else None
    _require(match is not None, f"'schema_version' must be MAJOR.MINOR.PATCH; got {version!r}.")
    assert match is not None
    if int(match.group(1)) != SUPPORTED_SCHEMA_MAJOR:
        raise RecordsSchemaError(
            f"{schema_id} version {version} is not supported: this reader understands "
            f"major version {SUPPORTED_SCHEMA_MAJOR} only. A new major version may change "
            "what the roles mean, so it is refused rather than read.")
    columns = _parse_columns(document.get("columns"))
    families = _families(columns, document.get("feature_families"))
    producer = document.get("producer") or {}
    _require(isinstance(producer, dict), "'producer' must be an object.")
    rows = document.get("rows")
    _require(rows is None or (isinstance(rows, int) and not isinstance(rows, bool)
                              and rows >= 0), "'rows' must be a non-negative integer.")
    digest = None
    files = document.get("files")
    if isinstance(files, dict) and isinstance(files.get("csv"), dict):
        digest = files["csv"].get("sha256")
        _require(digest is None or (isinstance(digest, str)
                                    and bool(re.fullmatch(r"[0-9a-f]{64}", digest))),
                 "files.csv.sha256 must be 64 lower-case hex characters.")
    mark = _dialect(document.get("csv"))
    producer_text = {str(k): str(v) for k, v in producer.items() if isinstance(v, (str, int))}
    schema = RecordsSchema(
        schema_id=schema_id, schema_version=str(version), producer=producer_text,
        columns=columns, families=families, rows=rows, csv_sha256=digest,
        escape_mark=mark, guidance=Guidance(""),
    )
    object.__setattr__(schema, "guidance", _schema_guidance(schema))
    return schema


def _schema_guidance(schema: RecordsSchema) -> Guidance:
    roles = Counter(c.role for c in schema.columns)
    target = schema.single("target")
    blocks = [f for f in schema.families if f.descriptor_block]
    return build_guidance(
        f"{schema.schema_id} {schema.schema_version}: {len(schema.columns)} columns -- "
        + ", ".join(f"{role} {roles[role]}" for role in ROLES if roles[role])
        + f". Model inputs are the {roles['feature']} feature column(s) only.",
        caveats=(
            "No target column: the records can be profiled but not used to train a "
            "supervised model." if target is None else None,
            "No group column: near-duplicate samples may land on both sides of a split."
            if schema.single("group") is None else None,
            f"{len(blocks)} feature family(ies) are descriptor blocks "
            f"({', '.join(f'{f.name} {len(f.columns)}' for f in blocks)}); their weak "
            "per-feature leakage signals are reported as one grouped advisory." if blocks
            else None,
        ),
        next_steps=("Load the rows with interop.load_records and the same schema file.",),
    )


def _read_json(path: Path) -> Any:
    if not path.is_file():
        raise InputNotFoundError(f"The records schema {path.name!r} does not exist.")
    size = path.stat().st_size
    if size > _SIDECAR_MAX_BYTES:
        raise FileSizeLimitError(
            f"The records schema is {size} bytes, above {_SIDECAR_MAX_BYTES}.",
            limit_name="max_source_bytes", configured_limit=_SIDECAR_MAX_BYTES,
            observed_value=size, input_kind="records_schema")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RecordsSchemaError(f"The records schema is not UTF-8 JSON: {error}") from error


def read_records_schema(path: str | Path) -> RecordsSchema:
    """Read and validate a records sidecar (``schema.json``).

    Args:
        path: The sidecar file.

    Returns:
        A :class:`RecordsSchema`.

    Raises:
        InputNotFoundError: The file does not exist.
        RecordsSchemaError: The document is not a records schema this reader
            supports (see :class:`RecordsSchemaError`).
        UnknownRoleError: A column has a role outside :data:`ROLES`.
    """
    return _validate_sidecar(_read_json(Path(path)))


# --------------------------------------------------------------------------- #
# Reading the CSV
# --------------------------------------------------------------------------- #


def _cell(text: str, column: RecordsColumn, mark: str | None, line: int) -> Any:
    if text == "":
        if not column.nullable:
            raise RecordsSchemaError(
                f"Line {line}: column {column.name!r} is empty but declared not nullable.")
        return None
    if column.dtype == "string":
        return text[1:] if mark is not None and text.startswith(mark) else text
    if column.dtype == "bool":
        if text not in ("true", "false"):
            raise RecordsSchemaError(
                f"Line {line}: column {column.name!r} holds {text!r}, not true/false.")
        return text == "true"
    try:
        value: float | int = float(text) if column.dtype == "float64" else int(text)
    except ValueError:
        raise RecordsSchemaError(
            f"Line {line}: column {column.name!r} is not a {column.dtype} value.") from None
    if isinstance(value, float) and not np.isfinite(value):
        raise RecordsSchemaError(
            f"Line {line}: column {column.name!r} holds a non-finite number; the records "
            "format writes missing values as empty cells.")
    return value


def _series(values: list[Any], column: RecordsColumn) -> pd.Series:
    has_null = any(v is None for v in values)
    if column.dtype == "float64":
        return pd.Series([np.nan if v is None else v for v in values], dtype="float64",
                         name=column.name)
    if column.dtype == "int64":
        return pd.Series(values, dtype="Int64" if has_null else "int64", name=column.name)
    if column.dtype == "bool":
        return pd.Series(values, dtype="boolean" if has_null else "bool", name=column.name)
    return pd.Series(values, dtype="object", name=column.name)


def _read_rows(data: bytes, schema: RecordsSchema, limits: KitLimits
               ) -> pd.DataFrame:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise RecordsSchemaError(f"The records CSV is not UTF-8: {error}") from error
    text = text.removeprefix("﻿")
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=",", quotechar='"',
                        strict=True)
    try:
        header = next(reader)
    except StopIteration:
        raise RecordsSchemaError("The records CSV is empty (no header row).") from None
    except csv.Error as error:
        raise RecordsSchemaError(f"The records CSV header is malformed: {error}") from error
    names = [c.name for c in schema.columns]
    if header != names:
        missing = [n for n in names if n not in header]
        extra = [n for n in header if n not in names]
        raise RecordsSchemaError(
            "The CSV header does not match the schema columns"
            + (f"; missing {missing[:5]}" if missing else "")
            + (f"; not declared {extra[:5]}" if extra else "")
            + ("; same names in another order" if not missing and not extra else "") + ".")
    if limits.max_columns is not None and len(names) > limits.max_columns:
        raise ColumnLimitError(
            f"The records have {len(names)} columns, above max_columns={limits.max_columns}.",
            limit_name="max_columns", configured_limit=limits.max_columns,
            observed_value=len(names), input_kind="records_csv")
    columns: list[list[Any]] = [[] for _ in names]
    line = 1
    try:
        for row in reader:
            line += 1
            if not row:
                continue
            if len(row) != len(names):
                raise RecordsSchemaError(
                    f"Line {line} has {len(row)} cells; the schema declares {len(names)}.")
            if limits.max_rows is not None and line - 1 > limits.max_rows:
                raise RowLimitError(
                    f"The records have more than max_rows={limits.max_rows} rows.",
                    limit_name="max_rows", configured_limit=limits.max_rows,
                    observed_value=line - 1, input_kind="records_csv")
            for k, (cell, column) in enumerate(zip(row, schema.columns, strict=True)):
                columns[k].append(_cell(cell, column, schema.escape_mark, line))
    except csv.Error as error:
        raise RecordsSchemaError(f"Line {line} of the records CSV is malformed: {error}"
                                 ) from error
    return pd.DataFrame({c.name: _series(values, c)
                         for c, values in zip(schema.columns, columns, strict=True)})


def load_records(
    csv_path: str | Path,
    schema_path: str | Path | None = None,
    *,
    verify_fingerprint: bool = True,
    limits: KitLimits | None = None,
) -> RecordsFrame:
    """Load a records CSV and its role schema, validated, roles mapped for modelling.

    Args:
        csv_path: The records CSV (``records.csv``).
        schema_path: The sidecar; ``schema.json`` beside the CSV when omitted.
        verify_fingerprint: Compare the CSV's SHA-256 and row count with the
            values the sidecar records (when it records them) and refuse a
            difference.
        limits: Row, column and byte budgets (``KitLimits()`` when omitted).

    Returns:
        A :class:`RecordsFrame`.

    Raises:
        InputNotFoundError: A file does not exist.
        RecordsSchemaError: The sidecar or the CSV breaks the records contract
            (unsupported version, header differs, a cell is not its dtype, ...).
        UnknownRoleError: A column has a role outside :data:`ROLES`.
        RecordsIntegrityError: The CSV differs from the one the sidecar describes.
        FileSizeLimitError, RowLimitError, ColumnLimitError: A budget was exceeded.
    """
    csv_file = Path(csv_path)
    sidecar = Path(schema_path) if schema_path is not None else csv_file.with_name("schema.json")
    budget = limits if limits is not None else KitLimits()
    schema = read_records_schema(sidecar)
    if not csv_file.is_file():
        raise InputNotFoundError(f"The records CSV {csv_file.name!r} does not exist.")
    size = csv_file.stat().st_size
    if budget.max_source_bytes is not None and size > budget.max_source_bytes:
        raise FileSizeLimitError(
            f"The records CSV is {size} bytes, above max_source_bytes="
            f"{budget.max_source_bytes}; pass limits=KitLimits.for_shape(rows, columns).",
            limit_name="max_source_bytes", configured_limit=budget.max_source_bytes,
            observed_value=size, input_kind="records_csv")
    data = csv_file.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if verify_fingerprint and schema.csv_sha256 is not None and schema.csv_sha256 != digest:
        raise RecordsIntegrityError(
            f"The SHA-256 of {csv_file.name!r} differs from the one in its schema: the CSV "
            "was changed after the schema was written. Re-export both files together, or "
            "pass verify_fingerprint=False if the edit was deliberate.")
    frame = _read_rows(data, schema, budget)
    if verify_fingerprint and schema.rows is not None and schema.rows != len(frame):
        raise RecordsIntegrityError(
            f"The schema records {schema.rows} rows but the CSV has {len(frame)}.")
    id_column = schema.single("id")
    assert id_column is not None
    check_sample_ids(list(frame[id_column]), where=f"id column {id_column!r}")
    return RecordsFrame.build(frame, schema, source=csv_file.name, fingerprint=digest)


# --------------------------------------------------------------------------- #
# The loaded records
# --------------------------------------------------------------------------- #


def _split_key(name: str) -> tuple[int, str]:
    return (_SPLIT_ORDER.index(name) if name in _SPLIT_ORDER else len(_SPLIT_ORDER), name)


@dataclass(frozen=True)
class RecordsFrame:
    """Records loaded with their roles, ready for the engines.

    Every accessor returns a new object; the rows held here are never modified.

    * :meth:`feature_frame` -- ``X``: the ``feature`` columns only.
    * :meth:`target_series` -- ``y``.
    * :meth:`group_series` -- the group of each row.
    * :meth:`split_series` -- the producer's split of each row.
    * :meth:`model_frame` + :meth:`cross_validate_arguments` -- what
      :func:`aidatasetkit.validation.cross_validate` takes; with a group column
      the folds are group-aware automatically.
    * :meth:`split_frames` / :meth:`development_and_holdout` -- the predefined
      split, refused when a group spans two splits.
    * :meth:`reference` -- a :class:`~aidatasetkit.interop.DatasetRef`.

    Attributes:
        schema: The validated sidecar.
        source: The CSV file name (no directory).
        fingerprint: SHA-256 of the CSV bytes.
        guidance: What was loaded and what to do next.
    """

    _rows: pd.DataFrame = field(repr=False, compare=False)
    schema: RecordsSchema
    source: str
    fingerprint: str
    guidance: Guidance

    @classmethod
    def build(cls, frame: pd.DataFrame, schema: RecordsSchema, *, source: str,
              fingerprint: str) -> RecordsFrame:
        """Wrap already-typed rows (used by :func:`load_records`)."""
        records = cls(frame.copy(), schema, source, fingerprint, Guidance(""))
        object.__setattr__(records, "guidance", records._guidance())
        return records

    # ----------------------------------------------------------------- roles

    @property
    def rows(self) -> int:
        """Number of rows."""
        return len(self._rows)

    @property
    def id_column(self) -> str:
        """The sample-id column."""
        found = self.schema.single("id")
        assert found is not None
        return found

    @property
    def target(self) -> str | None:
        """The target column, if any."""
        return self.schema.single("target")

    @property
    def group_column(self) -> str | None:
        """The group column, if any."""
        return self.schema.single("group")

    @property
    def split_column(self) -> str | None:
        """The predefined-split column, if any."""
        return self.schema.single("split")

    @property
    def path_column(self) -> str | None:
        """The source-path column, if any."""
        return self.schema.single("path")

    @property
    def feature_columns(self) -> tuple[str, ...]:
        """The model inputs."""
        return self.schema.columns_with_role("feature")

    @property
    def qa_columns(self) -> tuple[str, ...]:
        """Quality-check columns (never model inputs)."""
        return self.schema.columns_with_role("qa")

    @property
    def meta_columns(self) -> tuple[str, ...]:
        """File facts (never model inputs)."""
        return self.schema.columns_with_role("meta")

    @property
    def feature_groups(self) -> dict[str, tuple[str, ...]]:
        """Descriptor blocks for the leakage pre-check (family -> columns)."""
        return self.schema.feature_groups

    @property
    def sample_ids(self) -> tuple[str, ...]:
        """The sample ids, in row order."""
        return tuple(str(v) for v in self._rows[self.id_column])

    # ------------------------------------------------------------- accessors

    def frame(self) -> pd.DataFrame:
        """All columns, typed as the schema declares (a copy)."""
        return self._rows.copy()

    def feature_frame(self) -> pd.DataFrame:
        """``X``: the feature columns only (a copy)."""
        if not self.feature_columns:
            raise InteropError("The records declare no feature column; there is no X.")
        return self._rows.loc[:, list(self.feature_columns)].copy()

    def _need(self, column: str | None, role: str) -> str:
        if column is None:
            raise InteropError(f"The records declare no {role!r} column.")
        return column

    def target_series(self) -> pd.Series:
        """``y``: the target column (a copy; empty cells are missing values)."""
        return self._rows[self._need(self.target, "target")].copy()

    def group_series(self) -> pd.Series:
        """The group of each row (a copy)."""
        return self._rows[self._need(self.group_column, "group")].copy()

    def split_series(self) -> pd.Series:
        """The producer's split of each row (a copy; empty cells are missing)."""
        return self._rows[self._need(self.split_column, "split")].copy()

    def model_frame(self, *, labelled_only: bool = True,
                    include_group: bool = True) -> pd.DataFrame:
        """Features, target and (if declared) the group column, for the engines.

        ``id``, ``path``, ``split``, ``qa`` and ``meta`` columns are left out.
        The group column is included because ``cross_validate`` takes it as
        ``group_column`` and never uses it as a feature.

        Args:
            labelled_only: Leave out rows whose target is empty (they cannot be
                learned from); the count is in :attr:`guidance`.
            include_group: Keep the group column. Pass ``False`` for a step
                that would read every column as a feature, such as the leakage
                pre-check (a group of near-duplicates always shares its label).
        """
        target = self._need(self.target, "target")
        columns = [*self.feature_columns, target]
        if include_group and self.group_column is not None:
            columns.append(self.group_column)
        if not self.feature_columns:
            raise InteropError("The records declare no feature column; nothing to learn from.")
        out = self._rows.loc[:, columns]
        if labelled_only:
            out = out.loc[out[target].notna()]
        return out.copy()

    def cross_validate_arguments(self) -> dict[str, str]:
        """``target`` and ``group_column`` for ``cross_validate``/``tune``/... .

        With a group column, ``strategy="auto"`` chooses group-aware folds
        (``GroupKFold``): no group is on both sides of a fold.
        """
        arguments = {"target": self._need(self.target, "target")}
        if self.group_column is not None:
            arguments["group_column"] = self.group_column
        return arguments

    def _groups_across_splits(self) -> int:
        if self.group_column is None or self.split_column is None:
            return 0
        assigned = self._rows.loc[self._rows[self.split_column].notna(),
                                  [self.group_column, self.split_column]]
        spread = assigned.groupby(self.group_column, observed=True, sort=False)[
            self.split_column].nunique()
        return int((spread > 1).sum())

    def split_frames(self) -> dict[str, pd.DataFrame]:
        """The predefined split: split name -> :meth:`model_frame` rows (labelled only).

        Rows without a split are left out (counted in :attr:`guidance`).

        Raises:
            InteropError: No split column, or no row has a split.
            AlignmentError: A group has rows in two splits (the same or
                near-identical samples would be trained on and scored).
        """
        split = self._need(self.split_column, "split")
        conflicts = self._groups_across_splits()
        if conflicts:
            raise AlignmentError(
                f"{conflicts} group(s) have rows in more than one split, so near-identical "
                "samples would be trained on and scored. Fix the split at the producer, or "
                "ignore it and use cross_validate with the group column.")
        frame = self.model_frame()
        labels = self._rows.loc[frame.index, split]
        names = sorted({str(v) for v in labels.dropna()}, key=_split_key)
        if not names:
            raise InteropError("No labelled row has a split.")
        return {name: frame.loc[labels == name].copy() for name in names}

    def development_and_holdout(self, holdout: str = "test"
                                ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """``(development, holdout)`` model frames from the predefined split.

        Development is every other labelled row with a split (train, val, ...);
        the holdout is scored once, at the end (``select_then_evaluate``).

        Raises:
            InteropError: There is no such split, or nothing else to develop on.
            AlignmentError: A group spans two splits.
        """
        parts = self.split_frames()
        if holdout not in parts:
            raise InteropError(f"No row has split {holdout!r}; splits: {sorted(parts)}.")
        development = [frame for name, frame in parts.items() if name != holdout]
        if not development:
            raise InteropError(f"Every labelled row is in {holdout!r}; nothing to develop on.")
        return pd.concat(development).sort_index(), parts[holdout]

    def reference(self, *, modality: str | None = None) -> DatasetRef:
        """A :class:`DatasetRef` for these records (fingerprint = SHA-256 of the CSV).

        ``modality`` defaults to the producer's (image, text, audio) and to
        ``"tabular"`` for an unknown producer.
        """
        producer = self.schema.schema_id.split(".", 1)[0]
        return DatasetRef(
            id=self.schema.schema_id, version=self.schema.schema_version,
            fingerprint=self.fingerprint,
            modality=modality or _MODALITY_BY_PRODUCER.get(producer, "tabular"),
            sample_id_column=self.id_column)

    # --------------------------------------------------------------- reports

    def _summary_facts(self) -> dict[str, Any]:
        facts: dict[str, Any] = {"labelled_rows": None, "classes": None, "groups": None,
                                 "splits": None, "unassigned_split_rows": None,
                                 "groups_across_splits": self._groups_across_splits()}
        if self.target is not None:
            target = self._rows[self.target]
            facts["labelled_rows"] = int(target.notna().sum())
            facts["classes"] = int(target.nunique(dropna=True))
        if self.group_column is not None:
            facts["groups"] = int(self._rows[self.group_column].nunique(dropna=True))
        if self.split_column is not None:
            split = self._rows[self.split_column]
            counts = split.dropna().astype(str).value_counts()
            facts["splits"] = {k: int(counts[k]) for k in sorted(counts.index, key=_split_key)}
            facts["unassigned_split_rows"] = int(split.isna().sum())
        return facts

    def _guidance(self) -> Guidance:
        facts = self._summary_facts()
        families = ", ".join(f"{f.name} {len(f.columns)}" for f in self.schema.families)
        target_text = (f"target {self.target!r} ({facts['classes']} distinct values, "
                       f"{facts['labelled_rows']} labelled rows)" if self.target else
                       "no target")
        split_text = (" / ".join(f"{k} {v}" for k, v in facts["splits"].items())
                      if facts["splits"] else None)
        unlabelled = (self.rows - facts["labelled_rows"]) if self.target else 0
        return build_guidance(
            f"Loaded {self.rows} rows of {self.schema.schema_id} {self.schema.schema_version}"
            f": {len(self.feature_columns)} feature column(s)"
            + (f" in families {families}" if families else "")
            + f", {target_text}"
            + (f", {facts['groups']} groups" if facts["groups"] is not None else "")
            + (f", split {split_text}" if split_text else "") + ".",
            caveats=(
                f"{len(self.qa_columns)} qa and {len(self.meta_columns)} meta column(s), the "
                "id, path and split columns are kept out of the model inputs.",
                f"{unlabelled} row(s) have no target and are left out of model_frame()."
                if unlabelled else None,
                f"Only {facts['groups']} groups: too few for five group-aware folds."
                if facts["groups"] is not None and facts["groups"] < 5 else None,
                f"{facts['groups_across_splits']} group(s) have rows in more than one "
                "predefined split; split_frames() refuses that split."
                if facts["groups_across_splits"] else None,
                f"{facts['unassigned_split_rows']} row(s) have no predefined split."
                if facts["unassigned_split_rows"] else None,
                "No group column: near-duplicate samples may sit on both sides of a fold."
                if self.group_column is None else None,
            ),
            next_steps=(
                "Run the leakage pre-check on records.model_frame(include_group=False) with "
                "feature_groups=records.feature_groups, so weak descriptor signals are "
                "grouped." if self.target else None,
                "cross_validate(records.model_frame(), model=..., "
                "**records.cross_validate_arguments())"
                + (" -- the group column makes the folds group-aware."
                   if self.group_column else ".") if self.target else None,
                "Score the predefined holdout once, at the end: "
                "records.development_and_holdout('test')."
                if facts["splits"] and "test" in facts["splits"] else None,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe description (no row values) with a ``schema`` key."""
        facts = self._summary_facts()
        return {
            "schema": RECORDS_FRAME_SCHEMA,
            "source": self.source,
            "fingerprint": self.fingerprint,
            "records_schema": self.schema.schema_id,
            "schema_version": self.schema.schema_version,
            "producer": dict(self.schema.producer),
            "rows": self.rows,
            "roles": {role: list(self.schema.columns_with_role(role)) for role in ROLES},
            "feature_families": [f.to_dict() for f in self.schema.families],
            "feature_groups": {k: len(v) for k, v in self.feature_groups.items()},
            **facts,
            "cross_validate_arguments": (self.cross_validate_arguments()
                                         if self.target else None),
            "reference": self.reference().to_dict(),
            "guidance": self.guidance.to_dict(),
        }
