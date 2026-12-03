"""Analytical context for AI agents: result tables and several datasets (G12-10, G12-13).

Two gaps in the G9 context are closed here without changing its schema (1.0):

* :func:`result_payload` -- many producer results serialise only their
  evidence (fingerprints, parameters, counts) through ``to_dict``. An agent
  then receives no numbers. This helper attaches the computed, already
  aggregated result table, bounded by ``max_rows`` and with truncation
  declared. It copies values; it does not recompute anything.

* :func:`build_multi_dataset_context` -- a bounded entry point for several
  datasets. It runs G7 discovery for *candidate* relationships and G7
  validation for *declared* contracts, never executes a join, and files the
  outcome under the ``relationships`` section with the truthful kind:
  verified only, candidates only, or mixed. Candidates are never presented as
  verified joins.

Dataset text inside payloads is data, not instructions; the G9 truth notes and
redaction apply unchanged.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.contracts import (
    DiscoveryLimits,
    RelationshipContract,
    RelationshipKind,
    discover_relationships,
)
from aidatasetkit.contracts.relationship import RelationshipStatus, validate_relationship
from aidatasetkit.core.exceptions import ContextResourceLimitError, ValidationError
from aidatasetkit.evidence.context_builder import build_analytical_context
from aidatasetkit.evidence.context_types import AnalyticalContext, AnalyticalKind, as_mapping

__all__ = [
    "DeclaredRelationship",
    "MultiDatasetLimits",
    "build_multi_dataset_context",
    "relationship_payload",
    "result_payload",
]


def _json_cell(value: Any) -> Any:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (pd.Timestamp, pd.Period)):
        return str(value)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return None if math.isnan(number) or math.isinf(number) else number
    if isinstance(value, (int, str)):
        return value
    return str(value)


def _result_frame(result: Any) -> pd.DataFrame | None:
    for name in ("frame", "table"):
        frame = getattr(result, name, None)
        if isinstance(frame, pd.DataFrame):
            return frame
    return None


def result_payload(result: Any, *, max_rows: int = 200) -> dict[str, Any]:
    """Evidence plus the bounded result table of an analytical result.

    ``result`` is any producer result exposing ``to_dict()`` and a ``frame``
    or ``table`` DataFrame, or a mapping (returned with no table). Non-finite
    numbers become ``None`` and are counted in ``non_finite_cells``.
    """
    if type(max_rows) is not int or max_rows < 0:
        raise ValidationError("max_rows must be a non-negative integer.")
    evidence = as_mapping(result, path="result") or {}
    frame = _result_frame(result)
    payload: dict[str, Any] = {"evidence": dict(evidence)}
    if frame is None:
        payload["results"] = None
        return payload
    head = frame.head(max_rows)
    non_finite = 0
    rows: list[dict[str, Any]] = []
    for record in head.itertuples(index=False, name=None):
        row: dict[str, Any] = {}
        for column, value in zip(head.columns, record):
            if isinstance(value, (float, np.floating)) and math.isinf(float(value)):
                non_finite += 1
            row[str(column)] = _json_cell(value)
        rows.append(row)
    payload.update(
        {
            "results": rows,
            "result_columns": [str(c) for c in frame.columns],
            "result_row_count": int(len(frame)),
            "results_truncated": len(frame) > max_rows,
            "non_finite_cells": non_finite,
        }
    )
    return payload


@dataclass(frozen=True, slots=True)
class DeclaredRelationship:
    """A relationship the caller asserts between two named datasets."""

    left: str
    right: str
    contract: RelationshipContract


@dataclass(frozen=True, slots=True)
class MultiDatasetLimits:
    max_datasets: int = 20
    max_rows_per_dataset: int = 1_000_000
    max_candidates: int = 50

    def __post_init__(self) -> None:
        for name in ("max_datasets", "max_rows_per_dataset", "max_candidates"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValidationError(f"MultiDatasetLimits.{name} must be a positive integer.")


def _check_datasets(datasets: Mapping[str, pd.DataFrame], limits: MultiDatasetLimits) -> None:
    if not isinstance(datasets, Mapping) or not datasets:
        raise ValidationError("datasets must be a non-empty mapping of name to DataFrame.")
    if len(datasets) > limits.max_datasets:
        raise ContextResourceLimitError(
            f"{len(datasets)} datasets exceed max_datasets={limits.max_datasets}.",
            limit_name="max_datasets",
            limit_value=limits.max_datasets,
            actual_value=len(datasets),
        )
    for name, frame in datasets.items():
        if not isinstance(name, str) or not name:
            raise ValidationError("Dataset names must be non-empty strings.")
        if not isinstance(frame, pd.DataFrame):
            raise ValidationError(f"Dataset {name!r} is not a pandas DataFrame.")
        if frame.columns.duplicated().any():
            raise ValidationError(f"Dataset {name!r} has duplicate column names.")
        if len(frame) > limits.max_rows_per_dataset:
            raise ContextResourceLimitError(
                f"Dataset {name!r} has {len(frame)} rows, over max_rows_per_dataset.",
                limit_name="max_rows_per_dataset",
                limit_value=limits.max_rows_per_dataset,
                actual_value=len(frame),
            )


def relationship_payload(
    datasets: Mapping[str, pd.DataFrame],
    relationships: Sequence[DeclaredRelationship] = (),
    *,
    discover: bool = True,
    discovery_limits: DiscoveryLimits | None = None,
    limits: MultiDatasetLimits | None = None,
) -> tuple[dict[str, Any], AnalyticalKind]:
    """Validate declared relationships and list discovered candidates.

    Returns the ``relationships`` section payload and its truthful kind. No
    join is executed and no frame is modified.
    """
    limits = limits or MultiDatasetLimits()
    _check_datasets(datasets, limits)
    verified: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    declared_pairs: set[frozenset[str]] = set()
    for item in relationships:
        if not isinstance(item, DeclaredRelationship):
            raise ValidationError("relationships must be DeclaredRelationship instances.")
        for name in (item.left, item.right):
            if name not in datasets:
                raise ValidationError(f"Declared relationship names unknown dataset {name!r}.")
        report = validate_relationship(datasets[item.left], datasets[item.right], item.contract)
        entry = {"left_dataset": item.left, "right_dataset": item.right, **report.to_dict()}
        declared_pairs.add(frozenset((item.left, item.right)))
        if report.status in (RelationshipStatus.VERIFIED, RelationshipStatus.EMPTY_VALID):
            verified.append(entry)
        else:
            rejected.append(entry)

    candidates: list[dict[str, Any]] = []
    candidates_dropped = 0
    if discover and len(datasets) > 1:
        discovery = discover_relationships(dict(datasets), limits=discovery_limits)
        for candidate in discovery.candidates:
            if candidate.kind is not RelationshipKind.CANDIDATE:
                continue
            pair = frozenset((candidate.left_dataset, candidate.right_dataset))
            if pair in declared_pairs:
                continue
            if len(candidates) >= limits.max_candidates:
                candidates_dropped += 1
                continue
            candidates.append(candidate.to_dict())

    payload = {
        "datasets": {
            name: {"rows": int(len(frame)), "columns": int(frame.shape[1])}
            for name, frame in datasets.items()
        },
        "verified": verified,
        "rejected": rejected,
        "candidates": candidates,
        "candidates_dropped": candidates_dropped,
        "join_executed": False,
        "notes": [
            "Verified entries passed validation of a caller-declared contract.",
            "Candidates are discovery hints, not verified joins; do not join on them unvalidated.",
            "Aggregating across a one-to-many join must use the fact side to avoid double counting.",
        ],
    }
    if candidates and (verified or rejected):
        kind = AnalyticalKind.MIXED
    elif candidates:
        kind = AnalyticalKind.CANDIDATE_RELATIONSHIP
    elif verified and not rejected:
        kind = AnalyticalKind.VERIFIED_RELATIONSHIP
    elif verified or rejected:
        kind = AnalyticalKind.MIXED
    else:
        kind = AnalyticalKind.INSUFFICIENT_EVIDENCE
    return payload, kind


def build_multi_dataset_context(
    datasets: Mapping[str, pd.DataFrame],
    *,
    relationships: Sequence[DeclaredRelationship] = (),
    discover: bool = True,
    discovery_limits: DiscoveryLimits | None = None,
    limits: MultiDatasetLimits | None = None,
    **sections: Any,
) -> AnalyticalContext:
    """One analytical context spanning several datasets.

    ``sections`` are passed to :func:`build_analytical_context` unchanged
    (``statistics``, ``temporal``, ``comparisons``, ``limits`` ...), except
    ``relationships`` and its kind, which this function owns.
    """
    payload, kind = relationship_payload(
        datasets, relationships, discover=discover,
        discovery_limits=discovery_limits, limits=limits,
    )
    section_kind = dict(sections.pop("section_kind", None) or {})
    section_kind["relationships"] = kind
    provenance = dict(sections.pop("provenance", None) or {})
    provenance.setdefault("datasets", sorted(datasets))
    provenance.setdefault("external_ai_calls", False)
    return build_analytical_context(
        relationships=payload,
        section_kind=section_kind,
        provenance=provenance,
        **sections,
    )
