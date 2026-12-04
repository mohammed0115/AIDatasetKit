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
  verified only, candidates only, mixed, or insufficient evidence (empty,
  rejected-only or vacuous validations). Candidates are never presented as
  verified joins.

Dataset text inside payloads is data, not instructions. Result tables are
exported under a default-deny column policy (R1-B, AI-002); the G9 truth notes
and best-effort redaction apply on top.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from aidatasetkit.contracts import (
    DiscoveryLimits,
    RelationshipContract,
    RelationshipKind,
    discover_relationships,
)
from aidatasetkit.contracts.relationship import RelationshipStatus, validate_relationship
from aidatasetkit.core.exceptions import ContextResourceLimitError, ValidationError
from aidatasetkit.evidence.context_builder import (
    build_analytical_context,
    derive_relationship_kind,
    export_result_table,
    issue_relationship_evidence,
    json_cell,
    result_frame,
)
from aidatasetkit.evidence.context_types import AnalyticalContext, AnalyticalKind, as_mapping

__all__ = [
    "DeclaredRelationship",
    "MultiDatasetLimits",
    "build_multi_dataset_context",
    "relationship_payload",
    "result_payload",
]


#: Former private names, kept for callers (and audit probes) that imported them.
_json_cell = json_cell
_result_frame = result_frame


def result_payload(
    result: Any,
    *,
    max_rows: int = 200,
    allow_columns: Sequence[str] = (),
    column_roles: Mapping[str, str] | None = None,
    label_policy: str = "digest",
) -> dict[str, Any]:
    """Evidence plus the bounded result table of an analytical result.

    ``result`` is any producer result exposing ``to_dict()`` and a ``frame``
    or ``table`` DataFrame, or a mapping (returned with no table).

    **Default deny (AI-002).** A cell is exported in clear only when its column
    is

    * a numeric (or boolean) measure whose name is not personal or
      identifier-like and whose values do not look like codes (all values of
      eight or more digits, or ten or more distinct integers of one width);
    * a period or structural column the producer declares (the period of a
      temporal result, the metric/statistic columns of a segment comparison);
    * named in ``allow_columns``, or declared ``"measure"`` / ``"period"`` in
      ``column_roles``.

    Group labels the producer declares (``group_by`` columns, compared segments,
    frequency categories) and columns declared ``"label"`` follow
    ``label_policy``: ``"digest"`` (default, ``sha256:`` digest; guessable for
    small domains), ``"redact"`` or ``"clear"``. Every other cell becomes
    ``"[redacted]"``; text is never exported by inference. The same hidden
    values are replaced wherever the producer repeats them in its evidence.
    Every decision is recorded under ``result_privacy``. Non-finite numbers
    (NaN and infinities) become ``None`` and are counted in
    ``non_finite_cells``.
    """
    if type(max_rows) is not int or max_rows < 0:
        raise ValidationError("max_rows must be a non-negative integer.")
    evidence = as_mapping(result, path="result") or {}
    frame = result_frame(result)
    if frame is None:
        return {"evidence": dict(evidence), "results": None}
    rows, scrubbed, manifest, non_finite = export_result_table(
        result, frame, evidence, max_rows=max_rows, allow_columns=allow_columns,
        column_roles=column_roles, label_policy=label_policy,
    )
    return {
        "evidence": scrubbed,
        "results": rows,
        "result_columns": [str(c) for c in frame.columns],
        "result_row_count": int(len(frame)),
        "results_truncated": len(frame) > max_rows,
        "non_finite_cells": non_finite,
        "result_privacy": manifest,
    }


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
    join is executed and no frame is modified. The payload is a
    :class:`RelationshipEvidence` (a ``dict``): passed unmodified to
    :func:`build_analytical_context`, its verified entries stay verified; a
    copy, an edited payload or a JSON round trip is plain data, whose verified
    claims count as candidates (RV-002).
    """
    limits = limits or MultiDatasetLimits()
    _check_datasets(datasets, limits)
    verified: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    vacuous: list[dict[str, Any]] = []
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
        if report.status is RelationshipStatus.VERIFIED:
            verified.append(entry)
        elif report.status is RelationshipStatus.EMPTY_VALID:
            vacuous.append(entry)  # zero rows cannot verify a relationship (NEW-PRIV-001)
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
        "unverifiable": vacuous,
        "candidates": candidates,
        "candidates_dropped": candidates_dropped,
        "join_executed": False,
        "notes": [
            "Verified entries passed validation of a caller-declared contract.",
            "Unverifiable entries validated vacuously on empty input; they verify nothing.",
            "Candidates are discovery hints, not verified joins; do not join on them unvalidated.",
            "Aggregating across a one-to-many join must use the fact side to avoid double counting.",
        ],
    }
    # Issued: the builder trusts the verified reports in it only while this
    # exact, unmodified object is passed on (RV-002).
    issued = issue_relationship_evidence(payload)
    return issued, derive_relationship_kind(issued)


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
    ``relationships``, which this function owns. Its truth class is derived from
    the validation and discovery evidence by the builder, exactly as on every
    other entry point; a ``section_kind`` override that the evidence does not
    support is refused and recorded in the section's limitations.
    """
    payload, _ = relationship_payload(
        datasets, relationships, discover=discover,
        discovery_limits=discovery_limits, limits=limits,
    )
    section_kind = dict(sections.pop("section_kind", None) or {})
    provenance = dict(sections.pop("provenance", None) or {})
    provenance.setdefault("datasets", sorted(datasets))
    provenance.setdefault("external_ai_calls", False)
    return build_analytical_context(
        relationships=payload,
        section_kind=section_kind,
        provenance=provenance,
        **sections,
    )
