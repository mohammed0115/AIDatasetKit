"""Relationship discovery (G7-08).

Produces bounded *candidate* relationships. Candidates are never treated as
verified business relationships. Join execution is never performed here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any

import pandas as pd

from aidatasetkit.contracts.relationship import (
    Cardinality,
    RelationshipContract,
    RelationshipStatus,
    validate_relationship,
)
from aidatasetkit.core.arguments import require_instance, require_real
from aidatasetkit.core.exceptions import LibraryResourceLimitError, ValidationError
from aidatasetkit.core.timeout import deadline_steps

__all__ = [
    "DISCOVER_RELATIONSHIPS",
    "DiscoveryLimits",
    "DiscoveryReport",
    "RelationshipKind",
    "RelationshipCandidate",
    "discover_relationships",
]

DISCOVER_RELATIONSHIPS = "discover_relationships"

_DEFAULT_MAX_DATASETS = 8
_DEFAULT_MAX_CANDIDATE_COLUMNS = 40
_DEFAULT_MAX_CANDIDATE_RELATIONSHIPS = 50
_DEFAULT_MAX_COMPOSITE_COMBINATIONS = 20
_DEFAULT_MAX_ROWS = 1_000_000
_DEFAULT_MAX_CELLS = 10_000_000
_DEFAULT_MAX_PAIRWISE_WORK = 5_000


class RelationshipKind(StrEnum):
    """Machine-readable relationship interpretation for agents."""

    DECLARED = "declared_relationship"
    OBSERVED = "observed_relationship"
    CANDIDATE = "candidate_relationship"
    VERIFIED = "verified_relationship"
    REJECTED = "rejected_relationship"


@dataclass(frozen=True, slots=True)
class DiscoveryLimits:
    """Finite resource policy for relationship discovery."""

    max_datasets: int | None = _DEFAULT_MAX_DATASETS
    max_candidate_columns: int | None = _DEFAULT_MAX_CANDIDATE_COLUMNS
    max_candidate_relationships: int | None = _DEFAULT_MAX_CANDIDATE_RELATIONSHIPS
    max_composite_combinations: int | None = _DEFAULT_MAX_COMPOSITE_COMBINATIONS
    max_rows: int | None = _DEFAULT_MAX_ROWS
    max_cells: int | None = _DEFAULT_MAX_CELLS
    max_pairwise_work: int | None = _DEFAULT_MAX_PAIRWISE_WORK

    def __post_init__(self) -> None:
        for name in (
            "max_datasets",
            "max_candidate_columns",
            "max_candidate_relationships",
            "max_composite_combinations",
            "max_rows",
            "max_cells",
            "max_pairwise_work",
        ):
            value = getattr(self, name)
            if value is None:
                continue
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValidationError(f"{name} must be a positive integer or None.")


@dataclass(frozen=True, slots=True)
class RelationshipCandidate:
    left_dataset: str
    right_dataset: str
    left_on: tuple[str, ...]
    right_on: tuple[str, ...]
    kind: RelationshipKind
    candidate_cardinality: str
    name_match: bool
    dtype_compatible: bool
    left_unique: bool
    right_unique: bool
    left_null_rate: float
    right_null_rate: float
    key_overlap_rate: float
    score: float
    limitations: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "left_dataset": self.left_dataset,
            "right_dataset": self.right_dataset,
            "left_on": list(self.left_on),
            "right_on": list(self.right_on),
            "kind": str(self.kind),
            "candidate_cardinality": self.candidate_cardinality,
            "name_match": self.name_match,
            "dtype_compatible": self.dtype_compatible,
            "left_unique": self.left_unique,
            "right_unique": self.right_unique,
            "left_null_rate": self.left_null_rate,
            "right_null_rate": self.right_null_rate,
            "key_overlap_rate": self.key_overlap_rate,
            "score": self.score,
            "limitations": list(self.limitations),
            "warnings": list(self.warnings),
            # Explicit agent guidance
            "not_verified_business_relationship": self.kind
            is RelationshipKind.CANDIDATE,
        }


def _empty_metrics() -> Mapping[str, int]:
    return MappingProxyType({})


@dataclass(frozen=True, slots=True)
class DiscoveryReport:
    operation_id: str
    candidates: tuple[RelationshipCandidate, ...]
    dataset_names: tuple[str, ...]
    warnings: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    metrics: Mapping[str, int] = field(default_factory=_empty_metrics)
    sampled: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "kind": "relationship_discovery",
            "candidates": [c.to_dict() for c in self.candidates],
            "dataset_names": list(self.dataset_names),
            "warnings": list(self.warnings),
            "limitations": list(self.limitations),
            "assumptions": list(self.assumptions),
            "metrics": dict(self.metrics),
            "sampled": self.sampled,
        }


class DiscoveryResourceLimitError(LibraryResourceLimitError, ValidationError):
    """Discovery projected work exceeded configured limits."""

    code = "DISCOVERY_RESOURCE_LIMIT"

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


def discover_relationships(
    datasets: Mapping[str, pd.DataFrame],
    *,
    limits: DiscoveryLimits | None = None,
    include_composites: bool = True,
    min_overlap_rate: float = 0.05,
) -> DiscoveryReport:
    """Discover *candidate* relationships across named datasets (G7-08).

    Never executes joins. Never auto-promotes candidates to verified.
    Matching names alone are insufficient for verification.
    """
    if not isinstance(datasets, Mapping) or not datasets:
        raise ValidationError("discover_relationships requires a non-empty name→frame map.")
    require_real(min_overlap_rate, name="min_overlap_rate")
    policy = (
        DiscoveryLimits()
        if limits is None
        else require_instance(limits, DiscoveryLimits, name="limits")
    )
    names = tuple(sorted(datasets.keys()))
    frames: dict[str, pd.DataFrame] = {}
    for name in names:
        frame = datasets[name]
        if not isinstance(frame, pd.DataFrame):
            raise ValidationError(f"Dataset {name!r} must be a pandas DataFrame.")
        frames[name] = frame

    if policy.max_datasets is not None and len(names) > policy.max_datasets:
        raise DiscoveryResourceLimitError(
            f"Dataset count exceeds max_datasets ({len(names)} > {policy.max_datasets}).",
            limit_name="max_datasets",
            configured_limit=policy.max_datasets,
            observed_value=len(names),
        )

    warnings: list[str] = []
    sampled = False
    for name, frame in frames.items():
        rows = int(len(frame))
        cols = int(frame.shape[1])
        cells = rows * max(cols, 1)
        if policy.max_rows is not None and rows > policy.max_rows:
            raise DiscoveryResourceLimitError(
                f"Dataset {name!r} rows exceed max_rows ({rows} > {policy.max_rows}).",
                limit_name="max_rows",
                configured_limit=policy.max_rows,
                observed_value=rows,
            )
        if policy.max_cells is not None and cells > policy.max_cells:
            raise DiscoveryResourceLimitError(
                f"Dataset {name!r} cells exceed max_cells ({cells} > {policy.max_cells}).",
                limit_name="max_cells",
                configured_limit=policy.max_cells,
                observed_value=cells,
            )

    # Bound candidate columns per dataset (prefer name-overlapping columns).
    column_sets = {n: [str(c) for c in frames[n].columns] for n in names}
    total_cols = sum(len(v) for v in column_sets.values())
    if policy.max_candidate_columns is not None and total_cols > policy.max_candidate_columns:
        # Keep intersection-heavy columns first, then truncate per dataset.
        warnings.append("candidate_columns_truncated")
        sampled = True
        for n in names:
            dataset_columns = column_sets[n]
            others = set()
            for m in names:
                if m != n:
                    others.update(column_sets[m])
            ranked = sorted(dataset_columns, key=lambda c: (0 if c in others else 1, c))
            keep = max(1, policy.max_candidate_columns // max(len(names), 1))
            column_sets[n] = ranked[:keep]

    projected_work = 0
    for i, left_name in enumerate(names):
        for right_name in names[i + 1 :]:
            projected_work += len(column_sets[left_name]) * len(column_sets[right_name])
    if policy.max_pairwise_work is not None and projected_work > policy.max_pairwise_work:
        raise DiscoveryResourceLimitError(
            f"Projected discovery work exceeds max_pairwise_work "
            f"({projected_work} > {policy.max_pairwise_work}).",
            limit_name="max_pairwise_work",
            configured_limit=policy.max_pairwise_work,
            observed_value=projected_work,
        )

    candidates: list[RelationshipCandidate] = []
    composite_budget = (
        policy.max_composite_combinations
        if policy.max_composite_combinations is not None
        else 10**9
    )
    composites_used = 0

    for i, left_name in enumerate(names):
        for right_name in names[i + 1 :]:
            left = frames[left_name]
            right = frames[right_name]
            left_cols = column_sets[left_name]
            right_cols = column_sets[right_name]
            # Single-column candidates: same name preferred; dtype-compatible only.
            shared_names = sorted(set(left_cols) & set(right_cols))
            for col in deadline_steps(shared_names):
                cand = _score_pair(
                    left_name,
                    right_name,
                    left,
                    right,
                    (col,),
                    (col,),
                    name_match=True,
                    min_overlap_rate=min_overlap_rate,
                )
                if cand is not None:
                    candidates.append(cand)

            if include_composites and composites_used < composite_budget:
                # Two-column composites from shared names only (bounded).
                for a_idx, a in enumerate(shared_names):
                    for b in deadline_steps(shared_names[a_idx + 1 :]):
                        if composites_used >= composite_budget:
                            break
                        cand = _score_pair(
                            left_name,
                            right_name,
                            left,
                            right,
                            (a, b),
                            (a, b),
                            name_match=True,
                            min_overlap_rate=min_overlap_rate,
                        )
                        composites_used += 1
                        if cand is not None:
                            candidates.append(cand)

    candidates.sort(key=lambda c: (-c.score, c.left_dataset, c.right_dataset, c.left_on))
    if (
        policy.max_candidate_relationships is not None
        and len(candidates) > policy.max_candidate_relationships
    ):
        warnings.append("candidate_relationships_truncated")
        sampled = True
        candidates = candidates[: policy.max_candidate_relationships]

    assumptions = (
        "candidates_are_not_verified_business_relationships",
        "name_match_alone_insufficient",
        "value_overlap_alone_insufficient",
        "discovery_does_not_execute_joins",
        "raw_key_values_omitted_from_evidence",
    )
    limitations = (
        "relationship_meaning_not_inferred",
        (
            "sampled_evidence_not_complete_referential_integrity"
            if sampled
            else "complete_scan_within_configured_limits"
        ),
    )
    metrics = MappingProxyType(
        {
            "dataset_count": len(names),
            "candidate_count": len(candidates),
            "projected_pairwise_work": int(projected_work),
            "composite_combinations_evaluated": int(composites_used),
        }
    )
    return DiscoveryReport(
        operation_id=DISCOVER_RELATIONSHIPS,
        candidates=tuple(candidates),
        dataset_names=names,
        warnings=tuple(warnings),
        limitations=limitations if isinstance(limitations, tuple) else (limitations,),
        assumptions=assumptions,
        metrics=metrics,
        sampled=sampled,
    )


def promote_candidate_to_verified(
    left: pd.DataFrame,
    right: pd.DataFrame,
    candidate: RelationshipCandidate,
    *,
    cardinality: Cardinality | None = None,
) -> RelationshipKind:
    """Optionally verify a candidate via G7-W2 validate_relationship.

    Returns VERIFIED or REJECTED. Never mutates contracts automatically.
    """
    card = cardinality or Cardinality(candidate.candidate_cardinality)
    contract = RelationshipContract(
        left_on=candidate.left_on,
        right_on=candidate.right_on,
        cardinality=card,
        duplicate_keys="allow",
        null_keys="error",
    )
    report = validate_relationship(left, right, contract)
    if report.status is RelationshipStatus.VERIFIED:
        return RelationshipKind.VERIFIED
    return RelationshipKind.REJECTED


def _score_pair(
    left_name: str,
    right_name: str,
    left: pd.DataFrame,
    right: pd.DataFrame,
    left_on: Sequence[str],
    right_on: Sequence[str],
    *,
    name_match: bool,
    min_overlap_rate: float,
) -> RelationshipCandidate | None:
    left_keys = list(left_on)
    right_keys = list(right_on)
    if any(c not in left.columns for c in left_keys):
        return None
    if any(c not in right.columns for c in right_keys):
        return None
    if not _dtypes_compatible(left, right, left_keys, right_keys):
        return None

    left_work = left.dropna(subset=left_keys)
    right_work = right.dropna(subset=right_keys)
    left_n = max(int(len(left)), 1)
    right_n = max(int(len(right)), 1)
    left_null_rate = 1.0 - (len(left_work) / left_n)
    right_null_rate = 1.0 - (len(right_work) / right_n)
    if len(left_work) == 0 or len(right_work) == 0:
        return None

    left_unique = not left_work.duplicated(subset=left_keys).any()
    right_unique = not right_work.duplicated(subset=right_keys).any()
    left_index = left_work.groupby(left_keys, dropna=False, sort=False, observed=True).size().index
    right_index = right_work.groupby(right_keys, dropna=False, sort=False, observed=True).size().index
    common = left_index.intersection(right_index)
    denom = max(min(len(left_index), len(right_index)), 1)
    overlap = len(common) / denom
    if overlap < min_overlap_rate and not (name_match and overlap > 0):
        # Name match with any overlap still yields a weak candidate.
        if not (name_match and len(common) > 0):
            return None

    if left_unique and right_unique:
        card = Cardinality.ONE_TO_ONE
    elif left_unique and not right_unique:
        card = Cardinality.ONE_TO_MANY
    elif not left_unique and right_unique:
        card = Cardinality.MANY_TO_ONE
    else:
        card = Cardinality.MANY_TO_MANY

    score = 0.0
    if name_match:
        score += 0.35
    score += 0.35 * overlap
    if left_unique or right_unique:
        score += 0.15
    score += 0.15 * (1.0 - max(left_null_rate, right_null_rate))
    # Name match alone never reaches "verified-like" confidence.
    warnings = []
    if name_match and overlap < 0.5:
        warnings.append("name_match_with_weak_overlap")
    if not name_match:
        warnings.append("dtype_overlap_without_name_match")
    limitations = (
        "candidate_only_not_auto_trusted",
        "matching_names_insufficient_for_verification",
        "matching_values_insufficient_for_business_meaning",
    )
    return RelationshipCandidate(
        left_dataset=left_name,
        right_dataset=right_name,
        left_on=tuple(left_on),
        right_on=tuple(right_on),
        kind=RelationshipKind.CANDIDATE,
        candidate_cardinality=str(card),
        name_match=name_match,
        dtype_compatible=True,
        left_unique=bool(left_unique),
        right_unique=bool(right_unique),
        left_null_rate=float(left_null_rate),
        right_null_rate=float(right_null_rate),
        key_overlap_rate=float(overlap),
        score=float(round(score, 6)),
        limitations=limitations,
        warnings=tuple(warnings),
    )


def _dtypes_compatible(
    left: pd.DataFrame,
    right: pd.DataFrame,
    left_on: Sequence[str],
    right_on: Sequence[str],
) -> bool:
    for lcol, rcol in zip(left_on, right_on, strict=True):
        lnum = pd.api.types.is_numeric_dtype(left[lcol])
        rnum = pd.api.types.is_numeric_dtype(right[rcol])
        if lnum != rnum:
            return False
        ldt = pd.api.types.is_datetime64_any_dtype(left[lcol])
        rdt = pd.api.types.is_datetime64_any_dtype(right[rcol])
        if ldt != rdt:
            return False
    return True
