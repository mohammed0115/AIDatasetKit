"""Cross-dataset aggregation (G7-09) reusing apply_join + group_aggregate."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.contracts.relationship import (
    Cardinality,
    RelationshipContract,
    validate_relationship,
)
from aidatasetkit.core.arguments import is_option, require_instance
from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.evidence.fingerprint import dataset_fingerprint
from aidatasetkit.transform.executor import apply_transform
from aidatasetkit.transform.reshape import group_aggregate_operation
from aidatasetkit.transform.types import TransformLimits
from aidatasetkit.transform.validated_join import apply_validated_join

__all__ = [
    "CROSS_DATASET_AGGREGATE",
    "CrossDatasetAggregateResult",
    "cross_dataset_aggregate",
]

CROSS_DATASET_AGGREGATE = "cross_dataset_aggregate"

UNMATCHED_FACTS_REPORT = "report"
UNMATCHED_FACTS_REFUSE = "refuse"
_UNMATCHED_FACTS_POLICIES = frozenset({UNMATCHED_FACTS_REPORT, UNMATCHED_FACTS_REFUSE})
STATUS_FACT_COVERAGE_INCOMPLETE = "fact_coverage_incomplete"
# Reductions that stay correct when a dimension row is repeated once per fact
# row (fan-out). Every other reduction of a dimension-side column would weight
# the dimension value by its number of facts (NUM-007).
_FANOUT_SAFE_FNS = frozenset({"min", "max"})


def _empty_metrics() -> Mapping[str, int]:
    return MappingProxyType({})


def _empty_reconciliation() -> Mapping[str, Mapping[str, Any]]:
    return MappingProxyType({})


@dataclass(frozen=True, slots=True)
class CrossDatasetAggregateResult:
    frame: pd.DataFrame
    operation_id: str
    relationship: Mapping[str, Any]
    left_fingerprint: str
    right_fingerprint: str
    output_fingerprint: str
    left_row_count: int
    right_row_count: int
    joined_row_count: int
    output_row_count: int
    analytical_grain: str
    warnings: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    metrics: Mapping[str, int] = field(default_factory=_empty_metrics)
    status: str = "unverified"
    reconciliation: Mapping[str, Mapping[str, Any]] = field(
        default_factory=_empty_reconciliation
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "kind": "cross_dataset_aggregation",
            "status": self.status,
            "relationship": dict(self.relationship),
            "left_fingerprint": self.left_fingerprint,
            "right_fingerprint": self.right_fingerprint,
            "output_fingerprint": self.output_fingerprint,
            "left_row_count": self.left_row_count,
            "right_row_count": self.right_row_count,
            "joined_row_count": self.joined_row_count,
            "output_row_count": self.output_row_count,
            "analytical_grain": self.analytical_grain,
            "warnings": list(self.warnings),
            "limitations": list(self.limitations),
            "assumptions": list(self.assumptions),
            "metrics": dict(self.metrics),
            "reconciliation": {
                name: dict(entry) for name, entry in self.reconciliation.items()
            },
        }


def cross_dataset_aggregate(
    left: pd.DataFrame,
    right: pd.DataFrame,
    contract: RelationshipContract,
    *,
    group_by: Sequence[str],
    aggregations: Sequence[Mapping[str, str]],
    fact_side: str = "right",
    unmatched_facts: str = UNMATCHED_FACTS_REPORT,
    limits: TransformLimits | None = None,
) -> CrossDatasetAggregateResult:
    """Join via validated relationship, then aggregate at the declared grain (G7-09).

    ``fact_side`` identifies which dataset holds the measures to aggregate.
    For one-to-many (left unique → right many), facts must be on ``right``;
    for many-to-one, on ``left``. Many-to-many relationships are refused for
    aggregation.

    Grain. Under one-to-many / many-to-one each dimension row is repeated once
    per matching fact row, so a dimension-side column is refused
    (:class:`ValidationError`) for every reduction except ``min``/``max``
    (``sum``/``count``/``mean``/``median``/``std`` would weight it by its fact
    count, e.g. a credit limit summed three times). Aggregate dimension
    measures on the dimension table itself. Join keys shared by name count as
    fact-side columns. Aggregation semantics are those of
    :func:`~aidatasetkit.transform.group_aggregate_operation`: numeric
    reductions refuse text and booleans, and a ``sum`` with no observed value
    is null, not ``0`` (its warnings are repeated here).

    Fact coverage. A fact row whose key has no row on the dimension side
    (an orphan, or a null key dropped by ``null_keys='drop'``) is never lost
    silently:

    * ``unmatched_facts='report'`` (default): the aggregation follows the
      declared ``how``. Unmatched fact rows the join keeps (``right`` /
      ``outer`` with facts on the right, ``left`` / ``outer`` with facts on the
      left) are aggregated in a group whose dimension key is null; rows the
      join excludes are counted. ``metrics`` carries ``fact_input_rows``,
      ``fact_rows_aggregated``, ``unmatched_fact_rows``,
      ``unmatched_fact_rows_retained`` and ``unmatched_fact_rows_excluded``,
      ``warnings`` names the counts, and ``status`` is
      ``'fact_coverage_incomplete'`` instead of ``'verified'``.
    * ``unmatched_facts='refuse'``: :class:`ValidationError` (counts only).

    ``status`` is the relationship status (``'verified'`` or
    ``'empty_valid'``) only when every fact row was aggregated against a
    dimension row. For every ``sum`` aggregation of a numeric fact column,
    ``reconciliation[name]`` reports ``input_known_total``,
    ``aggregated_known_total`` and ``excluded_known_total`` (math.fsum over
    the fact rows; ``input = aggregated + excluded``) and the matching
    ``*_unknown_rows`` counts: a missing amount is counted, never summed as
    zero. Each fact row is aggregated at most once; a join that repeats a
    fact row is refused (double counting). Rows whose ``group_by`` key is
    missing are kept as their own null-keyed group (counted in
    ``missing_group_key_rows``).
    """
    if not is_option(fact_side, {"left", "right"}, name="fact_side"):
        raise ValidationError("fact_side must be 'left' or 'right'.")
    if not is_option(unmatched_facts, _UNMATCHED_FACTS_POLICIES, name="unmatched_facts"):
        raise ValidationError(
            f"unmatched_facts must be one of {sorted(_UNMATCHED_FACTS_POLICIES)}."
        )
    if not group_by:
        raise ValidationError("cross_dataset_aggregate requires group_by.")
    if not aggregations:
        raise ValidationError("cross_dataset_aggregate requires aggregations.")
    if contract.cardinality is Cardinality.MANY_TO_MANY:
        raise ValidationError(
            "cross_dataset_aggregate refuses many_to_many relationships "
            "(double-counting risk)."
        )

    report = validate_relationship(left, right, contract)
    if not report.is_valid:
        raise ValidationError(
            "cross_dataset_aggregate refused invalid relationship "
            "(key values omitted)."
        )

    # Grain check: facts must sit on the many side when cardinality is asymmetric.
    warnings: list[str] = []
    if (
        contract.cardinality is Cardinality.ONE_TO_MANY
        and fact_side != "right"
    ):
        raise ValidationError(
            "analytical_grain violation: one_to_many facts must use fact_side='right'."
        )
    if (
        contract.cardinality is Cardinality.MANY_TO_ONE
        and fact_side != "left"
    ):
        raise ValidationError(
            "analytical_grain violation: many_to_one facts must use fact_side='left'."
        )

    fact_frame = right if fact_side == "right" else left
    taken = {str(c) for c in (*left.columns, *right.columns, *group_by)}
    fact_marker = _fresh_name("__aidk_fact_row__", taken)
    dim_marker = _fresh_name("__aidk_dimension_row__", taken | {fact_marker})
    fact_ids = np.arange(len(fact_frame), dtype="int64")
    if fact_side == "right":
        marked_left = left.assign(**{dim_marker: True})
        marked_right = right.assign(**{fact_marker: fact_ids})
    else:
        marked_left = left.assign(**{fact_marker: fact_ids})
        marked_right = right.assign(**{dim_marker: True})
    joined = apply_validated_join(marked_left, marked_right, contract, limits=limits)
    work = joined.frame
    coverage = _fact_coverage(work, fact_marker, dim_marker, len(fact_frame))
    if coverage["unmatched_fact_rows"] and unmatched_facts == UNMATCHED_FACTS_REFUSE:
        raise ValidationError(
            f"cross_dataset_aggregate refused: {coverage['unmatched_fact_rows']} fact "
            f"row(s) have no matching row on the dimension side "
            f"({coverage['unmatched_fact_rows_excluded']} excluded by the join, "
            f"{coverage['unmatched_fact_rows_retained']} kept with missing dimension "
            "attributes); key values omitted."
        )
    dimension_columns = _dimension_columns(left, right, contract, fact_side)
    # Drop duplicate fact-side identity columns when join suffixes create ambiguity.
    agg_specs = []
    for spec in aggregations:
        if "column" not in spec or "fn" not in spec or "name" not in spec:
            raise ValidationError(
                "aggregations entries require column, fn, and name."
            )
        col = spec["column"]
        if col not in work.columns:
            # Try fact-side suffix
            suffix = contract.suffixes[1] if fact_side == "right" else contract.suffixes[0]
            alt = f"{col}{suffix}"
            if alt in work.columns:
                col = alt
                warnings.append(f"aggregation_column_resolved_via_suffix:{spec['column']}")
            else:
                raise ValidationError(f"aggregation column {spec['column']!r} missing after join.")
        if (
            col in dimension_columns
            and spec["fn"] not in _FANOUT_SAFE_FNS
            and contract.cardinality
            in {Cardinality.ONE_TO_MANY, Cardinality.MANY_TO_ONE}
        ):
            raise ValidationError(
                f"analytical_grain violation: {spec['column']!r} comes from the "
                f"dimension side; {spec['fn']!r} over it would count each "
                "dimension row once per matching fact row. Only min/max are "
                "allowed on dimension columns; aggregate dimension measures "
                "on the dimension table."
            )
        agg_specs.append({"column": col, "fn": spec["fn"], "name": spec["name"]})

    missing_group = [g for g in group_by if g not in work.columns]
    if missing_group:
        raise ValidationError(f"group_by columns missing after join: {missing_group}.")

    missing_key_rows = int(work[list(group_by)].isna().any(axis=1).sum())
    if coverage["unmatched_fact_rows"]:
        warnings.append(f"unmatched_fact_rows:{coverage['unmatched_fact_rows']}")
        warnings.append(
            f"unmatched_fact_rows_excluded_by_join:{coverage['unmatched_fact_rows_excluded']}"
        )
        warnings.append(
            f"unmatched_fact_rows_in_missing_key_group:{coverage['unmatched_fact_rows_retained']}"
        )
    if missing_key_rows:
        warnings.append(f"missing_group_key_rows_kept:{missing_key_rows}")

    # Null group keys (orphan facts kept by the join, or dimension rows with a
    # missing attribute) form their own group instead of leaving the totals.
    op = group_aggregate_operation(
        group_by=list(group_by),
        aggregations=agg_specs,
        missing_groups="keep",
    )
    policy = (
        TransformLimits()
        if limits is None
        else require_instance(limits, TransformLimits, name="limits")
    )
    result = apply_transform(work, op, limits=policy)
    # Engine warnings (unknown sums, skipped missing values); the missing-key
    # count is already reported above.
    warnings.extend(w for w in result.warnings if w not in warnings)
    out = result.frame.sort_values(list(group_by), kind="mergesort").reset_index(drop=True)
    reconciliation = _reconcile_sums(
        aggregations, fact_frame, work[fact_marker], exclude=set(contract.left_on)
        | set(contract.right_on)
    )
    if coverage["unmatched_fact_rows"]:
        status = STATUS_FACT_COVERAGE_INCOMPLETE
    else:
        status = str(report.status)

    assumptions = (
        "single_join_engine_apply_join",
        "aggregation_reuses_group_aggregate",
        "relationship_validated_before_aggregation",
        "many_to_many_refused_for_aggregation",
        "dimension_columns_limited_to_min_max_under_fanout",
        "each_fact_row_aggregated_at_most_once",
        f"unmatched_facts_policy={unmatched_facts}",
    )
    limitations = (
        "no_automatic_currency_or_unit_conversion",
        "caller_must_declare_fact_side_grain",
    )
    metrics = MappingProxyType(
        {
            "group_count": int(len(out)),
            "aggregation_count": len(agg_specs),
            "joined_row_count": int(len(work)),
            **coverage,
            "missing_group_key_rows": missing_key_rows,
            "sum_groups_without_observed_values": int(
                result.metrics.get("sum_groups_without_observed_values", 0)
            ),
        }
    )
    return CrossDatasetAggregateResult(
        frame=out,
        operation_id=CROSS_DATASET_AGGREGATE,
        relationship=report.to_dict(),
        left_fingerprint=dataset_fingerprint(left),
        right_fingerprint=dataset_fingerprint(right),
        output_fingerprint=dataset_fingerprint(out),
        left_row_count=int(len(left)),
        right_row_count=int(len(right)),
        joined_row_count=int(len(work)),
        output_row_count=int(len(out)),
        analytical_grain=f"fact_side={fact_side};cardinality={contract.cardinality}",
        warnings=tuple(warnings),
        limitations=limitations,
        assumptions=assumptions,
        metrics=metrics,
        status=status,
        reconciliation=MappingProxyType(reconciliation),
    )


def _fresh_name(base: str, taken: set[str]) -> str:
    name = base
    counter = 0
    while name in taken:
        counter += 1
        name = f"{base}{counter}"
    return name


def _dimension_columns(
    left: pd.DataFrame,
    right: pd.DataFrame,
    contract: RelationshipContract,
    fact_side: str,
) -> frozenset[str]:
    """Names, after the join, of the columns that come only from the dimension side."""
    if fact_side == "right":
        dim, fact, dim_keys, fact_keys = left, right, contract.left_on, contract.right_on
        dim_suffix = contract.suffixes[0]
    else:
        dim, fact, dim_keys, fact_keys = right, left, contract.right_on, contract.left_on
        dim_suffix = contract.suffixes[1]
    shared_keys = {
        d for d, f in zip(dim_keys, fact_keys, strict=True) if d == f
    }
    fact_names = {str(c) for c in fact.columns}
    out: set[str] = set()
    for column in dim.columns:
        name = str(column)
        if name in shared_keys:
            continue
        out.add(f"{name}{dim_suffix}" if name in fact_names else name)
    return frozenset(out)


def _fact_coverage(
    work: pd.DataFrame, fact_marker: str, dim_marker: str, fact_rows: int
) -> dict[str, int]:
    """Count fact rows aggregated, and unmatched ones kept or excluded by the join."""
    ids = work[fact_marker]
    present = ids.notna()
    if ids[present].duplicated().any():
        raise ValidationError(
            "cross_dataset_aggregate refused: the join repeats fact rows, which "
            "would double count them (analytical grain violation)."
        )
    aggregated = int(present.sum())
    retained = int((present & work[dim_marker].isna()).sum())
    excluded = fact_rows - aggregated
    return {
        "fact_input_rows": int(fact_rows),
        "fact_rows_aggregated": aggregated,
        "unmatched_fact_rows": retained + excluded,
        "unmatched_fact_rows_retained": retained,
        "unmatched_fact_rows_excluded": excluded,
    }


def _reconcile_sums(
    aggregations: Sequence[Mapping[str, str]],
    fact_frame: pd.DataFrame,
    fact_ids: pd.Series,
    *,
    exclude: set[str],
) -> dict[str, Mapping[str, Any]]:
    """input = aggregated + excluded for each ``sum`` over a numeric fact column."""
    included = np.zeros(len(fact_frame), dtype=bool)
    included[fact_ids.dropna().astype("int64").to_numpy()] = True
    out: dict[str, Mapping[str, Any]] = {}
    for spec in aggregations:
        column = spec["column"]
        if spec["fn"] != "sum" or column in exclude or column not in fact_frame.columns:
            continue
        series = fact_frame[column]
        if not pd.api.types.is_numeric_dtype(series):
            continue
        values = series.to_numpy(dtype="float64", na_value=np.nan)
        known = ~np.isnan(values)
        out[str(spec["name"])] = MappingProxyType(
            {
                "column": str(column),
                "input_known_total": math.fsum(values[known]),
                "aggregated_known_total": math.fsum(values[known & included]),
                "excluded_known_total": math.fsum(values[known & ~included]),
                "input_unknown_rows": int((~known).sum()),
                "aggregated_unknown_rows": int((~known & included).sum()),
                "excluded_unknown_rows": int((~known & ~included).sum()),
            }
        )
    return out
