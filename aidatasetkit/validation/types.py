"""Result records of the validation engine.

Every record is a frozen dataclass whose ``to_dict()`` is JSON-safe, carries no
data value and no fitted object, and (for the two top-level results) states its
``schema``. Row identities are reported as digests and counts, never as values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.types import TaskType
from aidatasetkit.evaluation import MetricDirection
from aidatasetkit.evidence.guidance import Guidance
from aidatasetkit.statistics.bootstrap import BootstrapInterval
from aidatasetkit.training import DataSplit, TrainingResult

__all__ = [
    "CROSS_VALIDATION_SCHEMA",
    "RECOMMENDATION_SCHEMA",
    "CrossValidationResult",
    "FoldAssignment",
    "FoldOutcome",
    "LeakageReport",
    "MetricSummary",
    "SplitPlan",
    "Strategy",
    "ValidationRecommendation",
]

CROSS_VALIDATION_SCHEMA = "aidatasetkit.validation.cross_validation/1"
RECOMMENDATION_SCHEMA = "aidatasetkit.validation.recommendation/1"


class Strategy(StrEnum):
    """The validation strategies, each backed by one scikit-learn splitter."""

    KFOLD = "kfold"  # sklearn.model_selection.KFold
    STRATIFIED = "stratified"  # StratifiedKFold
    GROUP = "group"  # GroupKFold
    TIME_SERIES = "time_series"  # TimeSeriesSplit
    REPEATED = "repeated"  # KFold / StratifiedKFold, one seed per repeat


@dataclass(frozen=True, slots=True)
class FoldAssignment:
    """Which rows train and which rows evaluate in one fold.

    Positions are positional (``iloc``) indices into the caller's frame, sorted
    and read-only.
    """

    index: int
    repeat: int
    train_positions: np.ndarray = field(repr=False)
    evaluation_positions: np.ndarray = field(repr=False)
    seed: int | None = None

    def as_split(self) -> DataSplit:
        """The same rows as a training-layer :class:`DataSplit`.

        Reused rather than re-implemented: it owns the row-identity digest, so
        a fold and a single split are fingerprinted the same way.
        """
        total = len(self.train_positions) + len(self.evaluation_positions)
        return DataSplit(
            train_positions=self.train_positions,
            evaluation_positions=self.evaluation_positions,
            stratified=False,
            validation_size=len(self.evaluation_positions) / total,
            random_state=-1 if self.seed is None else self.seed,
            note=f"cross-validation fold {self.index} (repeat {self.repeat})",
        )

    def take(self, frame: pd.DataFrame, *, evaluation: bool = False) -> pd.DataFrame:
        """One side of the fold, selected positionally (``iloc``).

        Not ``DataSplit.take``: a forward-chaining fold leaves the later rows
        out of both sides, so the fold's rows need not cover the frame.
        """
        positions = self.evaluation_positions if evaluation else self.train_positions
        return frame.iloc[positions]

    @property
    def fingerprint(self) -> str:
        """Digest of the row positions on each side (same as ``DataSplit``)."""
        return self.as_split().fingerprint

    def to_dict(self) -> dict[str, Any]:
        """Counts and the digest; never the positions themselves."""
        return {
            "index": self.index,
            "repeat": self.repeat,
            "seed": self.seed,
            "train_rows": int(len(self.train_positions)),
            "evaluation_rows": int(len(self.evaluation_positions)),
            "fingerprint": self.fingerprint,
        }


@dataclass(frozen=True, slots=True)
class SplitPlan:
    """The folds of one validation run, and why this strategy was used."""

    strategy: Strategy
    reason: str
    n_splits: int
    n_repeats: int
    shuffle: bool
    seeds: tuple[int, ...]
    splitter: str
    folds: tuple[FoldAssignment, ...]
    group_column: str | None = None
    time_column: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping, folds as counts and digests."""
        return {
            "strategy": self.strategy.value,
            "reason": self.reason,
            "splitter": self.splitter,
            "n_splits": self.n_splits,
            "n_repeats": self.n_repeats,
            "shuffle": self.shuffle,
            "seeds": list(self.seeds),
            "group_column": self.group_column,
            "time_column": self.time_column,
            "folds": [fold.to_dict() for fold in self.folds],
        }


@dataclass(frozen=True, slots=True)
class FoldOutcome:
    """One fold, measured: the model and the baseline on the same rows."""

    assignment: FoldAssignment
    metrics: dict[str, float | None]
    baseline_metrics: dict[str, float | None]
    unavailable: dict[str, str]
    duplicate_rows_across_boundary: int
    training: TrainingResult | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping; the fitted model is not included."""
        return {
            **self.assignment.to_dict(),
            "metrics": dict(self.metrics),
            "baseline_metrics": dict(self.baseline_metrics),
            "unavailable": dict(self.unavailable),
            "duplicate_rows_across_boundary": self.duplicate_rows_across_boundary,
        }


@dataclass(frozen=True, slots=True)
class MetricSummary:
    """One metric across folds: mean, spread, interval, and the baseline gap.

    ``improvement`` is oriented so that a positive value means the model beat
    the baseline, whatever the metric's direction.
    """

    name: str
    direction: MetricDirection
    values: tuple[float, ...]
    mean: float | None
    std: float | None
    interval: BootstrapInterval | None
    baseline_mean: float | None
    improvement: float | None

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {
            "name": self.name,
            "direction": self.direction.value,
            "values": list(self.values),
            "mean": self.mean,
            "std": self.std,
            "interval": None if self.interval is None else self.interval.to_dict(),
            "baseline_mean": self.baseline_mean,
            "improvement_over_baseline": self.improvement,
        }


@dataclass(frozen=True, slots=True)
class LeakageReport:
    """Leakage signals found before trusting the scores (G2-VAL-09).

    Counts only: an exact duplicate (features and target) whose copies sit on
    both sides of a fold boundary is counted, never shown. Target-leakage
    signals are the profiling layer's own findings on each training fold,
    reported as ``(code, column name)``.
    """

    duplicate_rows_per_fold: tuple[int, ...]
    target_leakage_signals: tuple[tuple[str, str], ...] = ()
    deterministic_columns: tuple[str, ...] = ()
    duplicate_rows_sampled: int = 0
    duplicate_rows_observed: int = 0
    duplicate_rows_expected_by_chance: int | None = None

    @property
    def duplicate_rows_total(self) -> int:
        """Evaluation rows, summed over folds, with an exact copy in training."""
        return int(sum(self.duplicate_rows_per_fold))

    @property
    def duplicates_expected(self) -> bool:
        """Whether equal rows are about as common as chance alone predicts (D-117).

        True when shuffling every column independently still produces at least
        half the observed duplicate rows: the rows are probably distinct records
        with equal values (few, low-cardinality columns), not copies.
        """
        expected = self.duplicate_rows_expected_by_chance
        return bool(
            self.duplicate_rows_observed
            and expected is not None
            and expected >= 0.5 * self.duplicate_rows_observed
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {
            "duplicate_rows_across_boundary_total": self.duplicate_rows_total,
            "duplicate_rows_across_boundary_per_fold": list(self.duplicate_rows_per_fold),
            "target_leakage_signals": [
                {"code": code, "column": column}
                for code, column in self.target_leakage_signals
            ],
            "deterministic_columns": list(self.deterministic_columns),
            "duplicate_rows_sampled": self.duplicate_rows_sampled,
            "duplicate_rows_observed": self.duplicate_rows_observed,
            "duplicate_rows_expected_by_chance": self.duplicate_rows_expected_by_chance,
            "duplicates_expected_by_chance": self.duplicates_expected,
        }


@dataclass(frozen=True, slots=True)
class CrossValidationResult:
    """A cross-validated estimate of one model, with its baseline and guidance."""

    task_type: TaskType
    target_name: str
    model_name: str
    external_model: bool
    baseline_model: str
    plan: SplitPlan
    folds: tuple[FoldOutcome, ...]
    summaries: tuple[MetricSummary, ...]
    primary_metric: str
    leakage: LeakageReport
    warnings: tuple[str, ...]
    guidance: Guidance
    config_summary: dict[str, Any] = field(default_factory=dict)
    held_back_features: dict[str, str] = field(default_factory=dict)
    converted_features: tuple[str, ...] = ()
    validation_notes: tuple[str, ...] = ()

    def summary_for(self, metric: str) -> MetricSummary:
        """The summary of one metric by name."""
        for summary in self.summaries:
            if summary.name == metric:
                return summary
        raise KeyError(
            f"{metric!r} was not summarised. Summarised: "
            f"{[s.name for s in self.summaries]}."
        )

    @property
    def primary(self) -> MetricSummary:
        """The summary of :attr:`primary_metric`."""
        return self.summary_for(self.primary_metric)

    def __str__(self) -> str:
        """A short table: mean +/- std per metric beside the baseline (01-F1, D-134).

        ``repr`` is unchanged (the full dataclass); this is what ``print`` shows.
        """

        def show(value: float | None) -> str:
            return "n/a" if value is None else f"{value:.4g}"

        strategy = getattr(self.plan.strategy, "value", self.plan.strategy)
        lines = [
            f"Cross-validation of {self.model_name} on {self.target_name!r} "
            f"({self.task_type.value}): strategy {strategy}, {len(self.folds)} folds",
        ]
        rows = [("metric", "mean +/- std", "baseline")]
        for summary in self.summaries:
            mark = " *" if summary.name == self.primary_metric else ""
            spread = (
                f"{show(summary.mean)} +/- {show(summary.std)}"
                if summary.mean is not None else "n/a"
            )
            rows.append((summary.name + mark, spread, show(summary.baseline_mean)))
        widths = [max(len(row[i]) for row in rows) for i in range(3)]
        for row in rows:
            lines.append("  " + "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip())
        lines.append("  (* primary metric; baseline: " + self.baseline_model + ")")
        if self.warnings:
            lines.append(f"  {len(self.warnings)} warning(s); see .warnings and .guidance")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key; no data, no fitted object."""
        return {
            "schema": CROSS_VALIDATION_SCHEMA,
            "task_type": self.task_type.value,
            "target_name": self.target_name,
            "model_name": self.model_name,
            "external_model": self.external_model,
            "baseline_model": self.baseline_model,
            "primary_metric": self.primary_metric,
            "plan": self.plan.to_dict(),
            "folds": [fold.to_dict() for fold in self.folds],
            "summaries": [summary.to_dict() for summary in self.summaries],
            "leakage": self.leakage.to_dict(),
            "warnings": list(self.warnings),
            "guidance": self.guidance.to_dict(),
            "config": dict(self.config_summary),
            "held_back_features": dict(self.held_back_features),
            "converted_features": list(self.converted_features),
            "validation_notes": list(self.validation_notes),
        }


@dataclass(frozen=True, slots=True)
class ValidationRecommendation:
    """Which validation strategy fits this data, and the facts behind it."""

    strategy: Strategy
    n_splits: int
    n_repeats: int
    reasons: tuple[str, ...]
    facts: dict[str, Any]
    guidance: Guidance

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key."""
        return {
            "schema": RECOMMENDATION_SCHEMA,
            "strategy": self.strategy.value,
            "n_splits": self.n_splits,
            "n_repeats": self.n_repeats,
            "reasons": list(self.reasons),
            "facts": dict(self.facts),
            "guidance": self.guidance.to_dict(),
        }
