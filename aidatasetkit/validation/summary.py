"""Summarising fold scores and wording the guidance for a cross-validation run.

What this does: mean and standard deviation of each metric across folds
(NumPy), a percentile bootstrap interval of the mean
(:func:`~aidatasetkit.statistics.bootstrap_mean_interval`, i.e.
``scipy.stats.bootstrap``), the gap to the baseline, and the plain-language
guidance built from those numbers with :mod:`aidatasetkit.evidence.guidance`.

What it does not do: compute a metric (that is the evaluation layer) or decide
anything for the caller.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from aidatasetkit.evaluation import MetricDirection, metric_direction
from aidatasetkit.evidence.guidance import (
    Guidance,
    build_guidance,
    gap_within_interval_caveat,
    high_variation_caveat,
    imbalance_caveat,
    small_fold_caveat,
    temporal_caveat,
)
from aidatasetkit.statistics.bootstrap import bootstrap_mean_interval
from aidatasetkit.validation.types import FoldOutcome, LeakageReport, MetricSummary, SplitPlan

__all__ = ["GuidanceFacts", "cross_validation_guidance", "summarise_metric", "fold_warnings"]


def summarise_metric(name: str, folds: Sequence[FoldOutcome], seed: int) -> MetricSummary:
    """Mean, sample std, bootstrap interval and baseline gap of one metric."""
    values = tuple(float(v) for f in folds if (v := f.metrics.get(name)) is not None)
    baseline = [float(v) for f in folds if (v := f.baseline_metrics.get(name)) is not None]
    direction = metric_direction(name)
    mean = float(np.mean(values)) if values else None
    std = float(np.std(values, ddof=1)) if len(values) >= 2 else None
    interval = bootstrap_mean_interval(values, random_state=seed) if len(values) >= 2 else None
    baseline_mean = float(np.mean(baseline)) if baseline else None
    improvement = None
    if mean is not None and baseline_mean is not None:
        sign = 1.0 if direction is MetricDirection.HIGHER_IS_BETTER else -1.0
        improvement = sign * (mean - baseline_mean)
    return MetricSummary(
        name=name,
        direction=direction,
        values=values,
        mean=mean,
        std=std,
        interval=interval,
        baseline_mean=baseline_mean,
        improvement=improvement,
    )


def fold_warnings(
    folds: Sequence[FoldOutcome], leakage: LeakageReport, plan: SplitPlan, stratifiable: bool
) -> tuple[str, ...]:
    """Machine-readable-ish warnings: unavailable metrics, duplicates, leakage."""
    warnings: list[str] = []
    reasons: dict[str, list[str]] = {}
    for fold in folds:
        for metric, reason in fold.unavailable.items():
            reasons.setdefault(metric, []).append(reason)
    for metric, found in sorted(reasons.items()):
        warnings.append(
            f"{metric} was unavailable in {len(found)} of {len(folds)} folds: {found[0]}"
        )
    if leakage.duplicate_rows_total:
        warnings.append(
            f"{leakage.duplicate_rows_total} evaluation row(s) across all folds have an "
            "exact copy (same features and target) in their training fold; those "
            "scores are optimistic."
        )
    for code, column in leakage.target_leakage_signals:
        warnings.append(f"Possible target leakage ({code}) in column {column!r}.")
    if stratifiable and plan.strategy.value == "kfold":
        warnings.append(
            "Classification validated with plain k-fold: class proportions can differ "
            "between folds. strategy='stratified' keeps them equal."
        )
    return tuple(warnings)


@dataclass(frozen=True, slots=True)
class GuidanceFacts:
    """The measured facts the guidance is worded from."""

    model: str
    baseline: str
    primary: MetricSummary
    plan: SplitPlan
    smallest_fold: int
    leakage: LeakageReport
    minority_ratio: float | None = None
    minority_count: int | None = None
    unused_datetime: tuple[str, ...] = ()
    class_weighted: bool = False
    neural_network: bool = False


def cross_validation_guidance(facts: GuidanceFacts) -> Guidance:
    """Summary, caveats and next steps for one cross-validation run."""
    primary, plan = facts.primary, facts.plan
    interval = primary.interval
    width = None if interval is None else interval.width
    caveats = (
        small_fold_caveat(facts.smallest_fold),
        high_variation_caveat(primary.name, primary.mean, primary.std),
        gap_within_interval_caveat(
            primary.name, primary.improvement, width, baseline_name=facts.baseline
        ),
        imbalance_caveat(facts.minority_ratio, facts.minority_count),
        temporal_caveat(plan.time_column, facts.unused_datetime),
        _leakage_caveat(facts.leakage),
        (
            "The interval is of the mean fold score. Folds share training rows, so "
            "their scores are not independent and the interval is likely narrower than "
            "the true uncertainty; treat it as optimistic, not exact."
        ),
    )
    return build_guidance(_summary_text(facts), caveats, _next_steps(facts, caveats))


def _summary_text(facts: GuidanceFacts) -> str:
    primary, plan = facts.primary, facts.plan
    folds = len(plan.folds)
    if primary.mean is None:
        return (
            f"{facts.model} was validated on {folds} {plan.strategy.value} folds, but "
            f"{primary.name} was unavailable in every fold; see the warnings."
        )
    text = (
        f"{facts.model} scored a mean {primary.name} of {primary.mean:.3f} over "
        f"{folds} {plan.strategy.value} folds"
    )
    if primary.std is not None and primary.interval is not None:
        text += (
            f" (std {primary.std:.3f}; 95% bootstrap interval of the mean "
            f"{primary.interval.low:.3f} to {primary.interval.high:.3f})"
        )
    text += "."
    if primary.baseline_mean is not None and primary.improvement is not None:
        gain = primary.improvement
        word = "better" if gain > 0 else ("worse" if gain < 0 else "no different")
        text += (
            f" The baseline {facts.baseline} scored {primary.baseline_mean:.3f}; the "
            f"model is {word}" + (f" by {abs(gain):.3f}." if gain else ".")
        )
    return text


def _leakage_caveat(leakage: LeakageReport) -> str | None:
    if not leakage.duplicate_rows_total and not leakage.target_leakage_signals:
        return None
    return (
        f"Leakage signals: {leakage.duplicate_rows_total} evaluation row(s) duplicated "
        f"in training, {len(leakage.target_leakage_signals)} column(s) flagged as "
        "possible target leakage. The scores may be optimistic."
    )


def _next_steps(facts: GuidanceFacts, caveats: Sequence[str | None]) -> tuple[str, ...]:
    steps: list[str] = []
    leakage = facts.leakage
    if leakage.duplicate_rows_total:
        steps.append(
            "Remove exact duplicate rows, or keep copies together with "
            "strategy='group', and run again."
        )
    if leakage.target_leakage_signals:
        columns = sorted({column for _, column in leakage.target_leakage_signals})
        steps.append(f"Check whether {columns} are known only after the target; drop them if so.")
    primary = facts.primary
    width = None if primary.interval is None else primary.interval.width
    if gap_within_interval_caveat(primary.name, primary.improvement, width):
        steps.append(
            "Do not choose this model on this evidence: try other models or more data, "
            "using the same strategy and random_state so the folds stay identical."
        )
    if imbalance_caveat(facts.minority_ratio, facts.minority_count) and not facts.class_weighted:
        steps.append(
            "The rarest class is under 10% of the rows: run again with "
            "class_weight='balanced' (or a cost per class) and compare recall and f1 "
            "with this run on the same folds."
        )
    if facts.neural_network:
        steps.append(
            "On tabular data, gradient-boosted trees usually match or beat a neural "
            "network (MLP): run cross_validate again with model='hist_gradient_boosting' "
            "and the same strategy, n_splits and random_state, and prefer the MLP only "
            "if it is better by more than the interval width."
        )
    steps.append(
        "Compare other models with the same strategy, n_splits and random_state; the "
        "fold fingerprints show whether two runs used identical folds."
    )
    steps.append(
        "Keep a final holdout untouched: cross-validation helps choose, the holdout "
        "gives the final estimate."
    )
    return tuple(steps)
