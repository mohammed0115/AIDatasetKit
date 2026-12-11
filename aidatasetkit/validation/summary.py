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
from dataclasses import dataclass, field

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
    folds: Sequence[FoldOutcome],
    leakage: LeakageReport,
    plan: SplitPlan,
    stratifiable: bool,
    requested: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Machine-readable-ish warnings: unavailable metrics, duplicates, leakage.

    Only metrics in ``requested`` (when given) are warned about: a metric the
    caller did not ask for is not a problem with the run (09-Q4).
    """
    warnings: list[str] = []
    reasons: dict[str, list[str]] = {}
    for fold in folds:
        for metric, reason in fold.unavailable.items():
            if requested is not None and metric not in requested:
                continue
            reasons.setdefault(metric, []).append(reason)
    for metric, found in sorted(reasons.items()):
        warnings.append(
            f"{metric} was unavailable in {len(found)} of {len(folds)} folds: {found[0]}"
        )
    if leakage.duplicate_rows_total:
        warnings.append(
            f"{leakage.duplicate_rows_total} evaluation row(s) across all folds have an "
            "exact copy (same features and target) in their training fold"
            + (
                "; equal rows are about as common as chance predicts for these "
                "columns, so they are probably distinct records with equal values."
                if leakage.duplicates_expected else
                "; those scores are optimistic."
            )
        )
    for column in leakage.deterministic_columns:
        warnings.append(
            f"Target leakage: column {column!r} determines the target (error-level "
            "finding); the scores measure the leak."
        )
    for code, column in leakage.target_leakage_signals:
        if column in leakage.deterministic_columns:
            continue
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
    minority_to_majority: float | None = None
    imbalance_threshold: float | None = None
    held_back: dict[str, str] = field(default_factory=dict)
    converted: tuple[str, ...] = ()
    input_count: int = 0
    validation_notes: tuple[str, ...] = ()


#: Below this share of the rows the rarest class is called extremely rare: class
#: weighting at the default threshold then trades most precision away (02-F3).
EXTREME_MINORITY_SHARE = 0.01

#: Most held-back columns named in one caveat.
_HELD_BACK_LISTED = 12


def cross_validation_guidance(facts: GuidanceFacts) -> Guidance:
    """Summary, caveats and next steps for one cross-validation run."""
    primary, plan = facts.primary, facts.plan
    interval = primary.interval
    width = None if interval is None else interval.width
    caveats = (
        _deterministic_caveat(facts.leakage),
        _held_back_caveat(facts),
        *facts.validation_notes,
        small_fold_caveat(facts.smallest_fold),
        high_variation_caveat(primary.name, primary.mean, primary.std),
        gap_within_interval_caveat(
            primary.name, primary.improvement, width, baseline_name=facts.baseline
        ),
        _imbalance(facts),
        temporal_caveat(plan.time_column, facts.unused_datetime),
        _leakage_caveat(facts.leakage),
        (
            "The interval is of the mean fold score. Folds share training rows, so "
            "their scores are not independent and the interval is likely narrower than "
            "the true uncertainty; treat it as optimistic, not exact."
        ),
    )
    return build_guidance(_summary_text(facts), caveats, _next_steps(facts, caveats))


def _imbalance(facts: GuidanceFacts) -> str | None:
    return imbalance_caveat(
        facts.minority_ratio, facts.minority_count,
        minority_to_majority=facts.minority_to_majority,
        ratio_threshold=facts.imbalance_threshold,
    )


def _deterministic_caveat(leakage: LeakageReport) -> str | None:
    """First caveat when a column determines the target (D-114)."""
    if not leakage.deterministic_columns:
        return None
    return (
        f"Column(s) {list(leakage.deterministic_columns)} determine the target "
        "(an error-level leakage finding: an exact copy, a deterministic mapping or a "
        "product/ratio of inputs). The scores measure that leak, not the model; do "
        "not report them."
    )


def _held_back_caveat(facts: GuidanceFacts) -> str | None:
    """Every input the model did not see, with the reason (D-112)."""
    held = facts.held_back
    parts: list[str] = []
    if held:
        named = ", ".join(
            f"{column!r} ({reason})" for column, reason in list(held.items())[:_HELD_BACK_LISTED]
        )
        more = len(held) - _HELD_BACK_LISTED
        parts.append(
            f"{len(held)} of {facts.input_count} input column(s) were not used by the "
            f"model: {named}" + (f" and {more} more (see held_back_features)" if more > 0 else "")
            + "."
        )
    if facts.converted:
        parts.append(
            f"Text column(s) {list(facts.converted)} were converted to numbers because "
            "nearly every value parses; the values that do not parse became missing."
        )
    return " ".join(parts) or None


def _summary_text(facts: GuidanceFacts) -> str:
    text = _score_text(facts)
    if facts.leakage.deterministic_columns:
        text = (
            f"Target leakage: {list(facts.leakage.deterministic_columns)} determine the "
            "target, so this score is not an estimate of the model. " + text
        )
    held = len(facts.held_back)
    if facts.input_count and held * 2 >= facts.input_count:
        text += (
            f" Only {facts.input_count - held} of {facts.input_count} input columns were "
            "used; the rest were held back (see the caveats)."
        )
    return text


def _score_text(facts: GuidanceFacts) -> str:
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


def _duplicate_sentence(leakage: LeakageReport) -> str | None:
    if not leakage.duplicate_rows_total:
        return None
    observed, expected = leakage.duplicate_rows_observed, leakage.duplicate_rows_expected_by_chance
    counts = (
        f" ({observed} of {leakage.duplicate_rows_sampled} rows repeat another row; "
        f"about {expected} would by chance if the columns were independent)"
        if expected is not None else ""
    )
    if leakage.duplicates_expected:
        return (
            f"{leakage.duplicate_rows_total} evaluation row(s) equal a training row"
            f"{counts}. With these few, low-cardinality columns, equal rows are expected "
            "for different records, so they are probably not copies and do not by "
            "themselves make the scores optimistic."
        )
    return (
        f"{leakage.duplicate_rows_total} evaluation row(s) are exact copies of a "
        f"training row{counts}: far more than chance, so they look like real copies "
        "and the scores may be optimistic."
    )


def _leakage_caveat(leakage: LeakageReport) -> str | None:
    duplicate = _duplicate_sentence(leakage)
    flagged = [c for _, c in leakage.target_leakage_signals
               if c not in leakage.deterministic_columns]
    leak = (
        f"{len(set(flagged))} column(s) flagged as possible target leakage "
        f"({sorted(set(flagged))}); the scores may be optimistic."
        if flagged else None
    )
    text = " ".join(part for part in (duplicate, leak) if part)
    return text or None


def _next_steps(facts: GuidanceFacts, caveats: Sequence[str | None]) -> tuple[str, ...]:
    steps: list[str] = []
    leakage = facts.leakage
    if leakage.deterministic_columns:
        steps.append(
            f"Drop {list(leakage.deterministic_columns)} (they determine the target) "
            "and run again; only that score estimates the model."
        )
    if leakage.duplicate_rows_total and leakage.duplicates_expected:
        steps.append(
            "Do not delete the equal rows: they look like different records with "
            "equal values. If several rows are the same entity, pass its identifier "
            "as group_column."
        )
    elif leakage.duplicate_rows_total:
        steps.append(
            "Run again on frame.drop_duplicates() (or keep copies together with "
            "strategy='group' on a record id) and compare: the gap between the two "
            "scores is what the copies were worth."
        )
    flagged = sorted({column for _, column in leakage.target_leakage_signals}
                     - set(leakage.deterministic_columns))
    if flagged:
        steps.append(f"Check whether {flagged} are known only after the target; drop them if so.")
    steps.extend(_held_back_steps(facts.held_back))
    primary = facts.primary
    width = None if primary.interval is None else primary.interval.width
    if gap_within_interval_caveat(primary.name, primary.improvement, width):
        steps.append(
            "Do not choose this model on this evidence: try other models or more data, "
            "using the same strategy and random_state so the folds stay identical."
        )
    if _imbalance(facts) and not facts.class_weighted:
        steps.append(_imbalance_step(facts))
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


def _imbalance_step(facts: GuidanceFacts) -> str:
    """Advice for a rare class (D-116): thresholds before weights when it is very rare."""
    share = facts.minority_ratio if facts.minority_ratio is not None else 0.0
    if share < EXTREME_MINORITY_SHARE:
        return (
            f"The rarest class is {share:.2%} of the rows. Tune the decision threshold "
            "first (select_threshold on validation rows, with your costs): "
            "class_weight='balanced' at the default 0.5 threshold usually buys recall "
            "with most of the precision at this rarity, and it distorts the "
            "probabilities. If you try it, compare precision as well as recall."
        )
    return (
        "The rarest class is rare: tune the decision threshold first "
        "(select_threshold on validation rows, with your costs). "
        "class_weight='balanced' (or a cost per class) trades precision for recall "
        "at the default threshold and shifts the probabilities; if you compare it on "
        "the same folds, read precision as well as recall and f1."
    )


def _held_back_steps(held: dict[str, str]) -> list[str]:
    steps: list[str] = []
    high = [c for c, r in held.items() if r == "high_cardinality"]
    text = [c for c, r in held.items() if r == "possible_numeric_stored_as_text"]
    if high:
        steps.append(
            f"{high} were held back as many-levelled categories. To use them, pass "
            "preprocessing_config=PreprocessingConfig(high_cardinality_policy="
            "'top_levels') (one-hot of the most frequent levels, the rest pooled; "
            "fitted on training rows only) or 'onehot' (every level), and compare."
        )
    if text:
        steps.append(
            f"{text} are text that partly parses as numbers. Clean them (ranges, units, "
            "footnote marks), or pass PreprocessingConfig(numeric_text_policy='convert') "
            "to parse them and let the rest become missing."
        )
    return steps