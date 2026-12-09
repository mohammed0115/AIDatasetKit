"""Plain-language guidance for searches, nested estimates and holdout scores.

Every sentence here is worded from numbers the engine already measured; this
module computes nothing beyond comparisons of those numbers. The shared block
and the generic caveats come from :mod:`aidatasetkit.evidence.guidance`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from aidatasetkit.evaluation import MetricDirection
from aidatasetkit.evidence.guidance import (
    MIN_ROWS_PER_FOLD,
    Guidance,
    build_guidance,
    gap_within_interval_caveat,
    high_variation_caveat,
    small_fold_caveat,
    temporal_caveat,
)
from aidatasetkit.optimization.space import Categorical, FloatRange, IntRange, SearchSpace
from aidatasetkit.optimization.types import (
    Method,
    ParameterStability,
    StopReason,
    TrialRecord,
)
from aidatasetkit.validation import MetricSummary

__all__ = [
    "EDGE_SHARE",
    "HoldoutFacts",
    "NestedFacts",
    "SearchFacts",
    "edge_hits",
    "holdout_guidance",
    "nested_guidance",
    "oriented",
    "search_guidance",
]

#: A continuous value within this share of a range's width from an end (on the
#: range's own scale, log or linear) counts as "at the edge".
EDGE_SHARE = 0.02

#: Fewer trials than this many per continuous dimension is called "few".
TRIALS_PER_CONTINUOUS_DIMENSION = 10


def oriented(direction: MetricDirection, value: float) -> float:
    """``value`` with its sign set so that larger is better."""
    return value if direction is MetricDirection.HIGHER_IS_BETTER else -value


def edge_hits(space: SearchSpace, params: dict[str, Any]) -> list[tuple[str, str, Any]]:
    """``(name, "lower"|"upper", value)`` for each best value at the end of its range.

    Integer ranges and numeric categorical lists of three or more values count
    exact ends; a :class:`FloatRange` counts values within :data:`EDGE_SHARE`
    of an end on its own scale.
    """
    hits: list[tuple[str, str, Any]] = []
    for name, dimension in space.dimensions.items():
        if name not in params or params[name] is None:
            continue
        value = params[name]
        side = _edge_side(dimension, value)
        if side is not None:
            hits.append((name, side, value))
    return hits


def _edge_side(dimension: Any, value: Any) -> str | None:
    if isinstance(dimension, IntRange):
        low, high = dimension.low, dimension.high
        if low == high:
            return None
        return "lower" if value == low else ("upper" if value == high else None)
    if isinstance(dimension, FloatRange):
        position = dimension.position(float(value))
        return "lower" if position <= EDGE_SHARE else (
            "upper" if position >= 1 - EDGE_SHARE else None
        )
    if isinstance(dimension, Categorical):
        numbers = [
            c for c in dimension.choices
            if isinstance(c, (int, float)) and not isinstance(c, bool)
        ]
        if len(numbers) < 3 or len(numbers) != len(dimension.choices):
            return None
        return "lower" if value == min(numbers) else (
            "upper" if value == max(numbers) else None
        )
    return None


@dataclass(frozen=True, slots=True)
class SearchFacts:
    """The measured facts a search's guidance is worded from."""

    model: str
    method: Method
    metric: str
    direction: MetricDirection
    space: SearchSpace
    trials: Sequence[TrialRecord]
    best: TrialRecord
    reference: TrialRecord | None
    baseline_model: str
    baseline_mean: float | None
    stop_reason: StopReason
    pareto_size: int
    smallest_fold: int | None = None
    time_column: str | None = None


def search_guidance(facts: SearchFacts) -> Guidance:
    """Summary, caveats and next steps for one hyper-parameter search."""
    hits = edge_hits(facts.space, facts.best.params)
    within_noise = _within_noise(facts)
    caveats = [
        *(_edge_caveat(facts.space, hit) for hit in hits),
        within_noise,
        _baseline_caveat(facts),
        _coverage_caveat(facts),
        _failed_caveat(facts.trials),
        _stop_caveat(facts.stop_reason),
        None if facts.smallest_fold is None else small_fold_caveat(facts.smallest_fold),
        temporal_caveat(facts.time_column),
        (
            "The best score is optimistic: the same folds that measured each "
            "configuration also chose the winner. For an honest estimate of the tuned "
            "model use nested_cross_validate, or select_then_evaluate with a holdout."
        ),
    ]
    steps = [
        *(
            f"Widen the range of {name!r} beyond its {side} end ({value!r}), if the "
            "parameter allows such values, and search again."
            for name, side, value in hits
        ),
        (
            "Keep the default parameters, or collect more data: the tuned gain is "
            "within the fold-to-fold noise." if within_noise else None
        ),
        (
            f"{facts.pareto_size} trials form the trade-off set (score, fit time, size); "
            "if a faster or smaller one scores within the noise of the best, prefer it."
            if facts.pareto_size > 1 else None
        ),
        "Estimate the tuned model with nested_cross_validate (no holdout) or "
        "select_then_evaluate (with a holdout) before reporting a score.",
    ]
    return build_guidance(_search_summary(facts), caveats, steps)


def _search_summary(facts: SearchFacts) -> str:
    ok = sum(1 for t in facts.trials if t.ok)
    best = facts.best
    text = (
        f"{facts.method.value} search over {len(facts.space)} parameter(s) of "
        f"{facts.model}: {len(facts.trials)} trial(s), {ok} scored, stopped because "
        f"{_STOP_WORDS[facts.stop_reason]}. Best mean {facts.metric} {best.mean:.4g}"
    )
    if best.std is not None:
        text += f" (fold std {best.std:.3g})"
    text += f" with {best.params}."
    reference = facts.reference
    if reference is not None and reference.ok and reference.mean is not None:
        text += f" The default parameters scored {reference.mean:.4g}."
    if facts.baseline_mean is not None:
        text += f" The baseline {facts.baseline_model} scored {facts.baseline_mean:.4g}."
    return text


_STOP_WORDS = {
    StopReason.EXHAUSTED: "every planned configuration was tried",
    StopReason.MAX_TRIALS: "the trial budget was reached",
    StopReason.MAX_SECONDS: "the time budget ran out",
    StopReason.CANCELLED: "it was cancelled",
}


def _edge_caveat(space: SearchSpace, hit: tuple[str, str, Any]) -> str:
    name, side, value = hit
    return (
        f"The best {name}={value!r} sits at the {side} end of its range "
        f"{space.dimensions[name].to_dict()}; unless that end is the parameter's own "
        "limit, the optimum may lie beyond it."
    )


def _within_noise(facts: SearchFacts) -> str | None:
    reference, best = facts.reference, facts.best
    if reference is None or not reference.ok or reference.mean is None or best.mean is None:
        return None
    spread = [s for s in (best.std, reference.std) if s is not None]
    if not spread:
        return None
    gain = oriented(facts.direction, best.mean) - oriented(facts.direction, reference.mean)
    noise = max(spread)
    if gain > noise:
        return None
    return (
        f"The tuned {facts.metric} beats the default parameters by {gain:.3g}, not more "
        f"than the fold-to-fold std ({noise:.3g}): the difference is within noise."
    )


def _baseline_caveat(facts: SearchFacts) -> str | None:
    best = facts.best
    if facts.baseline_mean is None or best.mean is None or best.std is None:
        return None
    gain = oriented(facts.direction, best.mean) - oriented(facts.direction, facts.baseline_mean)
    if gain > best.std:
        return None
    return (
        f"Even the best configuration beats the baseline {facts.baseline_model} by only "
        f"{gain:.3g}, not more than its fold std ({best.std:.3g}). Tuning has not shown "
        "that this model learns something useful."
    )


def _coverage_caveat(facts: SearchFacts) -> str | None:
    tried = len({tuple(sorted(map(str, t.params.items()))) for t in facts.trials})
    size = facts.space.size
    if size is not None and tried < size:
        return (
            f"Only {tried} of the {size} possible configurations were tried; the best "
            "may be among those left out."
        )
    continuous = sum(1 for d in facts.space.dimensions.values() if isinstance(d, FloatRange))
    wanted = TRIALS_PER_CONTINUOUS_DIMENSION * continuous
    if size is None and facts.method is not Method.GRID and tried < wanted:
        return (
            f"{tried} trial(s) for {continuous} continuous dimension(s) is few (a rule of "
            f"thumb is {TRIALS_PER_CONTINUOUS_DIMENSION} per dimension); a better "
            "configuration is likely to exist."
        )
    return None


def _failed_caveat(trials: Sequence[TrialRecord]) -> str | None:
    failed = [t for t in trials if not t.ok]
    if not failed:
        return None
    kind, count = Counter(t.error_type for t in failed).most_common(1)[0]
    return (
        f"{len(failed)} of {len(trials)} trial(s) failed (most often {kind}, {count} "
        "time(s)); see each trial's error. Those configurations were not compared."
    )


def _stop_caveat(stop: StopReason) -> str | None:
    if stop is StopReason.MAX_SECONDS:
        return "The time budget stopped the search early; more trials might find better."
    if stop is StopReason.CANCELLED:
        return "The search was cancelled; the result covers the trials that finished."
    return None


# --------------------------------------------------------------------------- #
# Nested cross-validation (G2-VAL-06)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class NestedFacts:
    """The measured facts a nested estimate's guidance is worded from."""

    model: str
    baseline_model: str
    summary: MetricSummary
    inner_best: Sequence[float | None]
    stability: Sequence[ParameterStability]
    smallest_outer_fold: int
    direction: MetricDirection
    inner_stops: Sequence[StopReason]
    inner_failed: int
    time_column: str | None = None


def nested_guidance(facts: NestedFacts) -> Guidance:
    """Summary, caveats and next steps for one nested cross-validation."""
    summary = facts.summary
    width = None if summary.interval is None else summary.interval.width
    unstable = [p for p in facts.stability if not p.stable]
    optimism = _optimism(facts)
    early = sum(1 for s in facts.inner_stops if s in (StopReason.MAX_SECONDS, StopReason.CANCELLED))
    caveats = [
        *(
            f"The inner searches chose {p.distinct} different values of {p.name!r} "
            f"across {len(p.chosen)} outer folds ({list(p.chosen)!r}); the best value "
            "depends on which rows were used, so treat any single tuned value as uncertain."
            for p in unstable
        ),
        optimism,
        small_fold_caveat(facts.smallest_outer_fold),
        high_variation_caveat(summary.name, summary.mean, summary.std),
        gap_within_interval_caveat(
            summary.name, summary.improvement, width, baseline_name=facts.baseline_model
        ),
        f"{early} inner search(es) stopped early on the time budget or a cancel." if early else None,
        (
            f"{facts.inner_failed} inner trial(s) failed; see each fold's search."
            if facts.inner_failed else None
        ),
        temporal_caveat(facts.time_column),
    ]
    steps = [
        "Report this nested mean as the expected score of the tuned model, not the "
        "inner best score.",
        (
            "Fix the unstable parameters at a sensible value, or narrow their ranges, "
            "and run again." if unstable else None
        ),
        "For the model to use: tune on all the data with the same space and budget "
        "(tune), or select_then_evaluate when a separate holdout exists.",
    ]
    return build_guidance(_nested_summary(facts), caveats, steps)


def _nested_summary(facts: NestedFacts) -> str:
    summary = facts.summary
    folds = len(facts.inner_best)
    if summary.mean is None:
        return f"Nested cross-validation of {facts.model} produced no outer score."
    text = (
        f"Nested cross-validation of {facts.model} over {folds} outer folds: mean "
        f"{summary.name} {summary.mean:.4g}"
    )
    if summary.std is not None and summary.interval is not None:
        text += (
            f" (std {summary.std:.3g}; 95% bootstrap interval {summary.interval.low:.4g} "
            f"to {summary.interval.high:.4g})"
        )
    text += (
        ". Each outer score comes from parameters chosen without that fold's test rows, "
        "so this estimates the whole procedure: search, then fit."
    )
    if summary.baseline_mean is not None:
        text += f" The baseline {facts.baseline_model} scored {summary.baseline_mean:.4g}."
    return text


def _optimism(facts: NestedFacts) -> str | None:
    inner = [v for v in facts.inner_best if v is not None]
    outer, std = facts.summary.mean, facts.summary.std
    if not inner or outer is None or std is None:
        return None
    mean_inner = sum(inner) / len(inner)
    gap = oriented(facts.direction, mean_inner) - oriented(facts.direction, outer)
    if gap <= std:
        return None
    return (
        f"The inner best scores (mean {mean_inner:.4g}) are better than the outer scores "
        f"({outer:.4g}) by {gap:.3g}, more than the outer std ({std:.3g}): selecting on "
        "the same folds is optimistic, which is exactly what this estimate corrects."
    )


# --------------------------------------------------------------------------- #
# Holdout after selection (G2-OPT-05)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class HoldoutFacts:
    """The measured facts a holdout evaluation's guidance is worded from."""

    model: str
    metric: str
    direction: MetricDirection
    params: dict[str, Any]
    development_rows: int
    holdout_rows: int
    holdout_score: float | None
    baseline_model: str
    baseline_score: float | None
    cv_estimate: float | None
    cv_std: float | None
    rows_shared: int | None


def holdout_guidance(facts: HoldoutFacts) -> Guidance:
    """Summary, caveats and next steps for a single holdout evaluation after a search."""
    caveats = [
        _holdout_size_caveat(facts.holdout_rows),
        (
            f"{facts.rows_shared} holdout row(s) are exact copies of development rows; "
            "the holdout score is optimistic by that much." if facts.rows_shared else None
        ),
        _holdout_gap_caveat(facts),
        _holdout_baseline_caveat(facts),
        "The holdout was used once, after the search. Tuning again because of this "
        "score would make the holdout part of development; a new score would need "
        "new data.",
    ]
    steps = [
        "Report the holdout score as the estimate for new data, with its caveats.",
        "If it disappoints, do not re-tune against it: collect new holdout rows or use "
        "nested_cross_validate on the development rows.",
    ]
    return build_guidance(_holdout_summary(facts), caveats, steps)


def _holdout_summary(facts: HoldoutFacts) -> str:
    text = (
        f"{facts.model} with {facts.params} was chosen by cross-validation on "
        f"{facts.development_rows} development rows only, refitted on all of them, and "
        f"scored once on {facts.holdout_rows} holdout rows: "
    )
    if facts.holdout_score is None:
        return text + f"{facts.metric} was unavailable on the holdout."
    text += f"{facts.metric} {facts.holdout_score:.4g}"
    if facts.cv_estimate is not None:
        text += f" (cross-validated estimate during the search {facts.cv_estimate:.4g})"
    text += "."
    if facts.baseline_score is not None:
        text += f" The baseline {facts.baseline_model} scored {facts.baseline_score:.4g}."
    return text


def _holdout_size_caveat(rows: int) -> str | None:
    if rows >= MIN_ROWS_PER_FOLD:
        return None
    return (
        f"The holdout has only {rows} rows (fewer than {MIN_ROWS_PER_FOLD}); one or two "
        "rows can move its score noticeably."
    )


def _holdout_gap_caveat(facts: HoldoutFacts) -> str | None:
    if facts.cv_estimate is None or facts.holdout_score is None or facts.cv_std is None:
        return None
    gap = oriented(facts.direction, facts.cv_estimate) - oriented(
        facts.direction, facts.holdout_score
    )
    if gap <= facts.cv_std:
        return None
    return (
        f"The holdout score is worse than the search's estimate by {gap:.3g}, more than "
        f"the fold std ({facts.cv_std:.3g}): the search's estimate was optimistic, or the "
        "holdout rows differ from the development rows."
    )


def _holdout_baseline_caveat(facts: HoldoutFacts) -> str | None:
    if facts.holdout_score is None or facts.baseline_score is None:
        return None
    gain = oriented(facts.direction, facts.holdout_score) - oriented(
        facts.direction, facts.baseline_score
    )
    if gain > 0:
        return None
    return (
        f"On the holdout the tuned model is not better than the baseline "
        f"{facts.baseline_model} ({facts.holdout_score:.4g} vs {facts.baseline_score:.4g})."
    )
