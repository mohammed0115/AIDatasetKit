"""Plain-language guidance attached to every Generation II result (G2-GUI-01).

A number alone does not tell a non-expert what to do with it. Every Gen II
result therefore carries one small block next to its raw values:

* ``summary``: what the number means, in one or two sentences with the numbers
  in them;
* ``caveats``: the assumptions and risks that apply to *this* result;
* ``next_steps``: what to do now.

What this module does: hold that block (:class:`Guidance`) and provide small
builder functions, each of which returns one caveat sentence when its condition
is met and ``None`` otherwise, so an engine composes guidance from facts it has
already measured.

What it does not do: compute any statistic, read any data, or decide anything.
The engines pass in numbers they measured; this module only words them. It
imports nothing from the rest of the library, which is what lets any engine use
it without a dependency cycle.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

__all__ = [
    "Guidance",
    "HIGH_VARIATION_RATIO",
    "MIN_ROWS_PER_FOLD",
    "MINORITY_CLASS_RATIO",
    "build_guidance",
    "gap_within_interval_caveat",
    "high_variation_caveat",
    "imbalance_caveat",
    "small_fold_caveat",
    "temporal_caveat",
]

#: Below this many evaluation rows a single fold's score moves a lot when one
#: or two rows change. 30 is the usual rule of thumb for a sample mean to be
#: roughly stable; it is a prompt to look, not a statistical threshold.
MIN_ROWS_PER_FOLD = 30

#: Fold-to-fold standard deviation above this fraction of the mean is called
#: high: the folds disagree by more than a tenth of the score itself.
HIGH_VARIATION_RATIO = 0.10

#: A class making up less than this share of the rows is called a minority
#: class. Accuracy and an unstratified split both mislead below it.
MINORITY_CLASS_RATIO = 0.10


@dataclass(frozen=True, slots=True)
class Guidance:
    """What a result means, what to watch for, and what to do next.

    Attributes:
        summary: One or two plain sentences, with the measured numbers.
        caveats: Risks and assumptions that apply to this result. Empty when
            none of the known risky cases was detected -- which is not a
            guarantee that the result is sound.
        next_steps: Concrete actions, most important first.
    """

    summary: str
    caveats: tuple[str, ...] = ()
    next_steps: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe mapping of the block."""
        return {
            "summary": self.summary,
            "caveats": list(self.caveats),
            "next_steps": list(self.next_steps),
        }


def build_guidance(
    summary: str,
    caveats: Iterable[str | None] = (),
    next_steps: Iterable[str | None] = (),
) -> Guidance:
    """Assemble a :class:`Guidance`, dropping caveats and steps that did not fire.

    Duplicates are removed while keeping first-seen order, so two builders that
    word the same risk identically do not repeat it to the reader.
    """
    return Guidance(
        summary=summary,
        caveats=tuple(dict.fromkeys(text for text in caveats if text)),
        next_steps=tuple(dict.fromkeys(text for text in next_steps if text)),
    )


def small_fold_caveat(
    smallest_fold_rows: int, *, threshold: int = MIN_ROWS_PER_FOLD
) -> str | None:
    """Fires when the smallest evaluation fold holds fewer than ``threshold`` rows."""
    if smallest_fold_rows >= threshold:
        return None
    return (
        f"The smallest evaluation fold has only {smallest_fold_rows} rows (fewer "
        f"than {threshold}). One or two rows can move a fold's score noticeably; "
        "use fewer folds or repeated folds, or collect more data."
    )


def high_variation_caveat(
    metric: str,
    mean: float | None,
    std: float | None,
    *,
    ratio: float = HIGH_VARIATION_RATIO,
) -> str | None:
    """Fires when the fold-to-fold std exceeds ``ratio`` of the mean's size.

    A mean of zero has no relative size, so any positive spread fires there.
    """
    if mean is None or std is None:
        return None
    scale = abs(mean)
    if (scale == 0.0 and std > 0.0) or (scale > 0.0 and std / scale > ratio):
        return (
            f"The {metric} scores vary a lot between folds (std {std:.3g} around "
            f"a mean of {mean:.3g}, more than {ratio:.0%} of the mean). The mean "
            "alone hides this; look at the per-fold scores before trusting it."
        )
    return None


def gap_within_interval_caveat(
    metric: str,
    improvement: float | None,
    interval_width: float | None,
    *,
    baseline_name: str = "the baseline",
) -> str | None:
    """Fires when the gain over the baseline is not larger than the CI width.

    ``improvement`` is oriented so that a positive value means the model is
    better than the baseline, whatever the metric's direction.
    """
    if improvement is None or interval_width is None:
        return None
    if improvement > interval_width:
        return None
    return (
        f"The model's {metric} is better than {baseline_name} by {improvement:.3g}, "
        f"which is not larger than the width of the 95% interval ({interval_width:.3g}). "
        "The difference may be noise; do not treat the model as better than "
        "the baseline yet."
    )


def imbalance_caveat(
    minority_ratio: float | None,
    minority_count: int | None = None,
    *,
    threshold: float = MINORITY_CLASS_RATIO,
) -> str | None:
    """Fires when the rarest class is below ``threshold`` of the rows."""
    if minority_ratio is None or minority_ratio >= threshold:
        return None
    count = "" if minority_count is None else f" ({minority_count} rows)"
    return (
        f"The rarest class is {minority_ratio:.1%} of the rows{count}, below "
        f"{threshold:.0%}. Accuracy rewards ignoring it; read f1, precision and "
        "recall, and keep the folds stratified."
    )


def temporal_caveat(
    time_column: str | None, unused_datetime_columns: Iterable[str] = ()
) -> str | None:
    """Fires for temporal data: a time column in use, or datetime columns ignored."""
    unused = sorted(str(name) for name in unused_datetime_columns)
    if time_column is not None:
        return (
            f"Folds follow time order on {time_column!r}: each fold trains on the "
            "past and is scored on the period right after it. Early folds learn "
            "from less data, and a change in behaviour after the last period is "
            "not covered by any fold."
        )
    if unused:
        return (
            f"The frame has datetime column(s) {unused} that were not used to "
            "order the folds. If the rows are a sequence in time, shuffled folds "
            "let the model learn from the future; pass time_column= to validate "
            "forward in time instead."
        )
    return None
