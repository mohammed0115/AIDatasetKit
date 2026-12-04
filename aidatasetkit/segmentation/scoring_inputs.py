"""Deterministic scoring inputs without an LLM (G12-05).

Turns raw numeric criteria into comparable 0-100 inputs with declared direction
and an explicit missing-value policy, then reuses
:func:`aidatasetkit.segmentation.deterministic_score` and
:func:`aidatasetkit.segmentation.percentile_ranks` (G6). No new scoring engine.

Why a preparation step: ``deterministic_score`` adds ``weight * value`` for raw
columns. Mixed units (years, counts, currency) then dominate by scale, and a
missing value would silently count as zero. Here every criterion is rescaled,
direction is explicit (``"higher"`` or ``"lower"`` is better) and missing values
are either refused or the row is excluded and reported -- never imputed.

A score is a deterministic ranking under stated weights. It is not a
probability of success and not a prediction.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from aidatasetkit.core.arguments import is_option
from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.segmentation.api import deterministic_score, percentile_ranks

__all__ = ["ScoringInputs", "prepare_scoring_inputs"]

Direction = Literal["higher", "lower"]
_METHODS = frozenset({"percentile", "minmax"})
_MISSING = frozenset({"refuse", "exclude"})
_SUFFIX = "__input"

_LIMITATIONS = (
    "Scores rank rows under the stated weights; they are not probabilities of success.",
    "Percentile inputs depend on the rows scored together; adding rows changes them.",
)


@dataclass(frozen=True, slots=True)
class ScoringInputs:
    """Rescaled criteria ready for weighting.

    ``frame`` is a copy of the input rows that were kept, with one
    ``<criterion>__input`` column per criterion in ``[0, 100]``.
    """

    frame: pd.DataFrame
    criteria: Mapping[str, Direction]
    method: str
    missing_policy: str
    excluded_rows: tuple[int, ...]
    limitations: tuple[str, ...] = field(default_factory=lambda: _LIMITATIONS)

    def input_column(self, criterion: str) -> str:
        if criterion not in self.criteria:
            raise ValidationError(f"{criterion!r} is not a prepared criterion.")
        return f"{criterion}{_SUFFIX}"

    def score(self, weights: Mapping[str, float], *, score_column: str = "score") -> pd.DataFrame:
        """Weighted sum of prepared inputs via G6 ``deterministic_score``.

        Weights must be finite and non-negative, name prepared criteria only,
        and sum to a positive value. They are normalised to sum to 1, so the
        score is also on the 0-100 scale.
        """
        if not weights:
            raise ValidationError("weights must be non-empty.")
        unknown = [key for key in weights if key not in self.criteria]
        if unknown:
            raise ValidationError(f"weights name unprepared criteria: {unknown}.")
        values = {key: float(value) for key, value in weights.items()}
        if any(not np.isfinite(v) or v < 0 for v in values.values()):
            raise ValidationError("weights must be finite and non-negative.")
        total = sum(values.values())
        if total <= 0:
            raise ValidationError("weights must sum to a positive value.")
        if score_column in self.frame.columns:
            raise ValidationError(f"score column {score_column!r} already exists.")
        normalised = {self.input_column(key): value / total for key, value in values.items()}
        return deterministic_score(self.frame, normalised, score_column=score_column)

    def summary(self) -> dict[str, Any]:
        return {
            "criteria": dict(self.criteria),
            "method": self.method,
            "missing_policy": self.missing_policy,
            "rows_scored": len(self.frame),
            "rows_excluded": len(self.excluded_rows),
            "limitations": list(self.limitations),
        }


def prepare_scoring_inputs(
    frame: pd.DataFrame,
    criteria: Mapping[str, Direction],
    *,
    method: str = "percentile",
    missing: str = "refuse",
) -> ScoringInputs:
    """Rescale each criterion to 0-100 with an explicit direction.

    ``method='percentile'`` uses G6 ``percentile_ranks`` (average ties);
    ``'minmax'`` maps the observed minimum to 0 and maximum to 100. A constant
    criterion cannot discriminate and is refused under ``'minmax'``.

    ``missing='refuse'`` raises on any missing value; ``'exclude'`` drops the
    row and records its position in ``excluded_rows``.
    """
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError("prepare_scoring_inputs requires a pandas DataFrame.")
    if not is_option(method, _METHODS, name="method"):
        raise ValidationError(f"method must be one of {sorted(_METHODS)}.")
    if not is_option(missing, _MISSING, name="missing"):
        raise ValidationError(f"missing must be one of {sorted(_MISSING)}.")
    if not criteria:
        raise ValidationError("criteria must be non-empty.")
    for column, direction in criteria.items():
        if column not in frame.columns:
            raise ValidationError(f"Criterion column {column!r} is not in the frame.")
        if direction not in ("higher", "lower"):
            raise ValidationError(f"Direction for {column!r} must be 'higher' or 'lower'.")
        series = frame[column]
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            raise ValidationError(f"Criterion {column!r} must be numeric; cast it explicitly.")
        if np.isinf(series.to_numpy(dtype="float64", na_value=np.nan)).any():
            raise ValidationError(f"Criterion {column!r} contains infinite values.")
        if f"{column}{_SUFFIX}" in frame.columns:
            raise ValidationError(f"Column {column}{_SUFFIX!r} already exists.")

    columns = list(criteria)
    missing_mask = frame[columns].isna().any(axis=1).to_numpy()
    if missing_mask.any() and missing == "refuse":
        raise ValidationError(
            f"{int(missing_mask.sum())} row(s) have missing criterion values; "
            "choose missing='exclude' or fill them explicitly."
        )
    excluded = tuple(int(i) for i in np.flatnonzero(missing_mask))
    kept = frame.loc[~missing_mask].copy()
    if kept.empty:
        raise ValidationError("No rows remain to score.")

    for column, direction in criteria.items():
        values = kept[column].to_numpy(dtype="float64")
        oriented = values if direction == "higher" else -values
        if method == "percentile":
            scaled = percentile_ranks(oriented)
        else:
            low, high = float(oriented.min()), float(oriented.max())
            if high == low:
                raise ValidationError(
                    f"Criterion {column!r} is constant across scored rows; it cannot rank them."
                )
            scaled = (oriented - low) / (high - low) * 100.0
        kept[f"{column}{_SUFFIX}"] = scaled

    return ScoringInputs(
        frame=kept,
        criteria=dict(criteria),
        method=method,
        missing_policy=missing,
        excluded_rows=excluded,
    )
