"""Row anomaly scores, flags and contributing columns (Gen II W13, D-150, D-151)."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.core.numeric_matrix import numeric_matrix
from aidatasetkit.core.types import QualityIssue, Severity, jsonable

__all__ = ["ANOMALY_METHODS", "AnomalyResult", "anomaly_finding", "detect_anomalies"]

ANOMALY_METHODS = ("isolation_forest", "autoencoder")

#: Robust z above which the autoencoder's "auto" threshold flags a row.
_AUTO_ROBUST_Z = 3.0


@dataclass(frozen=True, slots=True, eq=False)
class AnomalyResult:
    """Scores for every row, the flagged rows, and why.

    Attributes:
        method: ``"isolation_forest"`` or ``"autoencoder"``.
        scores: One score per row on the frame's index; higher is more unusual.
        threshold: Rows scoring above it are flagged.
        flagged: Index labels of the flagged rows, most unusual first.
        contributions: For each flagged row, ``(column, deviation)`` pairs, the
            largest first (``top_k`` of them).
        feature_names: The numeric columns scored.
        contamination: As requested (``"auto"`` or a share).
        fit_params: Parameters, seed, and the columns left out.
    """

    method: str
    scores: pd.Series
    threshold: float
    flagged: tuple[Any, ...]
    contributions: dict[Any, tuple[tuple[str, float], ...]]
    feature_names: tuple[str, ...]
    contamination: Any
    fit_params: dict[str, Any] = field(default_factory=dict)
    model: Any = None

    @property
    def flagged_count(self) -> int:
        """How many rows are flagged."""
        return len(self.flagged)

    @property
    def flagged_ratio(self) -> float:
        """Flagged rows as a share of all rows scored."""
        return self.flagged_count / max(1, int(self.scores.shape[0]))

    def flagged_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """The flagged rows of ``frame`` with their score, most unusual first."""
        rows = frame.loc[list(self.flagged)].copy()
        rows.insert(0, "anomaly_score", self.scores.loc[list(self.flagged)].to_numpy())
        rows.insert(1, "top_columns", [
            ", ".join(name for name, _ in self.contributions.get(i, ())) for i in self.flagged
        ])
        return rows

    def to_dict(self, *, limit: int = 50) -> dict[str, Any]:
        """A JSON-serialisable summary; at most ``limit`` flagged rows listed."""
        listed = self.flagged[:limit]
        return {
            "method": self.method,
            "row_count": int(self.scores.shape[0]),
            "flagged_count": self.flagged_count,
            "flagged_ratio": round(self.flagged_ratio, 6),
            "threshold": float(self.threshold),
            "contamination": jsonable(self.contamination),
            "feature_names": list(self.feature_names),
            "flagged": [
                {
                    "row": jsonable(row),
                    "score": float(self.scores.loc[row]),
                    "top_columns": [
                        {"column": name, "deviation": round(value, 6)}
                        for name, value in self.contributions.get(row, ())
                    ],
                }
                for row in listed
            ],
            "flagged_listed": len(listed),
            "fit_params": {str(k): jsonable(v) for k, v in self.fit_params.items()},
        }


def _check_contamination(contamination: Any) -> Any:
    """``"auto"``, or the share as a Python float (NumPy scalars accepted, Gate 8 N3a)."""
    if isinstance(contamination, str) and contamination == "auto":
        return contamination
    if (
        isinstance(contamination, (bool, np.bool_))
        or not isinstance(contamination, (int, float, np.integer, np.floating))
        or not (0.0 < float(contamination) <= 0.5)
    ):
        raise ValidationError(
            f"contamination must be 'auto' or a share in (0, 0.5], got {contamination!r}."
        )
    return float(contamination)


def detect_anomalies(
    frame: pd.DataFrame,
    method: str = "isolation_forest",
    contamination: Any = "auto",
    *,
    columns: Sequence[Hashable] | None = None,
    top_k: int = 3,
    random_state: int = 42,
    **params: Any,
) -> AnomalyResult:
    """Score every row and flag the unusual ones.

    Args:
        frame: Rows to score. Read, never modified. Numeric columns only.
        method: ``"isolation_forest"`` or ``"autoencoder"`` (extra ``deep``).
        contamination: ``"auto"`` or the share of rows to flag, in (0, 0.5].
        columns: Restrict to these numeric columns.
        top_k: Contributing columns reported per flagged row.
        random_state: Seed of the forest or of the network.
        **params: Passed to ``IsolationForest`` or ``TorchAutoencoder``.

    Returns:
        An :class:`AnomalyResult`.

    Raises:
        ValidationError: An unknown method, a bad contamination, or fewer than
            two usable numeric columns.
        MissingDependencyError: ``method="autoencoder"`` without PyTorch.
    """
    if method not in ANOMALY_METHODS:
        raise ValidationError(f"method must be one of {list(ANOMALY_METHODS)}, got {method!r}.")
    contamination = _check_contamination(contamination)
    prep, matrix, skipped = numeric_matrix(frame, columns, True)
    names = tuple(str(c) for c in prep.columns)
    if method == "isolation_forest":
        from sklearn.ensemble import IsolationForest

        options = {"n_estimators": 200, "random_state": random_state, **params}
        model = IsolationForest(contamination=contamination, **options).fit(matrix)
        scores = -np.asarray(model.score_samples(matrix), dtype="float64")
        threshold = float(-model.offset_)
        deviations = np.abs(matrix)
        fitted = {**options, "contamination": contamination}
    else:
        from aidatasetkit.deep.autoencoder import TorchAutoencoder

        model = TorchAutoencoder(random_state=random_state, **params).fit(matrix)
        deviations = model.reconstruction_errors(matrix)
        scores = deviations.mean(axis=1)
        if contamination == "auto":
            median = float(np.median(scores))
            spread = 1.4826 * float(np.median(np.abs(scores - median)))
            threshold = median + _AUTO_ROBUST_Z * max(spread, 1e-12)
        else:
            threshold = float(np.quantile(scores, 1.0 - float(contamination)))
        fitted = {**model.get_params(), "contamination": contamination,
                  "epochs": model.history_.epochs_run}
    flagged_positions = np.flatnonzero(scores > threshold)
    order = flagged_positions[np.argsort(-scores[flagged_positions], kind="stable")]
    index = list(frame.index)
    contributions: dict[Any, tuple[tuple[str, float], ...]] = {}
    for position in order:
        row = deviations[position]
        top = np.argsort(-row, kind="stable")[: max(0, int(top_k))]
        contributions[index[position]] = tuple((names[j], float(row[j])) for j in top)
    return AnomalyResult(
        method=method,
        scores=pd.Series(scores, index=frame.index, name="anomaly_score"),
        threshold=threshold,
        flagged=tuple(index[p] for p in order),
        contributions=contributions,
        feature_names=names,
        contamination=contamination,
        fit_params={**fitted, "random_state": random_state, "skipped_columns": skipped,
                    "non_finite_columns": list(prep.non_finite_columns)},
        model=model,
    )


def anomaly_finding(result: AnomalyResult) -> QualityIssue | None:
    """The ``possible_anomalous_rows`` finding (info, review), or ``None`` if none flagged."""
    if not result.flagged:
        return None
    columns: dict[str, int] = {}
    for pairs in result.contributions.values():
        for name, _ in pairs[:1]:
            columns[name] = columns.get(name, 0) + 1
    common = sorted(columns.items(), key=lambda item: (-item[1], item[0]))[:5]
    return QualityIssue(
        code="possible_anomalous_rows",
        severity=Severity.INFO,
        message=(
            f"{result.flagged_count} row(s) look unusual to {result.method} "
            f"({result.flagged_ratio:.1%} of {int(result.scores.shape[0])}). Unusual is "
            "not wrong: check whether they are errors, rare but real cases, or a "
            "different population."
        ),
        details={
            "method": result.method,
            "contamination": result.contamination,
            "threshold": result.threshold,
            "rows": [jsonable(r) for r in result.flagged[:20]],
            "most_common_top_column": dict(common),
        },
        recommendation=(
            "Review the listed rows (detect_anomalies(...).flagged_frame(frame)) before "
            "deciding; nothing was removed or changed."
        ),
        requires_review=True,
        affected_row_count=result.flagged_count,
        affected_row_ratio=round(result.flagged_ratio, 6),
    )
