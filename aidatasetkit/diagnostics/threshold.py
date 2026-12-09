"""Choosing a decision threshold on validation rows, applying it once on a holdout (G2-CAL-03).

:func:`select_threshold` scores every distinct probability on the validation
rows as a candidate threshold -- the candidates and the true/false positive
rates are ``sklearn.metrics.roc_curve``'s -- prices each with the caller's cost
matrix, and keeps the cheapest. :func:`apply_threshold` takes that selection,
**not** a cost matrix to search with, and reports the decision on holdout rows
at the same threshold: nothing is re-tuned there, and a holdout made of the
validation rows that chose the threshold is refused.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.exceptions import DiagnosticsError, HeldOutRowsError
from aidatasetkit.diagnostics.scores import positive_scores
from aidatasetkit.diagnostics.types import (
    Confusion,
    CostMatrix,
    ThresholdEvaluation,
    ThresholdSelection,
)
from aidatasetkit.evidence.guidance import build_guidance
from aidatasetkit.training import (
    TrainingResult,
    overlap_caveat,
    require_held_out,
)
from aidatasetkit.training.rows import feature_row_hashes

__all__ = ["apply_threshold", "confusion_at", "select_threshold", "threshold_from_scores"]


def confusion_at(truth: np.ndarray, scores: np.ndarray, threshold: float) -> Confusion:
    """Counts of ``scores >= threshold`` against ``truth`` (``sklearn.metrics.confusion_matrix``)."""
    from sklearn.metrics import confusion_matrix

    predicted = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(np.asarray(truth), predicted, labels=[0, 1]).ravel()
    return Confusion(int(tp), int(fp), int(fn), int(tn))


def threshold_from_scores(
    y_true: Any, scores: Any, costs: CostMatrix | Mapping[str, float] | None = None
) -> tuple[float, Confusion, int, bool]:
    """The cheapest threshold on fixed scores.

    Returns:
        ``(threshold, confusion, candidates, predicts_no_positive)``. Ties go to
        the highest threshold (the fewest positive predictions).

    Raises:
        DiagnosticsError: If ``y_true`` is not 0/1 with both classes present.
    """
    from sklearn.metrics import roc_curve

    matrix = CostMatrix.coerce(costs)
    truth = np.asarray(y_true)
    values = np.asarray(scores, dtype="float64")
    if truth.ndim != 1 or len(truth) != len(values) or not np.isin(truth, (0, 1)).all():
        raise DiagnosticsError("y_true must be a 1-D array of 0/1 as long as scores.")
    positives = int(truth.sum())
    negatives = int(len(truth) - positives)
    if positives == 0 or negatives == 0:
        raise DiagnosticsError(
            "The validation rows hold one class only; a threshold cannot trade false "
            "positives against false negatives there."
        )
    fpr, tpr, thresholds = roc_curve(truth, values, pos_label=1, drop_intermediate=False)
    tp = np.rint(tpr * positives)
    fp = np.rint(fpr * negatives)
    cost = (
        matrix.true_positive * tp + matrix.false_positive * fp
        + matrix.false_negative * (positives - tp) + matrix.true_negative * (negatives - fp)
    )
    best = int(np.argmin(cost))
    chosen = float(thresholds[best])
    none_positive = not np.isfinite(chosen) or chosen > float(values.max())
    if none_positive:
        chosen = float(np.nextafter(float(values.max()), np.inf))
    return chosen, confusion_at(truth, values, chosen), int(len(thresholds)), none_positive


def select_threshold(
    result: TrainingResult,
    frame: pd.DataFrame,
    *,
    target: str,
    costs: CostMatrix | Mapping[str, float] | None = None,
) -> ThresholdSelection:
    """The probability threshold with the lowest total cost on validation rows.

    Args:
        result: A fitted binary classifier with probabilities (calibrated or not).
        frame: **Validation** rows with the target: not training rows, and not
            the holdout you will report on.
        target: The label column.
        costs: A :class:`~aidatasetkit.diagnostics.types.CostMatrix` or a mapping
            of its fields. Default: every error costs 1 (minimises errors).

    Returns:
        A :class:`~aidatasetkit.diagnostics.types.ThresholdSelection`.

    Raises:
        HeldOutRowsError: If every row of ``frame`` is a training row.
        DiagnosticsError: For a non-binary model, no probabilities, one class
            only on the rows, or an invalid cost matrix.
    """
    matrix = CostMatrix.coerce(costs)
    seen = require_held_out(result, frame, purpose="threshold selection")
    scored = positive_scores(result, frame, target=target, purpose="Threshold selection")
    chosen, confusion, candidates, none_positive = threshold_from_scores(
        scored.truth, scored.scores, matrix
    )
    total = matrix.total(confusion)
    rows = int(len(scored.truth))
    at_half = matrix.total(confusion_at(scored.truth, scored.scores, 0.5)) / rows
    columns = tuple(result.input_columns)
    hashes = feature_row_hashes(frame, columns) if columns and all(
        c in frame.columns for c in columns
    ) else None
    return ThresholdSelection(
        threshold=chosen,
        costs=matrix,
        bayes_threshold=matrix.bayes_threshold,
        model_name=result.model_name,
        plan_fingerprint=result.plan_fingerprint,
        positive_label=scored.positive_label,
        n_rows=rows,
        positives=int(scored.truth.sum()),
        confusion=confusion,
        total_cost=total,
        cost_per_row=total / rows,
        cost_at_half=at_half,
        candidates=candidates,
        predicts_no_positive=none_positive,
        rows_also_in_training=seen,
        guidance=_selection_guidance(result.model_name, scored.positive_label, chosen, matrix,
                                     total / rows, at_half, rows, int(scored.truth.sum()),
                                     none_positive, seen),
        validation_row_hashes=hashes,
    )


def _selection_guidance(
    model: str,
    positive: Any,
    threshold: float,
    costs: CostMatrix,
    per_row: float,
    at_half: float,
    rows: int,
    positives: int,
    none_positive: bool,
    seen: int | None,
) -> Any:
    summary = (
        f"Predict {positive!r} when {model}'s probability is at least {threshold:.4g}: on "
        f"{rows} validation rows that costs {per_row:.4g} per row, against {at_half:.4g} "
        f"at the default 0.5. With perfectly calibrated probabilities the best threshold "
        f"would be {costs.bayes_threshold:.4g}."
    )
    caveats = (
        "The threshold was chosen on these rows, so their cost is optimistic; the "
        "honest cost is the one apply_threshold reports on a separate holdout.",
        (
            "The cheapest choice was to predict no row as positive: with these costs "
            "the model's scores do not pay for any positive decision."
            if none_positive else None
        ),
        (
            f"Only {positives} positive row(s): the chosen threshold rests on few "
            "examples and can move a lot with new data."
            if positives < 30 else None
        ),
        overlap_caveat(seen, rows, purpose="threshold selection"),
    )
    steps = (
        "Apply it unchanged to a holdout the threshold never saw: "
        "apply_threshold(selection, result, holdout_frame, target=...).",
        "If the costs are uncertain, repeat with a few cost matrices and see how much "
        "the threshold moves.",
    )
    return build_guidance(summary, caveats, steps)


def apply_threshold(
    selection: ThresholdSelection,
    result: TrainingResult,
    frame: pd.DataFrame,
    *,
    target: str,
) -> ThresholdEvaluation:
    """The decision at ``selection.threshold`` on holdout rows -- applied, never re-tuned.

    Raises:
        DiagnosticsError: If ``result`` is not the model the threshold was chosen for.
        HeldOutRowsError: If every holdout row is a training row, or every holdout
            row is one of the validation rows that chose the threshold.
    """
    from sklearn.metrics import precision_score, recall_score

    if (selection.model_name, selection.plan_fingerprint) != (
        result.model_name, result.plan_fingerprint
    ):
        raise DiagnosticsError(
            f"The threshold was chosen for {selection.model_name!r} (plan "
            f"{selection.plan_fingerprint[:12]}), not for this {result.model_name!r}. "
            "A threshold belongs to the model whose scores chose it."
        )
    seen = require_held_out(result, frame, purpose="the holdout of a threshold")
    reused = _validation_overlap(selection, result, frame)
    if reused is not None and len(frame) and reused == len(frame):
        raise HeldOutRowsError(
            "Every holdout row is one of the validation rows that chose the threshold; "
            "its cost there is the optimistic one. Pass rows the selection never saw."
        )
    scored = positive_scores(result, frame, target=target, purpose="Applying a threshold")
    confusion = confusion_at(scored.truth, scored.scores, selection.threshold)
    predicted = (scored.scores >= selection.threshold).astype(int)
    total = selection.costs.total(confusion)
    rows = int(len(scored.truth))
    precision = float(precision_score(scored.truth, predicted, zero_division=0))
    recall = float(recall_score(scored.truth, predicted, zero_division=0))
    return ThresholdEvaluation(
        threshold=selection.threshold,
        costs=selection.costs,
        model_name=result.model_name,
        n_rows=rows,
        confusion=confusion,
        total_cost=total,
        cost_per_row=total / rows,
        validation_cost_per_row=selection.cost_per_row,
        precision=precision,
        recall=recall,
        rows_also_in_validation=reused,
        rows_also_in_training=seen,
        guidance=_evaluation_guidance(selection, total / rows, precision, recall, rows,
                                      reused, seen),
    )


def _validation_overlap(
    selection: ThresholdSelection, result: TrainingResult, frame: pd.DataFrame
) -> int | None:
    columns = tuple(result.input_columns)
    known = selection.validation_row_hashes
    if known is None or not columns or any(c not in frame.columns for c in columns):
        return None
    hashed = np.asarray(
        pd.util.hash_pandas_object(frame.loc[:, list(columns)], index=False), dtype="uint64"
    )
    return int(np.isin(hashed, known).sum())


def _evaluation_guidance(
    selection: ThresholdSelection,
    per_row: float,
    precision: float,
    recall: float,
    rows: int,
    reused: int | None,
    seen: int | None,
) -> Any:
    summary = (
        f"At the threshold {selection.threshold:.4g} chosen on validation rows, the "
        f"holdout ({rows} rows) costs {per_row:.4g} per row (validation: "
        f"{selection.cost_per_row:.4g}); precision {precision:.3f}, recall {recall:.3f}."
    )
    caveats = (
        (
            f"The holdout costs more per row than the validation rows did "
            f"({per_row:.4g} vs {selection.cost_per_row:.4g}); some of the validation "
            "result was luck of those rows."
            if per_row > selection.cost_per_row else None
        ),
        (
            f"{reused} holdout row(s) were also validation rows; on those the threshold "
            "is scored on rows that chose it."
            if reused else None
        ),
        overlap_caveat(seen, rows, purpose="the threshold holdout"),
    )
    steps = (
        "Report this holdout cost, not the validation cost. Do not change the threshold "
        "after seeing it: a new threshold needs new validation rows.",
    )
    return build_guidance(summary, caveats, steps)
