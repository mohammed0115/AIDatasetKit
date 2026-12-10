"""Probability calibration: measure it on held-out rows, fix it on training rows (G2-CAL-01/02).

Measuring (:func:`calibration_report`, :func:`calibration_from_scores`):
``sklearn.calibration.calibration_curve`` draws the reliability curve and
``sklearn.metrics.brier_score_loss`` gives the Brier score. The expected
calibration error (ECE) has no scikit-learn function; it is the count-weighted
mean gap of the curve's bins, with the bins counted by the same rule
``calibration_curve`` uses (a recorded algorithm exception, D-098).

Fixing (:func:`calibrate_probabilities`): ``sklearn.calibration.CalibratedClassifierCV``
with ``method="sigmoid"`` (Platt) or ``"isotonic"``, cross-validated **inside the
training rows only** -- the model is fitted, then calibrated with stratified
folds of the same rows. The evaluation rows are not an argument, so they cannot
reach the calibrator.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.config import KitConfig
from aidatasetkit.core.exceptions import DiagnosticsError
from aidatasetkit.core.types import TaskType
from aidatasetkit.diagnostics.scores import positive_scores
from aidatasetkit.diagnostics.types import CalibratedModel, CalibrationBin, CalibrationReport
from aidatasetkit.evidence.guidance import build_guidance
from aidatasetkit.preprocessing import PreprocessingConfig
from aidatasetkit.profiling.task_detector import UNRESOLVED
from aidatasetkit.training import (
    ClassWeightSpec,
    ModelTrainer,
    TrainingResult,
    overlap_caveat,
    require_held_out,
)
from aidatasetkit.validation.external import resolve_model
from aidatasetkit.validation.runner import resolve_target_profile

__all__ = [
    "WELL_CALIBRATED_ECE",
    "ece_reading_threshold",
    "calibrate_probabilities",
    "calibration_from_scores",
    "calibration_report",
]

#: ECE at or below this is called well calibrated; above five times it, poorly.
#: A stated reading rule (two percentage points), not a statistical test.
WELL_CALIBRATED_ECE = 0.02

_METHODS = ("sigmoid", "isotonic")


def calibration_report(
    result: TrainingResult,
    frame: pd.DataFrame,
    *,
    target: str,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> CalibrationReport:
    """Reliability curve, Brier score and ECE of a binary classifier on held-out rows.

    Raises:
        HeldOutRowsError: If every row of ``frame`` is a training row.
        DiagnosticsError: For a non-binary or probability-less model, or bad bins.
    """
    seen = require_held_out(result, frame, purpose="a calibration curve")
    scored = positive_scores(result, frame, target=target, purpose="A calibration curve")
    return calibration_from_scores(
        scored.truth, scored.scores, n_bins=n_bins, strategy=strategy,
        model_name=result.model_name, positive_label=scored.positive_label,
        rows_also_in_training=seen,
    )


def calibration_from_scores(
    y_true: Any,
    y_prob: Any,
    *,
    n_bins: int = 10,
    strategy: str = "uniform",
    model_name: str = "scores",
    positive_label: Any = 1,
    rows_also_in_training: int | None = None,
) -> CalibrationReport:
    """The same report from arrays: ``y_true`` in {0, 1}, ``y_prob`` in [0, 1].

    Raises:
        DiagnosticsError: For mismatched or empty arrays, labels other than 0/1,
            probabilities outside [0, 1], fewer than 2 bins or an unknown strategy.
    """
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import brier_score_loss

    truth, prob = _arrays(y_true, y_prob)
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 2:
        raise DiagnosticsError(f"n_bins={n_bins!r}: need a whole number >= 2.")
    if strategy not in ("uniform", "quantile"):
        raise DiagnosticsError(f"strategy={strategy!r}: use 'uniform' or 'quantile'.")
    observed, predicted = calibration_curve(truth, prob, n_bins=n_bins, strategy=strategy)
    counts = _bin_counts(prob, n_bins, strategy)
    if len(counts) != len(observed):  # pragma: no cover - same rule as scikit-learn's
        raise DiagnosticsError("Internal: bin counts do not match the calibration curve.")
    gaps = np.abs(np.asarray(observed) - np.asarray(predicted))
    ece = float(np.sum(counts * gaps) / len(prob))
    prevalence = float(np.mean(truth))
    bins = tuple(
        CalibrationBin(float(p), float(o), int(c)) for p, o, c in zip(predicted, observed, counts)
    )
    brier = float(brier_score_loss(truth, prob))
    reference = prevalence * (1.0 - prevalence)
    skill = None if reference <= 0.0 else 1.0 - brier / reference
    well = ece_reading_threshold(prevalence)
    return CalibrationReport(
        model_name=model_name,
        positive_label=positive_label,
        n_rows=int(len(prob)),
        prevalence=prevalence,
        n_bins=n_bins,
        strategy=strategy,
        bins=bins,
        brier_score=brier,
        brier_reference=reference,
        expected_calibration_error=ece,
        max_calibration_error=float(np.max(gaps)) if len(gaps) else 0.0,
        rows_also_in_training=rows_also_in_training,
        guidance=_report_guidance(model_name, positive_label, bins, brier, reference, ece,
                                  len(prob), rows_also_in_training, prevalence),
        brier_skill_score=skill,
        well_calibrated_ece=well,
    )


def ece_reading_threshold(prevalence: float) -> float:
    """ECE called "well calibrated" for this prevalence (D-116).

    The fixed two-point rule (:data:`WELL_CALIBRATED_ECE`) is capped at a
    quarter of the rarer class's share: with 0.1% positives an average error of
    0.2 percentage points is larger than the whole positive rate.
    """
    rarer = min(prevalence, 1.0 - prevalence)
    return float(min(WELL_CALIBRATED_ECE, 0.25 * rarer)) if rarer > 0 else WELL_CALIBRATED_ECE


def _arrays(y_true: Any, y_prob: Any) -> tuple[np.ndarray, np.ndarray]:
    truth = np.asarray(y_true)
    prob = np.asarray(y_prob, dtype="float64")
    if truth.ndim != 1 or prob.ndim != 1 or len(truth) != len(prob) or not len(prob):
        raise DiagnosticsError("y_true and y_prob must be non-empty 1-D arrays of equal length.")
    if not np.isin(truth, (0, 1)).all():
        raise DiagnosticsError("y_true must hold 0 (negative) and 1 (positive) only.")
    if not np.all(np.isfinite(prob)) or prob.min() < 0.0 or prob.max() > 1.0:
        raise DiagnosticsError("y_prob must be probabilities in [0, 1].")
    return truth.astype(int), prob


def _bin_counts(prob: np.ndarray, n_bins: int, strategy: str) -> np.ndarray:
    """Rows per non-empty bin, by the binning rule of ``calibration_curve``."""
    if strategy == "quantile":
        edges = np.percentile(prob, np.linspace(0, 1, n_bins + 1) * 100)
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    ids = np.searchsorted(edges[1:-1], prob)
    counts = np.bincount(ids, minlength=len(edges))
    return counts[counts != 0]


def _report_guidance(
    model: str,
    positive: Any,
    bins: tuple[CalibrationBin, ...],
    brier: float,
    reference: float,
    ece: float,
    n_rows: int,
    seen: int | None,
    prevalence: float = 0.5,
) -> Any:
    well = ece_reading_threshold(prevalence)
    skill = None if reference <= 0.0 else 1.0 - brier / reference
    no_skill = skill is not None and skill <= 0.0
    if ece <= well:
        reading = "no better than the base rate" if no_skill else "well calibrated"
    else:
        reading = "somewhat miscalibrated" if ece <= 5 * well else "poorly calibrated"
        if no_skill:
            reading += ", and no better than the base rate"
    summary = (
        f"On {n_rows} held-out rows ({prevalence:.3g} positive), {model}'s probabilities "
        f"of {positive!r} are off by {ece:.3g} on average (ECE; {reading}; the reading "
        f"threshold here is {well:.3g}). Brier score {brier:.4g} against {reference:.4g} "
        "for always predicting the base rate (lower is better)"
        + (f": Brier skill score {skill:+.3g}." if skill is not None else ".")
    )
    if no_skill:
        summary += (
            " The probabilities are worse than (or equal to) always predicting the "
            "base rate, so they should not be read as rates."
        )
    sparse = [b for b in bins if b.count < 10]
    caveats = (
        (
            f"{len(sparse)} bin(s) hold fewer than 10 rows; their observed rates are "
            "noisy. Use fewer bins or strategy='quantile'."
            if sparse else None
        ),
        "ECE depends on the number and kind of bins; compare models with the same bins.",
        "Calibration says whether a 0.8 means 80%; it says nothing about how well the "
        "model separates the classes (read ROC-AUC for that).",
        overlap_caveat(seen, n_rows, purpose="the calibration curve"),
    )
    steps = (
        (
            "Calibrate with calibrate_probabilities(train_frame, ...) -- fitted on "
            "training rows only -- and check the report again on these rows."
            if ece > well or no_skill else
            "Probabilities can be read as rates; choose a decision threshold with "
            "select_threshold on validation rows."
        ),
    )
    return build_guidance(summary, caveats, steps)


def calibrate_probabilities(
    train_frame: pd.DataFrame,
    *,
    target: str,
    model: Any,
    method: str = "sigmoid",
    cv: int = 5,
    task: TaskType | str | None = None,
    positive_label: Any = UNRESOLVED,
    model_params: dict[str, Any] | None = None,
    class_weight: ClassWeightSpec | None = None,
    config: KitConfig | None = None,
    preprocessing_config: PreprocessingConfig | None = None,
) -> CalibratedModel:
    """Fit a classifier and calibrate its probabilities, using the training rows only.

    The preprocessor and the model are fitted on ``train_frame``; then
    ``CalibratedClassifierCV(clone(model), method=method, cv=StratifiedKFold(cv))``
    is fitted on the same rows, so each calibrator is fitted on a part of the
    training rows its model did not see. No other frame is an argument.

    Args:
        train_frame: Training rows only. Read, never modified.
        target, model, task, positive_label, model_params, config,
            preprocessing_config: As for ``cross_validate``.
        method: ``"sigmoid"`` (Platt scaling; fine for small data) or
            ``"isotonic"`` (more flexible; needs more rows).
        cv: Stratified folds inside the training rows (>= 2).
        class_weight: Only through an estimator's own ``class_weight``
            parameter (it travels with the clones); weighting by
            ``sample_weight`` is refused here.

    Returns:
        A :class:`~aidatasetkit.diagnostics.types.CalibratedModel`.

    Raises:
        DiagnosticsError: For a regression target, an unknown method, too few
            rows of a class for ``cv`` folds, or sample-weight class weighting.
    """
    from sklearn.base import clone
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.model_selection import StratifiedKFold

    if method not in _METHODS:
        raise DiagnosticsError(f"method={method!r}: use 'sigmoid' or 'isotonic'.")
    if isinstance(cv, bool) or not isinstance(cv, int) or cv < 2:
        raise DiagnosticsError(f"cv={cv!r}: need a whole number of folds >= 2.")
    settings = config if config is not None else KitConfig()
    profile = resolve_target_profile(train_frame, target, task, positive_label, settings)
    if profile.task_type is not TaskType.CLASSIFICATION:
        raise DiagnosticsError("Probability calibration needs a classification target.")
    smallest = min(profile.class_counts.values()) if profile.class_counts else 0
    if smallest < cv:
        raise DiagnosticsError(
            f"The rarest class has {smallest} training row(s), fewer than cv={cv} folds; "
            "use fewer folds or more data."
        )
    resolved = resolve_model(model, profile)
    trainer = ModelTrainer(
        config=settings, preprocessing_config=preprocessing_config, registry=resolved.registry
    )
    plain = trainer.train(
        train_frame, target=target, model=resolved.name, target_profile=profile,
        model_params=model_params, class_weight=class_weight,
    )
    if plain.class_weighting is not None and plain.class_weighting.mechanism == "sample_weight":
        raise DiagnosticsError(
            f"{plain.model_name!r} was weighted through sample_weight, which the "
            "calibration clones would not receive. Calibrate it unweighted, or use a "
            "model with a class_weight parameter."
        )
    features = train_frame.drop(columns=[target])
    matrix = plain.preprocessor.transform(features)
    y = plain.target_encoding.transform(train_frame[target])
    folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=int(settings.random_state))
    calibrator = CalibratedClassifierCV(clone(plain.estimator), method=method, cv=folds)
    calibrator.fit(matrix, y)
    calibrated = dataclasses.replace(
        plain, estimator=calibrator, supports_predict_proba=True,
        model_parameters={**plain.model_parameters, "calibration_method": method,
                          "calibration_cv": cv},
    )
    encoding = plain.target_encoding.encoding
    code = 1 if encoding.positive_label_encoded is None else int(encoding.positive_label_encoded)
    return CalibratedModel(
        model_name=plain.model_name,
        method=method,
        cv=cv,
        train_rows=int(len(train_frame)),
        positive_label=encoding.inverse[code] if len(encoding.classes) == 2 else None,
        guidance=_calibrated_guidance(plain.model_name, method, cv, len(train_frame)),
        training=calibrated,
        uncalibrated=plain,
    )


def _calibrated_guidance(model: str, method: str, cv: int, rows: int) -> Any:
    return build_guidance(
        f"{model} was fitted on {rows} training rows and its probabilities calibrated "
        f"with {method} over {cv} stratified folds of those same rows; no other row "
        "was used.",
        (
            (
                "Isotonic calibration can overfit with few rows (a common rule: under "
                "about 1000); sigmoid is safer there."
                if method == "isotonic" and rows < 1000 else None
            ),
            "The preprocessor was fitted once on all training rows; only the model and "
            "the calibrator were refitted per fold.",
            "Calibration changes probabilities, not the ranking of rows much; accuracy "
            "and ROC-AUC move little.",
        ),
        (
            "Check it: calibration_report(calibrated.training, validation_frame, ...) "
            "and the same for calibrated.uncalibrated.",
            "Choose a decision threshold on validation rows with select_threshold.",
        ),
    )
