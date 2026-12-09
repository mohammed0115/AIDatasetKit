"""Prediction drift: did the model's outputs move between reference and current rows? (G2-MON-02)

The model predicts both frames with the library's own inference path
(:func:`aidatasetkit.prediction.predict_frame`: the fitted preprocessor and
estimator are applied, never refitted). The outputs are then compared exactly
like input columns (:mod:`.drift`): predicted labels as a categorical column,
a binary classifier's positive-class probability and a regressor's predicted
value as numeric columns, with Benjamini-Hochberg adjusted p-values.

Prediction drift needs no labels, so it is the earliest warning; it does not
say whether the model got worse (that needs labels: :func:`check_performance`).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from aidatasetkit.core.exceptions import MonitoringError
from aidatasetkit.core.types import TaskType
from aidatasetkit.evidence.guidance import build_guidance
from aidatasetkit.monitoring.drift import DEFAULT_MAX_CATEGORIES, compare_columns
from aidatasetkit.monitoring.measures import DEFAULT_BINS
from aidatasetkit.monitoring.models import fitted_training, positive_code
from aidatasetkit.monitoring.types import FeatureDrift, PredictionDrift
from aidatasetkit.prediction import predict_frame

__all__ = ["prediction_drift"]


def prediction_drift(
    model: Any,
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    bins: int = DEFAULT_BINS,
    thresholds: Mapping[str, float] | None = None,
) -> PredictionDrift:
    """Compare a model's outputs on reference rows with its outputs on current rows.

    Args:
        model: A fitted ``TrainingResult``, ``CalibratedModel`` or ``LoadedModel``.
            Used to predict; never refitted.
        reference: Rows whose outputs are the baseline (for example the
            validation or holdout rows). A target column, if present, is ignored.
        current: Recent rows. Read, never modified.
        bins: Quantile bins for numeric outputs.
        thresholds: Overrides of :data:`~aidatasetkit.monitoring.THRESHOLDS` by name.

    Returns:
        A :class:`~aidatasetkit.monitoring.PredictionDrift`.

    Raises:
        MonitoringError: For an empty frame or a model this library did not fit.
    """
    training = fitted_training(model)
    for name, frame in (("reference", reference), ("current", current)):
        if not isinstance(frame, pd.DataFrame) or not len(frame):
            raise MonitoringError(f"The {name} frame has no rows to predict.")
    ref_outputs = _outputs(training, reference)
    cur_outputs = _outputs(training, current)
    outputs = compare_columns(
        ref_outputs, cur_outputs, list(ref_outputs.columns), bins=bins,
        max_categories=max(DEFAULT_MAX_CATEGORIES, ref_outputs.shape[0]),
        thresholds=thresholds,
    )
    return PredictionDrift(
        model_name=training.model_name,
        task_type=training.task_type.value,
        reference_rows=int(len(reference)),
        current_rows=int(len(current)),
        outputs=outputs,
        guidance=_guidance(training.model_name, outputs),
    )


def _outputs(training: Any, frame: pd.DataFrame) -> pd.DataFrame:
    if training.task_type is TaskType.REGRESSION:
        result = predict_frame(training, frame)
        return pd.DataFrame({"predicted_value": pd.to_numeric(result.predictions)})
    encoding = training.target_encoding.encoding
    binary = len(encoding.classes) == 2 and training.supports_predict_proba
    result = predict_frame(training, frame, with_probabilities=binary)
    outputs = pd.DataFrame({"predicted_label": pd.Series(result.predictions, dtype=object)})
    if binary and result.probabilities is not None:
        label = encoding.inverse[positive_code(training)]
        outputs[f"probability_{label}"] = result.probabilities[label].to_numpy(dtype="float64")
    return outputs


def _guidance(model_name: str, outputs: tuple[FeatureDrift, ...]) -> Any:
    moved = [o.name for o in outputs if o.drifted]
    if moved:
        summary = (
            f"{model_name}'s outputs moved between the reference and current rows: "
            f"{moved} (levels {[o.level for o in outputs if o.drifted]})."
        )
    else:
        summary = (
            f"No material shift in {model_name}'s outputs between the reference and "
            "current rows."
        )
    return build_guidance(
        summary,
        [
            "Prediction drift says the model now answers differently on average; it does "
            "not say whether the answers are worse. That needs labels.",
            "A real change in the population (a new season, a new customer mix) also "
            "moves predictions; that is not an error of the model.",
            *(f"{o.name}: {o.reason}." for o in outputs if o.reason),
        ],
        [
            "Collect labels for a sample of current rows and run check_performance."
            if moved else "Keep comparing outputs on each new batch.",
            "Run detect_drift on the inputs to see which columns moved.",
        ],
    )
