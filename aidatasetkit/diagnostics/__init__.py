"""Diagnostics of a fitted model on held-out rows: calibration, thresholds, subgroups.

Generation II engine E10 extension (layer L05, numbered with validation in the
import-boundary test). A guide over ``sklearn.calibration`` and
``sklearn.metrics``, not a replacement.

What it does:

* the reliability curve (``calibration_curve``), Brier score
  (``brier_score_loss``) and expected calibration error of a binary
  classifier on **held-out rows** (:func:`calibration_report`, or
  :func:`calibration_from_scores` for arrays) -- G2-CAL-01;
* probability calibration with ``CalibratedClassifierCV`` (sigmoid or isotonic)
  fitted with stratified folds of the **training rows only**
  (:func:`calibrate_probabilities`) -- G2-CAL-02;
* a decision threshold chosen with a cost matrix on **validation rows**
  (:func:`select_threshold`, candidates from ``roc_curve``) and applied,
  never re-tuned, on a holdout (:func:`apply_threshold`) -- G2-CAL-03;
* metrics per value of a column the caller names, with counts that sum to the
  overall (:func:`evaluate_subgroups`) -- G2-EVA-01;
* every result carries a guidance block.

What it does not do:

* compute a curve, a score, a calibration map or a metric itself (the ECE's
  count-weighted mean is the one arithmetic step; D-098);
* read training rows as held-out rows (refused when every row is one);
* infer a group, a sensitive attribute or a cause.

Nothing below the facade may import this package, and ``validation``,
``optimization`` and ``explain`` must not import it (architecture test).
"""

from aidatasetkit.diagnostics.calibration import (
    WELL_CALIBRATED_ECE,
    calibrate_probabilities,
    calibration_from_scores,
    calibration_report,
)
from aidatasetkit.diagnostics.subgroup import MISSING_GROUP, evaluate_subgroups
from aidatasetkit.diagnostics.threshold import (
    apply_threshold,
    select_threshold,
    threshold_from_scores,
)
from aidatasetkit.diagnostics.types import (
    CALIBRATED_MODEL_SCHEMA,
    CALIBRATION_SCHEMA,
    SUBGROUP_SCHEMA,
    THRESHOLD_EVALUATION_SCHEMA,
    THRESHOLD_SELECTION_SCHEMA,
    CalibratedModel,
    CalibrationBin,
    CalibrationReport,
    Confusion,
    CostMatrix,
    SubgroupEvaluation,
    SubgroupMetrics,
    ThresholdEvaluation,
    ThresholdSelection,
)

__all__ = [
    "CALIBRATED_MODEL_SCHEMA",
    "CALIBRATION_SCHEMA",
    "MISSING_GROUP",
    "SUBGROUP_SCHEMA",
    "THRESHOLD_EVALUATION_SCHEMA",
    "THRESHOLD_SELECTION_SCHEMA",
    "WELL_CALIBRATED_ECE",
    "CalibratedModel",
    "CalibrationBin",
    "CalibrationReport",
    "Confusion",
    "CostMatrix",
    "SubgroupEvaluation",
    "SubgroupMetrics",
    "ThresholdEvaluation",
    "ThresholdSelection",
    "apply_threshold",
    "calibrate_probabilities",
    "calibration_from_scores",
    "calibration_report",
    "evaluate_subgroups",
    "select_threshold",
    "threshold_from_scores",
]
