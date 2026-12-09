"""Monitoring: data drift, prediction drift and performance degradation (Gen II, E15).

Layer L05 in the import-boundary test (beside the other Gen II engines, below
the facade). A guide over SciPy and scikit-learn, not a replacement.

What it does:

* :func:`detect_drift` compares current rows with reference rows column by
  column: numeric columns with ``scipy.stats.ks_2samp``,
  ``scipy.stats.wasserstein_distance`` and a PSI on reference-quantile bins;
  categorical columns with ``scipy.stats.chi2_contingency``, a PSI on the
  categories and a count of new categories; both with
  ``scipy.spatial.distance.jensenshannon`` and the missing-rate change. The
  p-values are adjusted for the number of tests (Benjamini-Hochberg). With only
  a fitted or saved model as reference it checks ranges, categories and missing
  values from the model's input profile -- G2-MON-01;
* :func:`prediction_drift` compares the model's outputs on reference and
  current rows; :func:`check_performance` scores newly labelled rows with a
  bootstrap interval and calls the model degraded **only when the whole
  interval is worse than the baseline** -- G2-MON-02;
* every :class:`DriftReport` has a severity, the most drifted columns and a
  recommendation (``"investigate"``, ``"collect labels"``, ``"consider
  retraining"``) -- G2-MON-03;
* every threshold carries its provenance (statistical, rule of thumb, guard),
  and every result a guidance block.

What it does not do:

* retrain, refit, replace or deploy a model. **No code path in this package
  fits anything**; the recommendation is advice, and a test proves it;
* copy row values into a report (new categories are counted, not listed);
* explain *why* a column moved.

**Algorithm exception (D-102):** the population stability index is computed
here (one line), because no SciPy or scikit-learn function provides it.

Nothing below the facade imports this package, and lifecycle, diagnostics and
the other Gen II engines must not import it (architecture test).
"""

from aidatasetkit.monitoring.drift import DEFAULT_MAX_CATEGORIES
from aidatasetkit.monitoring.measures import (
    DEFAULT_BINS,
    PSI_EPSILON,
    THRESHOLDS,
    population_stability_index,
    quantile_bin_counts,
)
from aidatasetkit.monitoring.performance import SUPPORTED_METRICS, check_performance
from aidatasetkit.monitoring.prediction import prediction_drift
from aidatasetkit.monitoring.report import detect_drift
from aidatasetkit.monitoring.types import (
    DRIFT_REPORT_SCHEMA,
    LEVELS,
    PERFORMANCE_CHECK_SCHEMA,
    PREDICTION_DRIFT_SCHEMA,
    RECOMMENDATIONS,
    SEVERITIES,
    DriftReport,
    DriftThreshold,
    FeatureDrift,
    PerformanceCheck,
    PredictionDrift,
)

__all__ = [
    "DEFAULT_BINS",
    "DEFAULT_MAX_CATEGORIES",
    "DRIFT_REPORT_SCHEMA",
    "LEVELS",
    "PERFORMANCE_CHECK_SCHEMA",
    "PREDICTION_DRIFT_SCHEMA",
    "PSI_EPSILON",
    "RECOMMENDATIONS",
    "SEVERITIES",
    "SUPPORTED_METRICS",
    "THRESHOLDS",
    "DriftReport",
    "DriftThreshold",
    "FeatureDrift",
    "PerformanceCheck",
    "PredictionDrift",
    "check_performance",
    "detect_drift",
    "population_stability_index",
    "prediction_drift",
    "quantile_bin_counts",
]
