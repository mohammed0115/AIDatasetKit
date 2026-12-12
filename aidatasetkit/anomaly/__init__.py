"""Anomaly detection: Isolation Forest and an autoencoder (Gen II W13, D-150, D-151).

:func:`detect_anomalies` scores every row of a frame and flags the unusual ones:

``method="isolation_forest"`` (default)
    scikit-learn's ``IsolationForest``: a row that random axis-aligned splits
    isolate in few steps is unusual. ``contamination="auto"`` uses the
    threshold of the original paper (score offset -0.5); a number in (0, 0.5]
    flags that share of the rows.
``method="autoencoder"`` (extra ``deep``)
    :class:`~aidatasetkit.deep.autoencoder.TorchAutoencoder`: the reconstruction
    error of each row. ``"auto"`` flags rows more than three robust standard
    deviations (1.4826 x MAD) above the median error; a number flags that share.

Both read the numeric columns only (gaps filled with the median, standardised),
and both report, for every flagged row, the columns that contribute most:
the largest absolute standardised deviation for Isolation Forest, the largest
reconstruction error for the autoencoder.

A flag is a question, not a conclusion: rare is not wrong. :func:`anomaly_finding`
turns a result into the ``possible_anomalous_rows`` quality finding (info,
requires review) that the facade adds to the audit when asked
(``check_quality(anomaly_scan=True)``).
"""

from aidatasetkit.anomaly.detect import (
    ANOMALY_METHODS,
    AnomalyResult,
    anomaly_finding,
    detect_anomalies,
)

__all__ = ["ANOMALY_METHODS", "AnomalyResult", "anomaly_finding", "detect_anomalies"]
