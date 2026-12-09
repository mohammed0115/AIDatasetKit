"""Governance: fairness metrics and data cards (Gen II, E17).

Layer L05 in the import-boundary test (beside the other Gen II engines, below
the facade). A guide over ``sklearn.metrics`` and the library's own profiling.

What it does:

* :func:`fairness_report` (a fitted model on held-out rows) and
  :func:`fairness_from_predictions` (arrays) report, per value of a sensitive
  attribute **the caller names**, the confusion counts, selection rate, true
  positive rate and false positive rate, and across groups the demographic
  parity difference and ratio, the equal opportunity (TPR) difference, the
  false positive rate difference and the equalized odds difference. Small
  groups are flagged and left out of the gaps -- G2-GOV-01;
* :func:`data_card` builds a card from a profile and provenance whose every
  field cites its source key; a column's most frequent value never appears and,
  by default, minimum/maximum values are withheld -- G2-GOV-02.

What it does not do:

* infer a sensitive attribute, a group or a cause;
* optimise, re-weight or change a model for fairness;
* certify that a model or a dataset is fair or fit for a purpose.

Nothing below the facade imports this package, and monitoring and the other
Gen II engines must not import it (architecture test).
"""

from aidatasetkit.governance.datacard import card_value, data_card
from aidatasetkit.governance.fairness import (
    FOUR_FIFTHS,
    MISSING_GROUP,
    fairness_from_predictions,
    fairness_report,
)
from aidatasetkit.governance.types import (
    DATA_CARD_SCHEMA,
    FAIRNESS_SCHEMA,
    DataCard,
    FairnessGroup,
    FairnessReport,
)

__all__ = [
    "DATA_CARD_SCHEMA",
    "FAIRNESS_SCHEMA",
    "FOUR_FIFTHS",
    "MISSING_GROUP",
    "DataCard",
    "FairnessGroup",
    "FairnessReport",
    "card_value",
    "data_card",
    "fairness_from_predictions",
    "fairness_report",
]
