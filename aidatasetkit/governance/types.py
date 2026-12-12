"""Result records of the governance engine: fairness reports and data cards.

Frozen dataclasses with a JSON-safe ``to_dict()`` that states its ``schema``
and carries a guidance block. A fairness report holds group labels and
per-group counts and rates, never a row; a data card holds aggregate
statistics and provenance, never a cell value.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from aidatasetkit.core.types import jsonable
from aidatasetkit.evidence.guidance import Guidance
from aidatasetkit.lifecycle.types import CardField, CardSection

__all__ = [
    "DATA_CARD_SCHEMA",
    "FAIRNESS_SCHEMA",
    "DataCard",
    "FairnessGroup",
    "FairnessReport",
]

FAIRNESS_SCHEMA = "aidatasetkit.governance.fairness/1"
DATA_CARD_SCHEMA = "aidatasetkit.governance.data_card/1"


@dataclass(frozen=True, slots=True)
class FairnessGroup:
    """Counts and rates of one value of the sensitive attribute.

    Rates come from the group's 2x2 confusion matrix
    (``sklearn.metrics.confusion_matrix``): selection rate = predicted positive
    / rows; true positive rate = TP / (TP + FN) (``None`` without actual
    positives); false positive rate = FP / (FP + TN) (``None`` without actual
    negatives).
    """

    value: Any
    n_rows: int
    small: bool
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    selection_rate: float
    true_positive_rate: float | None
    false_positive_rate: float | None
    few_positives: bool = False
    few_negatives: bool = False

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping; the few_* flags appear only when set (D-132)."""
        return jsonable({
            "value": self.value,
            "n_rows": self.n_rows,
            "small": self.small,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "true_negatives": self.true_negatives,
            "false_negatives": self.false_negatives,
            "selection_rate": self.selection_rate,
            "true_positive_rate": self.true_positive_rate,
            "false_positive_rate": self.false_positive_rate,
            **({"few_positives": True, "positives": self.true_positives + self.false_negatives}
               if self.few_positives else {}),
            **({"few_negatives": True, "negatives": self.false_positives + self.true_negatives}
               if self.few_negatives else {}),
        })


@dataclass(frozen=True, slots=True)
class FairnessReport:
    """Group fairness metrics of a binary classifier across a sensitive attribute (G2-GOV-01).

    Differences are ``max - min`` over the groups that are not small and have
    the rate defined; the ratio is ``min / max`` of the selection rates.

    Attributes:
        sensitive: The column the caller named (never inferred).
        positive_label: The class counted as the favourable/positive decision.
        model_name: The model, or ``"predictions"`` for arrays.
        n_rows: Rows assessed.
        groups: One entry per value, largest first.
        demographic_parity_difference: Gap in selection rates.
        demographic_parity_ratio: Lowest over highest selection rate.
        equal_opportunity_difference: Gap in true positive rates.
        false_positive_rate_difference: Gap in false positive rates.
        equalized_odds_difference: The larger of the two previous gaps.
        min_group_rows: Groups below this are ``small`` and left out of the gaps.
        min_group_positives: A group with fewer actual positives (negatives) is
            left out of the true- (false-) positive-rate gap and flagged
            ``few_positives`` (``few_negatives``) with its count (12-R2, D-132).
        sensitive_is_model_input: Whether the model reads the column itself
            (``None`` for arrays).
        rows_also_in_training: Rows that are copies of training rows, or ``None``.
        guidance: What it means and what to do.
        proxy_columns: When the model does *not* read the attribute, its inputs
            strongly associated with it, as ``(column, Cramer's V)`` (V >= 0.5,
            on these rows; numbers binned into deciles). The model can carry the
            attribute through them (12-R1, D-118). Nothing is inferred about any
            other attribute.
    """

    sensitive: str
    positive_label: Any
    model_name: str
    n_rows: int
    groups: tuple[FairnessGroup, ...]
    demographic_parity_difference: float | None
    demographic_parity_ratio: float | None
    equal_opportunity_difference: float | None
    false_positive_rate_difference: float | None
    equalized_odds_difference: float | None
    min_group_rows: int
    sensitive_is_model_input: bool | None
    rows_also_in_training: int | None
    guidance: Guidance
    proxy_columns: tuple[tuple[str, float], ...] = ()
    min_group_positives: int = 30

    def group(self, value: Any) -> FairnessGroup:
        """The entry for one value of the attribute."""
        for entry in self.groups:
            if entry.value == value:
                return entry
        raise KeyError(value)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key."""
        return jsonable({
            "schema": FAIRNESS_SCHEMA,
            "sensitive": self.sensitive,
            "positive_label": self.positive_label,
            "model_name": self.model_name,
            "n_rows": self.n_rows,
            "groups": [g.to_dict() for g in self.groups],
            "demographic_parity_difference": self.demographic_parity_difference,
            "demographic_parity_ratio": self.demographic_parity_ratio,
            "equal_opportunity_difference": self.equal_opportunity_difference,
            "false_positive_rate_difference": self.false_positive_rate_difference,
            "equalized_odds_difference": self.equalized_odds_difference,
            "min_group_rows": self.min_group_rows,
            **({"min_group_positives": self.min_group_positives}
               if self.min_group_positives != 30 else {}),
            "sensitive_is_model_input": self.sensitive_is_model_input,
            "rows_also_in_training": self.rows_also_in_training,
            "proxy_columns": [
                {"column": column, "cramers_v": value} for column, value in self.proxy_columns
            ],
            "guidance": self.guidance.to_dict(),
        })


@dataclass(frozen=True, slots=True)
class DataCard:
    """A data card built from a profile and provenance only (G2-GOV-02).

    Every field cites a ``/``-separated key into :attr:`source`, and its value
    is the value there, unchanged. ``source`` has two parts: ``profile`` (the
    :class:`~aidatasetkit.core.types.DatasetProfile` as ``to_dict()`` gives it,
    with the withheld keys removed) and ``provenance`` (fingerprints, library
    and environment versions, how the data was loaded).
    """

    name: str
    sections: tuple[CardSection, ...]
    source: Mapping[str, Any] = field(repr=False)
    withheld: tuple[str, ...]
    guidance: Guidance
    markdown: str = field(repr=False)

    def fields(self) -> tuple[CardField, ...]:
        """Every field of every section, in order."""
        return tuple(f for section in self.sections for f in section.fields)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key."""
        return {
            "schema": DATA_CARD_SCHEMA,
            "name": self.name,
            "sections": [s.to_dict() for s in self.sections],
            "withheld": list(self.withheld),
            "source": copy.deepcopy(dict(self.source)),
            "guidance": self.guidance.to_dict(),
        }
