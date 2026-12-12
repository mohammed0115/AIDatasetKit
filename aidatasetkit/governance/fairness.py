"""Group fairness metrics across a sensitive attribute the caller names (G2-GOV-01).

For each value of the attribute, the 2x2 confusion matrix of the positive
class comes from ``sklearn.metrics.confusion_matrix``; the selection rate,
true positive rate and false positive rate are its ratios. Across groups:

* **demographic parity** difference (max - min selection rate) and ratio
  (min / max) -- do groups receive the positive decision equally often?
* **equal opportunity** difference (max - min true positive rate; Hardt,
  Price and Srebro 2016) -- among people who are positive, are they found
  equally often?
* **false positive rate** difference, and the **equalized odds** difference
  (the larger of the two).

Rules, each stated where it is used: the attribute is **never inferred** (the
caller names a column, or passes the values); groups under ``min_group_rows``
are flagged and left out of the gaps; a ratio under 0.8 is mentioned as the
"four-fifths rule", a rule of thumb from US employment guidance (EEOC Uniform
Guidelines, 1978), not a statistical test; the model is scored on held-out
rows only (the W3 guard refuses a frame made of training rows).

No fairness metric is optimised and no model is changed here.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.exceptions import GovernanceError
from aidatasetkit.core.types import TaskType
from aidatasetkit.evidence.guidance import build_guidance
from aidatasetkit.governance.types import FairnessGroup, FairnessReport
from aidatasetkit.training import TrainingResult, overlap_caveat, require_held_out

__all__ = [
    "FOUR_FIFTHS",
    "MISSING_GROUP",
    "PROXY_CRAMERS_V",
    "fairness_from_predictions",
    "fairness_report",
    "proxy_columns",
]

#: The group of rows whose sensitive value is missing.
MISSING_GROUP = "(missing)"

#: Selection-rate ratio below which the "four-fifths rule" of thumb is mentioned.
FOUR_FIFTHS = 0.8


def fairness_report(
    model: Any,
    frame: pd.DataFrame,
    *,
    target: str,
    sensitive: str,
    min_group_rows: int = 30,
    max_groups: int = 20,
    min_group_positives: int = 30,
) -> FairnessReport:
    """Fairness metrics of a fitted binary classifier on held-out rows.

    Args:
        model: A fitted ``TrainingResult``, ``CalibratedModel`` or ``LoadedModel``
            of a two-class target. The positive class is the model's resolved
            positive label (the class encoded 1 when none was resolved).
        frame: Held-out rows with ``target`` and ``sensitive``. Read, never modified.
        target: The label column.
        sensitive: The column whose values define the groups, exactly as given.
            It may or may not be a model input; nothing is inferred.
        min_group_rows: Smaller groups are flagged and left out of the gaps.
        max_groups: More distinct values than this is refused.
        min_group_positives: A group with fewer actual positives is left out of
            the true-positive-rate gap, and one with fewer actual negatives out
            of the false-positive-rate gap (12-R2, D-132): a rate over a dozen
            rows is too noisy to compare, however many rows the group has.

    Raises:
        GovernanceError: Not a binary classifier, missing columns, too many groups.
        HeldOutRowsError: Every row is a training row.
    """
    training = _training(model)
    _check_frame(frame, target, sensitive)
    seen = require_held_out(training, frame, purpose="a fairness report")
    encoding = training.target_encoding.encoding
    code = encoding.positive_label_encoded if encoding.positive_label_resolved else None
    positive_code = 1 if code is None else int(code)
    model_input = sensitive in training.input_columns
    features = frame.drop(columns=[target] if model_input else [target, sensitive])
    predicted = np.asarray(training.predict(features))
    truth = np.asarray(training.target_encoding.transform(frame[target]))
    report = _report(
        truth == positive_code, predicted == positive_code, frame[sensitive],
        sensitive=sensitive, positive_label=encoding.inverse[positive_code], model_name=training.model_name,
        min_group_rows=min_group_rows, max_groups=max_groups,
        model_input=model_input, seen=seen, min_group_positives=min_group_positives,
    )
    if model_input:
        return report
    inputs = [c for c in training.input_columns if c in frame.columns and c != sensitive]
    return _with_proxies(report, proxy_columns(frame, sensitive, inputs))


#: Cramer's V at or above which an input is named as a proxy (a strong
#: association by the usual reading of V; 12-R1, D-118).
PROXY_CRAMERS_V = 0.5

#: Rows the proxy measure reads; above it an evenly spaced sample.
_PROXY_ROWS = 20_000


def proxy_columns(
    frame: pd.DataFrame, sensitive: str, inputs: list[Any]
) -> tuple[tuple[str, float], ...]:
    """Inputs whose association with ``sensitive`` reaches :data:`PROXY_CRAMERS_V`.

    Cramer's V from the contingency table (``scipy.stats.contingency.association``,
    no continuity correction). A numeric input with more than 20 values is cut
    into deciles first; missing values are a level of their own. Strongest first.
    """
    from scipy.stats.contingency import association

    rows = len(frame)
    sample = frame
    if rows > _PROXY_ROWS:
        sample = frame.iloc[np.linspace(0, rows - 1, _PROXY_ROWS).astype("int64")]
    groups = sample[sensitive].astype(object).where(sample[sensitive].notna(), MISSING_GROUP)
    found: list[tuple[str, float]] = []
    for column in inputs:
        values = sample[column]
        if pd.api.types.is_numeric_dtype(values.dtype) and values.nunique() > 20:
            values = pd.qcut(values, 10, duplicates="drop")
        levels = values.astype(object).where(values.notna(), MISSING_GROUP).astype(str)
        table = pd.crosstab(levels, groups.astype(str))
        if table.shape[0] < 2 or table.shape[1] < 2:
            continue
        v = float(association(table.to_numpy(), method="cramer"))
        if v >= PROXY_CRAMERS_V:
            found.append((str(column), v))
    return tuple(sorted(found, key=lambda item: -item[1]))


def _with_proxies(
    report: FairnessReport, proxies: tuple[tuple[str, float], ...]
) -> FairnessReport:
    if not proxies:
        return report
    import dataclasses

    named = ", ".join(f"{column!r} (V {value:.2f})" for column, value in proxies[:5])
    caveat = (
        f"The model does not read {report.sensitive!r}, but its input(s) {named} are "
        f"strongly associated with it (Cramer's V >= {PROXY_CRAMERS_V}): the model can "
        "carry the attribute through them, so leaving the attribute out does not by "
        "itself remove the gaps."
    )
    guidance = report.guidance
    rebuilt = build_guidance(
        guidance.summary, [caveat, *guidance.caveats],
        [f"Compare the gaps with and without {[c for c, _ in proxies[:5]]}; dropping a "
         "proxy can cost accuracy, and that trade-off is a decision for the people "
         "accountable for the model.", *guidance.next_steps],
    )
    return dataclasses.replace(report, proxy_columns=proxies, guidance=rebuilt)


def fairness_from_predictions(
    y_true: Any,
    y_pred: Any,
    sensitive_values: Any,
    *,
    positive_label: Any,
    sensitive: str = "sensitive",
    min_group_rows: int = 30,
    max_groups: int = 20,
    min_group_positives: int = 30,
) -> FairnessReport:
    """The same metrics from arrays: true labels, predicted labels and group values.

    Args:
        y_true, y_pred: Labels, one per row (any type; compared with ``positive_label``).
        sensitive_values: The group of each row, supplied by the caller.
        positive_label: The label counted as the positive decision.
        sensitive: A name for the attribute in the report.
    """
    truth = np.asarray(y_true, dtype=object)
    predicted = np.asarray(y_pred, dtype=object)
    groups = pd.Series(np.asarray(sensitive_values, dtype=object))
    if not (len(truth) == len(predicted) == len(groups)) or not len(truth):
        raise GovernanceError("y_true, y_pred and sensitive_values need one common, non-zero length.")
    return _report(
        truth == positive_label, predicted == positive_label, groups,
        sensitive=sensitive, positive_label=positive_label, model_name="predictions",
        min_group_rows=min_group_rows, max_groups=max_groups, model_input=None, seen=None,
        min_group_positives=min_group_positives,
    )


def _training(model: Any) -> TrainingResult:
    training = model if isinstance(model, TrainingResult) else getattr(model, "training", None)
    if not isinstance(training, TrainingResult):
        raise GovernanceError(
            f"Expected a fitted model from this library; got {type(model).__name__}."
        )
    if training.task_type is not TaskType.CLASSIFICATION or len(
        training.target_encoding.encoding.classes
    ) != 2:
        raise GovernanceError(
            "Fairness metrics here are defined for a two-class classifier (a positive "
            "decision and its error rates)."
        )
    return training


def _check_frame(frame: pd.DataFrame, target: str, sensitive: str) -> None:
    if not isinstance(frame, pd.DataFrame) or not len(frame):
        raise GovernanceError("A fairness report needs rows; the frame is empty.")
    if not sensitive:
        raise GovernanceError(
            "Name the sensitive column (sensitive=...). The library never infers a "
            "sensitive attribute from other columns."
        )
    for name, column in (("target", target), ("sensitive", sensitive)):
        if column not in frame.columns:
            raise GovernanceError(f"{name}={column!r} is not a column of the frame.")
    if sensitive == target:
        raise GovernanceError("sensitive= is the target; name the attribute column.")


def _report(
    actual: np.ndarray, decided: np.ndarray, groups: pd.Series, *, sensitive: str,
    positive_label: Any, model_name: str, min_group_rows: int, max_groups: int,
    model_input: bool | None, seen: int | None, min_group_positives: int = 30,
) -> FairnessReport:
    for name, value in (
        ("min_group_rows", min_group_rows), ("max_groups", max_groups),
        ("min_group_positives", min_group_positives),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise GovernanceError(f"{name}={value!r}: need a whole number >= 1.")
    keys = groups.astype(object).where(groups.notna(), MISSING_GROUP).reset_index(drop=True)
    counts = keys.value_counts(sort=True)
    if len(counts) > max_groups:
        raise GovernanceError(
            f"{sensitive!r} has {len(counts)} distinct values, more than max_groups="
            f"{max_groups}. Group it into a few bands first."
        )
    entries = tuple(
        _group(value, actual[mask], decided[mask], min_group_rows, min_group_positives)
        for value in counts.index
        for mask in [(keys == value).to_numpy()]
    )
    gaps = _gaps(entries)
    return FairnessReport(
        sensitive=str(sensitive), positive_label=positive_label, model_name=model_name,
        n_rows=int(len(keys)), groups=entries,
        demographic_parity_difference=gaps["demographic_parity_difference"],
        demographic_parity_ratio=gaps["demographic_parity_ratio"],
        equal_opportunity_difference=gaps["equal_opportunity_difference"],
        false_positive_rate_difference=gaps["false_positive_rate_difference"],
        equalized_odds_difference=gaps["equalized_odds_difference"],
        min_group_rows=min_group_rows,
        sensitive_is_model_input=model_input, rows_also_in_training=seen,
        guidance=_guidance(sensitive, positive_label, entries, gaps, min_group_rows,
                           model_input, seen, int(len(keys)), min_group_positives),
        min_group_positives=min_group_positives,
    )


def _group(
    value: Any, actual: np.ndarray, decided: np.ndarray, min_rows: int, min_positives: int = 30
) -> FairnessGroup:
    from sklearn.metrics import confusion_matrix

    matrix = confusion_matrix(actual.astype(bool), decided.astype(bool), labels=[False, True])
    tn, fp, fn, tp = (int(v) for v in matrix.ravel())
    rows = int(actual.size)
    return FairnessGroup(
        value=value, n_rows=rows, small=rows < min_rows,
        few_positives=tp + fn < min_positives, few_negatives=fp + tn < min_positives,
        true_positives=tp, false_positives=fp, true_negatives=tn, false_negatives=fn,
        selection_rate=(tp + fp) / rows,
        true_positive_rate=tp / (tp + fn) if tp + fn else None,
        false_positive_rate=fp / (fp + tn) if fp + tn else None,
    )


def _spread(values: list[float | None]) -> float | None:
    numbers = [v for v in values if v is not None]
    return float(max(numbers) - min(numbers)) if len(numbers) >= 2 else None


def _gaps(groups: tuple[FairnessGroup, ...]) -> dict[str, float | None]:
    usable = [g for g in groups if not g.small]
    selection = [g.selection_rate for g in usable]
    tpr = _spread([g.true_positive_rate for g in usable if not g.few_positives])
    fpr = _spread([g.false_positive_rate for g in usable if not g.few_negatives])
    ratio = None
    if len(selection) >= 2 and max(selection) > 0:
        ratio = float(min(selection) / max(selection))
    odds = None if tpr is None and fpr is None else max(v for v in (tpr, fpr) if v is not None)
    return {
        "demographic_parity_difference": _spread(list(selection)),
        "demographic_parity_ratio": ratio,
        "equal_opportunity_difference": tpr,
        "false_positive_rate_difference": fpr,
        "equalized_odds_difference": odds,
    }


def _guidance(
    sensitive: str, positive: Any, groups: tuple[FairnessGroup, ...],
    gaps: dict[str, float | None], min_rows: int, model_input: bool | None,
    seen: int | None, rows: int, min_positives: int = 30,
) -> Any:
    def show(value: float | None) -> str:
        return "undefined" if value is None else f"{value:.3f}"

    ratio = gaps["demographic_parity_ratio"]
    small = [g.value for g in groups if g.small]
    few_pos = [f"{g.value!r} ({g.true_positives + g.false_negatives})"
               for g in groups if not g.small and g.few_positives]
    few_neg = [f"{g.value!r} ({g.false_positives + g.true_negatives})"
               for g in groups if not g.small and g.few_negatives]
    summary = (
        f"Across {len(groups)} value(s) of {sensitive!r} ({rows} rows, positive = "
        f"{positive!r}): selection-rate gap {show(gaps['demographic_parity_difference'])} "
        f"(ratio {show(ratio)}), true-positive-rate gap "
        f"{show(gaps['equal_opportunity_difference'])}, false-positive-rate gap "
        f"{show(gaps['false_positive_rate_difference'])}."
    )
    return build_guidance(summary, [
        (f"{len(small)} group(s) have fewer than {min_rows} rows ({small[:5]}); their rates "
         "are too noisy to compare and are left out of the gaps." if small else None),
        (f"{len(few_pos)} group(s) have fewer than {min_positives} actual positives "
         f"({', '.join(few_pos[:5])}); their true-positive rates are too noisy to compare "
         "and are left out of the true-positive-rate gap." if few_pos else None),
        (f"{len(few_neg)} group(s) have fewer than {min_positives} actual negatives "
         f"({', '.join(few_neg[:5])}); their false-positive rates are too noisy to compare "
         "and are left out of the false-positive-rate gap." if few_neg else None),
        (f"The selection-rate ratio {ratio:.2f} is under {FOUR_FIFTHS} (the 'four-fifths "
         "rule', a rule of thumb from US employment guidance, not a statistical test)."
         if ratio is not None and ratio < FOUR_FIFTHS else None),
        f"Groups are the values of {sensitive!r} exactly as supplied; the library infers no "
        "sensitive attribute and no cause.",
        "The metrics can conflict: when base rates differ between groups, equal selection "
        "rates and equal error rates cannot all hold at once. Which one matters is a "
        "decision for the people accountable for the model, not a library default.",
        ("The model reads this attribute directly as an input." if model_input else None),
        overlap_caveat(seen, rows, purpose="the fairness report"),
    ], [
        "Collect more rows for small groups before drawing conclusions.",
        "Review a gap with domain and legal owners; compare class balance and feature "
        "coverage per group before changing the model.",
        "Record this report with the model's evidence.",
    ])
