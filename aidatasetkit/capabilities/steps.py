"""Two Generation I operations made callable as plan steps (G2-ORC-01).

A plan needs a fitted model before it can explain, calibrate, check or save
one, and a leakage pre-check before it trains (G2-ORC-02). Both already exist
in Generation I as classes with several arguments; these functions call them
through their public APIs and return a result with a ``schema`` and a guidance
block, like every Gen II result.

* :func:`fit_model` -- the task detector's verdict on the target, then
  :meth:`aidatasetkit.training.ModelTrainer.train` on the given rows only.
* :func:`check_leakage` -- the profiling layer's quality checks with the target
  named, keeping the target-leakage findings (an exact copy of the target is
  certain; the other signals are heuristics that need review).

What they do not do: choose a model, change data, or remove a column. A
leakage finding is reported; deciding what to do with it stays with a person.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from aidatasetkit.core.guidance import Guidance, build_guidance
from aidatasetkit.core.types import Severity
from aidatasetkit.profiling import UNRESOLVED, DataProfiler, DataQualityInspector
from aidatasetkit.training import ModelTrainer, TrainingResult
from aidatasetkit.validation.runner import resolve_target_profile

__all__ = [
    "FITTED_MODEL_SCHEMA",
    "LEAKAGE_CHECK_SCHEMA",
    "FittedModel",
    "LeakageCheck",
    "LeakageFinding",
    "check_leakage",
    "fit_model",
]

FITTED_MODEL_SCHEMA = "aidatasetkit.fitted_model/1"
LEAKAGE_CHECK_SCHEMA = "aidatasetkit.leakage_check/1"

_LEAKAGE_CODES = ("target_leakage_exact_duplicate", "possible_target_leakage")


@dataclass(frozen=True, slots=True)
class FittedModel:
    """A model fitted on one table, with what it was fitted on."""

    model_name: str
    task: str
    target: str
    rows: int
    feature_columns: tuple[str, ...]
    fit_seconds: float | None
    guidance: Guidance
    training: TrainingResult = field(repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key."""
        return {
            "schema": FITTED_MODEL_SCHEMA,
            "model_name": self.model_name,
            "task": self.task,
            "target": self.target,
            "rows": self.rows,
            "feature_columns": list(self.feature_columns),
            "fit_seconds": self.fit_seconds,
            "guidance": self.guidance.to_dict(),
        }


def fit_model(
    frame: pd.DataFrame,
    *,
    target: str,
    model: str,
    task: str | None = None,
    positive_label: Any = UNRESOLVED,
    model_params: dict[str, Any] | None = None,
) -> FittedModel:
    """Fit one registered model on ``frame`` (features and target together).

    Args:
        frame: Training rows only. Read, never modified.
        target: The label column.
        model: A model name from the registry.
        task: ``"classification"`` or ``"regression"``; detected when omitted.
        positive_label: The positive class of a binary target.
        model_params: Estimator parameters, passed through unchanged.
    """
    from aidatasetkit.core.config import KitConfig

    profile = resolve_target_profile(frame, target, task, positive_label, KitConfig())
    training = ModelTrainer().train(
        frame, target=target, model=model, target_profile=profile, model_params=model_params
    )
    features = tuple(str(column) for column in frame.columns if column != target)
    guidance = build_guidance(
        f"Fitted {training.model_name} on {len(frame)} rows and {len(features)} input "
        "columns. This is one fit, not an estimate of performance.",
        caveats=(
            "A fitted model says nothing about how well it generalises; score it on "
            "rows it has not seen.",
        ),
        next_steps=(
            "Estimate performance with validation.cross_validate on the same rows.",
            "Explain or calibrate it on held-out rows, never on the training rows.",
        ),
    )
    return FittedModel(
        model_name=str(training.model_name),
        task=profile.task_type.value,
        target=target,
        rows=len(frame),
        feature_columns=features,
        fit_seconds=getattr(training, "fit_seconds", None),
        guidance=guidance,
        training=training,
    )


@dataclass(frozen=True, slots=True)
class LeakageFinding:
    """One target-leakage finding from the profiling checks."""

    code: str
    column: str
    severity: str
    certain: bool
    message: str

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {
            "code": self.code,
            "column": self.column,
            "severity": self.severity,
            "certain": self.certain,
            "message": self.message,
        }


@dataclass(frozen=True, slots=True)
class LeakageCheck:
    """Target-leakage findings for one table, before any model is trained on it.

    ``grouped_advisory`` is the ``descriptor_block_association`` finding, when
    weak signals of many descriptors (or of declared descriptor blocks) were
    reported together instead of one finding per column (D-111): its counts,
    groups and columns. It never blocks training.
    """

    target: str
    rows: int
    findings: tuple[LeakageFinding, ...]
    guidance: Guidance
    grouped_advisory: Mapping[str, Any] | None = None

    @property
    def blocking(self) -> bool:
        """True when a column is certainly a copy of the target."""
        return any(finding.certain for finding in self.findings)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key."""
        return {
            "schema": LEAKAGE_CHECK_SCHEMA,
            "target": self.target,
            "rows": self.rows,
            "blocking": self.blocking,
            "findings": [finding.to_dict() for finding in self.findings],
            "grouped_advisory": (None if self.grouped_advisory is None
                                 else dict(self.grouped_advisory)),
            "guidance": self.guidance.to_dict(),
        }


def check_leakage(
    frame: pd.DataFrame,
    *,
    target: str,
    feature_groups: Mapping[str, Sequence[str]] | None = None,
) -> LeakageCheck:
    """Target-leakage pre-check of a table before a model is trained on it.

    Args:
        frame: The rows a model will be trained on. Read, never modified.
        target: The label column.
        feature_groups: Descriptor blocks, ``{name: [columns]}`` (for example
            the feature families of a kit's records); their weak signals are
            reported as one grouped advisory, strong ones per column.
    """
    profile = DataProfiler().profile(frame)
    report = DataQualityInspector().inspect(frame, target=target, profile=profile,
                                            feature_groups=feature_groups)
    findings = tuple(
        LeakageFinding(
            code=str(issue.code),
            column=str(issue.column),
            severity=issue.severity.value,
            certain=issue.code == _LEAKAGE_CODES[0] and issue.severity is Severity.ERROR,
            message=str(issue.message),
        )
        for issue in report.issues
        if str(issue.code) in _LEAKAGE_CODES
    )
    advisory = next((issue for issue in report.issues
                     if str(issue.code) == "descriptor_block_association"), None)
    grouped = None if advisory is None else {
        key: advisory.details[key]
        for key in ("grouping_reason", "flagged_count", "feature_count", "feature_groups",
                    "group_flagged_counts", "group_feature_counts", "grouped_columns")
    }
    return LeakageCheck(target=target, rows=len(frame), findings=findings,
                        guidance=_leakage_guidance(findings, grouped),
                        grouped_advisory=grouped)


def _leakage_guidance(findings: tuple[LeakageFinding, ...],
                      grouped: Mapping[str, Any] | None = None) -> Guidance:
    certain = [f.column for f in findings if f.certain]
    possible = [f.column for f in findings if not f.certain]
    if certain:
        summary = (f"{len(certain)} column(s) equal the target in every row: {certain}. "
                   "Training on this table would measure nothing.")
    elif possible:
        summary = (f"No column copies the target, but {len(possible)} column(s) show "
                   f"leakage signals that need review: {possible}.")
    elif grouped:
        summary = (f"No column shows a strong leakage signal; {grouped['flagged_count']} "
                   "descriptor feature(s) with weak signals are reported as one grouped "
                   "advisory.")
    else:
        summary = "No target-leakage signal was found by the profiling checks."
    return build_guidance(
        summary,
        caveats=(
            "These checks find copies and strong proxies of the target; they cannot "
            "know which values are recorded after the outcome. Absence of a finding is "
            "not proof of absence of leakage.",
            "Heuristic findings (possible_target_leakage) need a person's review." if possible
            else None,
        ),
        next_steps=(
            "Remove the copied column(s) yourself before training." if certain else None,
            f"{grouped['flagged_count']} of {grouped['feature_count']} descriptor feature(s) "
            "show only weak determinism and are reported as one grouped advisory; judge "
            "them together with group-aware cross-validation." if grouped else None,
            "Ask whether each flagged value is known before the outcome occurs." if possible
            else None,
            "Then estimate performance with validation.cross_validate." if not certain
            else None,
        ),
    )
