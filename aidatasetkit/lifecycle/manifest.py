"""Building the sections of ``manifest.json`` from a fitted model (G2-LIF-01).

Everything here *describes*; nothing fits, scores or reads a training row.
The training row count is recorded, never a row, and never the row hashes
the in-memory model keeps for its held-out guards.
"""

from __future__ import annotations

import json
import platform
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from aidatasetkit.core.exceptions import ModelArtifactError
from aidatasetkit.core.types import TaskType, jsonable

__all__ = [
    "BACKEND_PACKAGES",
    "environment_versions",
    "evidence_summaries",
    "json_metadata",
    "library_section",
    "model_section",
    "preprocessing_section",
    "target_section",
    "training_section",
    "utc_now",
]

#: Packages whose versions are recorded at save time and compared at load time.
BACKEND_PACKAGES: tuple[str, ...] = ("scikit-learn", "numpy", "pandas", "scipy", "skops")


def _installed(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def environment_versions() -> dict[str, Any]:
    """Python and backend versions of the running interpreter."""
    found: dict[str, Any] = {"python": platform.python_version()}
    for package in BACKEND_PACKAGES:
        found[package] = _installed(package)
    return found


def library_section() -> dict[str, Any]:
    """The library that wrote the artifact."""
    return {"name": "aidatasetkit", "version": _installed("aidatasetkit") or "0.0.0+unknown"}


def utc_now() -> str:
    """The current time, UTC, ISO 8601 to the second."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def model_section(training: Any, *, kind: str) -> dict[str, Any]:
    """Name, task, estimator class and parameters of the fitted model."""
    estimator = training.estimator
    return {
        "name": training.model_name,
        "kind": kind,
        "task_type": training.task_type.value,
        "estimator_class": f"{type(estimator).__module__}.{type(estimator).__qualname__}",
        "parameters": {
            str(k): jsonable(v) for k, v in sorted(training.model_parameters.items())
        },
        "random_state": training.random_state,
        "supports_predict_proba": bool(training.supports_predict_proba),
    }


def target_section(training: Any) -> dict[str, Any]:
    """Target name, classes and positive label (empty classes for regression)."""
    name = training.preprocessor.plan.target_name
    if training.task_type is TaskType.REGRESSION or training.target_encoding is None:
        return {"name": None if name is None else str(name), "classes": [],
                "positive_label": None, "encoding": None}
    encoding = training.target_encoding.encoding
    return {
        "name": None if name is None else str(name),
        "classes": [jsonable(c) for c in encoding.classes],
        "positive_label": jsonable(encoding.positive_label),
        "encoding": encoding.to_dict(),
    }


def preprocessing_section(training: Any) -> dict[str, Any]:
    """What the fitted preprocessor does, column by column (no fitted values)."""
    plan = training.preprocessor.plan
    return {
        "plan_fingerprint": training.plan_fingerprint,
        "profile": training.preprocessing_profile.key,
        "numeric": [str(c) for c in plan.numeric_features],
        "nominal": [str(c) for c in plan.nominal_features],
        "binary": [str(c) for c in plan.binary_features],
        "ordinal": [str(c) for c in plan.ordinal_features],
        "excluded": [str(c) for c in plan.excluded_features],
        "review": [str(c) for c in plan.review_features],
        "label_normalisation": plan.label_normalisation.to_dict(),
        "config": jsonable(dict(plan.config)),
    }


def training_section(training: Any) -> dict[str, Any]:
    """Shapes of the fit; the row count, never the rows."""
    weighting = training.class_weighting
    return {
        "row_count": int(training.train_row_count),
        "feature_count": int(training.feature_count),
        "transformed_feature_count": int(training.transformed_feature_count),
        "feature_names": [str(n) for n in training.feature_names],
        "class_weighting": None if weighting is None else weighting.to_dict(),
    }


def json_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    """The caller's metadata, refused unless it is plain JSON."""
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping) or not all(isinstance(k, str) for k in metadata):
        raise ModelArtifactError("metadata must be a mapping with text keys.")
    try:
        return dict(json.loads(json.dumps(dict(metadata), allow_nan=False)))
    except (TypeError, ValueError) as error:
        raise ModelArtifactError(
            f"metadata must hold plain JSON values (text, numbers, lists, mappings): {error}."
        ) from error


# --------------------------------------------------------------------------- #
# Evidence
# --------------------------------------------------------------------------- #


def _primary_summary(record: Mapping[str, Any]) -> Mapping[str, Any] | None:
    primary = record.get("primary_metric")
    for summary in record.get("summaries", ()):
        if summary.get("name") == primary:
            return summary
    return None


def _cross_validation(record: Mapping[str, Any]) -> dict[str, Any]:
    plan = record.get("plan", {})
    summary = _primary_summary(record) or {}
    return {
        "metric": record.get("primary_metric"),
        "strategy": plan.get("strategy"),
        "n_splits": plan.get("n_splits"),
        "n_repeats": plan.get("n_repeats"),
        "mean": summary.get("mean"),
        "std": summary.get("std"),
        "interval": summary.get("interval"),
        "baseline_mean": summary.get("baseline_mean"),
    }


_PICKS: dict[str, tuple[str, ...]] = {
    "aidatasetkit.optimization.holdout_selection/1": (
        "metric", "holdout_score", "baseline_holdout_score", "cv_estimate", "holdout_rows",
        "model_params",
    ),
    "aidatasetkit.optimization.nested_cross_validation/1": ("metric", "summary", "stable"),
    "aidatasetkit.diagnostics.threshold_selection/1": (
        "threshold", "costs", "positive_label", "n_rows", "cost_per_row", "rows_also_in_training",
    ),
    "aidatasetkit.diagnostics.threshold_evaluation/1": (
        "threshold", "n_rows", "cost_per_row", "precision", "recall",
    ),
    "aidatasetkit.diagnostics.calibration/1": (
        "n_rows", "brier_score", "brier_reference", "expected_calibration_error",
        "rows_also_in_training",
    ),
}


def evidence_summaries(records: Iterable[Any] | None) -> tuple[dict[str, Any], ...]:
    """Compact summaries of result records (cross-validation, holdout, threshold, calibration).

    Each record must have a ``to_dict()`` with an ``aidatasetkit.`` schema.
    Known schemas keep their headline numbers; any other keeps its schema,
    model name and guidance summary. No per-fold arrays, rows or row positions.
    """
    summaries: list[dict[str, Any]] = []
    for record in records or ():
        to_dict = getattr(record, "to_dict", None)
        data = to_dict() if callable(to_dict) else None
        schema = data.get("schema") if isinstance(data, Mapping) else None
        if (
            not isinstance(data, Mapping)
            or not isinstance(schema, str)
            or not schema.startswith("aidatasetkit.")
        ):
            raise ModelArtifactError(
                f"evidence must be library result records (with to_dict() and a schema); "
                f"got {type(record).__name__}."
            )
        summaries.append(_summary(schema, data))
    return tuple(summaries)


def _summary(schema: str, data: Mapping[str, Any]) -> dict[str, Any]:
    if schema == "aidatasetkit.validation.cross_validation/1":
        values = _cross_validation(data)
    else:
        values = {key: data.get(key) for key in _PICKS.get(schema, ())}
    guidance = data.get("guidance") or {}
    return jsonable({
        "schema": schema,
        "model_name": data.get("model_name"),
        **values,
        "guidance_summary": guidance.get("summary"),
    })
