"""Turn the JSON arguments of a plan step into the objects a function takes.

Every conversion builds one of a fixed set of library types from plain JSON:
a search budget, a forecasting spec, MLP settings, a NumPy array, a path
inside the run's workspace. A model is named, and the name is resolved by the
model registry, which constructs only registered strategies. Nothing here
imports a module, looks up an attribute, or evaluates text taken from a plan,
so a plan cannot reach code that is not a registered capability.

What it does not do: decide whether a plan is valid (that is
:mod:`aidatasetkit.orchestration`), or read data (tables arrive already loaded).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from aidatasetkit.capabilities.availability import extra_installed
from aidatasetkit.capabilities.types import ParamKind, ParamSpec
from aidatasetkit.core.exceptions import AIDatasetKitError, PlanError

__all__ = [
    "adapt_result",
    "convert_argument",
    "extra_problem",
    "model_name_problem",
    "resolve_workspace_path",
]

_REGISTRY_EXTRAS = {"torch": "deep", "xgboost": "boosting", "lightgbm": "boosting",
                    "catboost": "boosting"}


def model_name_problem(name: Any) -> tuple[str | None, str | None, bool]:
    """``(problem, extra, deep)`` for a model name from a plan.

    ``problem`` is a sentence when the registry does not know the name;
    ``extra`` names the optional extra the model needs (``None`` when none);
    ``deep`` is True for a PyTorch model (long CPU training, so gated).
    """
    from aidatasetkit.models import default_registry

    if not isinstance(name, str):
        return f"a model must be named by a string, got {type(name).__name__}", None, False
    try:
        entry = default_registry().resolve(name)
    except AIDatasetKitError as error:
        return str(error), None, False
    package = entry.requires_package
    extra = None if package is None else _REGISTRY_EXTRAS.get(package, package)
    return None, extra, package == "torch"


def resolve_workspace_path(value: str, workspace: str | Path | None) -> Path:
    """``workspace / value``, refused when it would leave the workspace.

    Raises:
        PlanError: Without a workspace, for an absolute path, a ``..`` segment,
            or a path that resolves (through a symbolic link) outside it.
    """
    if workspace is None:
        raise PlanError("This step reads or writes files; pass workspace= to execute().")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts or "\\" in value:
        raise PlanError(f"Path {value!r} must be relative and stay inside the workspace.")
    root = Path(workspace).resolve()
    target = (root / relative).resolve()
    if target != root and root not in target.parents:
        raise PlanError(f"Path {value!r} resolves outside the workspace.")
    return target


def _forecast_spec(value: Mapping[str, Any]) -> Any:
    from aidatasetkit.forecasting import ARIMA, ETS

    options = {key: item for key, item in value.items() if key != "kind"}
    if value.get("kind") == "arima":
        for key in ("order", "seasonal_order"):
            if key in options:
                options[key] = tuple(options[key])
        return ARIMA(**options)
    return ETS(**options)


def _mlp_settings(value: Mapping[str, Any]) -> Any:
    from aidatasetkit.deep import DEFAULTS
    from aidatasetkit.deep.settings import settings_from

    return settings_from({**DEFAULTS, **value})


def _budget(value: Mapping[str, Any]) -> Any:
    from aidatasetkit.optimization import Budget

    return Budget(**value)


def adapt_result(spec: ParamSpec, result: Any) -> Any:
    """An earlier step's result in the form ``spec`` takes.

    A fitted, calibrated, selected or loaded model is passed as its
    ``TrainingResult`` where the function takes one; a manifest argument gets the
    manifest mapping; the plan-step wrapper of a plain fit is always unwrapped.
    """
    from aidatasetkit.capabilities.steps import FittedModel
    from aidatasetkit.training import TrainingResult

    if spec.name == "manifest":
        manifest = getattr(result, "manifest", result)
        return manifest if isinstance(manifest, Mapping) else manifest.to_dict()
    wants_training = "TrainingResult" in spec.annotation or spec.name == "training"
    if isinstance(result, FittedModel) or (
        wants_training and not isinstance(result, TrainingResult)
        and getattr(result, "training", None) is not None
    ):
        return result.training
    return result


def _plain_value(spec: ParamSpec, value: Any) -> Any:
    schema = spec.schema
    if isinstance(value, list) and schema.get("type") == "array" and "maxItems" in schema:
        return tuple(value)
    return value


def convert_argument(
    spec: ParamSpec,
    value: Any,
    *,
    data: Callable[[str], Any],
    step: Callable[[str], Any],
    workspace: str | Path | None,
) -> Any:
    """The object passed to the function for one argument of a plan step.

    ``data(role)`` returns the bound table of a role; ``step(id)`` returns the
    result object of an earlier step.
    """
    kind = spec.kind
    if kind == ParamKind.DATA:
        return data(value["$data"])
    if kind == ParamKind.STEP:
        return adapt_result(spec, step(value["$step"]))
    if kind == ParamKind.STEPS:
        return [adapt_result(spec, step(item["$step"])) for item in value]
    if kind in (ParamKind.DATA_OR_STEP, ParamKind.VALUE_OR_STEP):
        if isinstance(value, Mapping) and "$data" in value:
            return data(value["$data"])
        if isinstance(value, Mapping) and "$step" in value:
            return step(value["$step"])
        return value
    converters: dict[str, Callable[[Any], Any]] = {
        ParamKind.FORECAST_MODEL: _forecast_spec,
        ParamKind.BUDGET: _budget,
        ParamKind.MLP_SETTINGS: _mlp_settings,
        ParamKind.ARRAY: np.asarray,
        ParamKind.SEARCH_SPACE: dict,
        ParamKind.MODEL_NAME: str,
        ParamKind.PATH: lambda text: resolve_workspace_path(text, workspace),
    }
    converter = converters.get(kind)
    return converter(value) if converter is not None else _plain_value(spec, value)


def extra_problem(extra: str | None) -> str | None:
    """A sentence when ``extra`` is not installed, else ``None``."""
    if extra is None or extra_installed(extra):
        return None
    return f"needs the '{extra}' extra: pip install 'aidatasetkit[{extra}]'"
