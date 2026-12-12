"""The skops boundary: serialise, hash, and deserialise only trusted types.

Every byte of a model file goes through ``skops.io`` (optional extra
``persistence``). There is no pickle or joblib path, and no fallback to one
when skops is missing: :func:`require_skops` raises
:class:`~aidatasetkit.core.exceptions.MissingDependencyError` instead.

The in-memory functions are used on purpose (``skops.io.dumps`` /
``loads`` / ``get_untrusted_types(data=...)``): the bytes whose SHA-256 was
checked are the very bytes that are deserialised, so the file cannot change
between the check and the load.

Trust is explicit. skops reports every type in a file that is not on its own
safe list; :data:`DEFAULT_TRUSTED_TYPES` names, one by one, the types this
library's own preprocessing and registered scikit-learn models produce. A
type on neither that list nor the caller's ``trusted=`` is refused before
anything is constructed.
"""

from __future__ import annotations

import hashlib
import importlib
import zipfile
from collections.abc import Iterable
from typing import Any

from aidatasetkit.core.exceptions import (
    MissingDependencyError,
    ModelArtifactError,
    UntrustedTypeError,
)

__all__ = [
    "DEFAULT_TRUSTED_TYPES",
    "deserialise",
    "require_skops",
    "serialise",
    "sha256_hex",
    "untrusted_types",
]

#: The library's own classes inside a saved model: the fitted preprocessor,
#: its plan records and transformers, and the target encoder. They hold data
#: and call scikit-learn; constructing them runs no code from the file.
#: The two PyTorch MLP estimators (Gen II W7, D-105) are on the list because a
#: fitted one holds only NumPy weights, a scikit-learn scaler and plain
#: containers -- never a torch object -- and is restored by scikit-learn's own
#: ``__setstate__``; the network is rebuilt from the weights at prediction.
_LIBRARY_TYPES = (
    "aidatasetkit.core.types.PreprocessingProfile",
    "aidatasetkit.deep.estimator.TorchMLPClassifier",
    "aidatasetkit.deep.estimator.TorchMLPRegressor",
    # Gen II W13 (D-145): scikit-learn SVC/LinearSVC/SVR behind a row guard;
    # they hold the fitted scikit-learn estimator and plain parameters only.
    "aidatasetkit.models._svm.CalibratedLinearSVC",
    "aidatasetkit.models._svm.CalibratedSVC",
    "aidatasetkit.models._svm.GuardedSVR",
    "aidatasetkit.preprocessing.builder.FittedPreprocessor",
    "aidatasetkit.preprocessing.target.TargetLabelEncoder",
    "aidatasetkit.preprocessing.transformers.CategoricalCaster",
    "aidatasetkit.preprocessing.transformers.ExplicitMappingEncoder",
    "aidatasetkit.preprocessing.transformers.NumericCaster",
    "aidatasetkit.preprocessing.transformers.NumericTextConverter",
    "aidatasetkit.preprocessing.transformers.OrdinalDomainGuard",
    "aidatasetkit.preprocessing.types.FeatureDecision",
    "aidatasetkit.preprocessing.types.FeatureSpec",
    "aidatasetkit.preprocessing.types.FrozenMapping",
    "aidatasetkit.preprocessing.types.LabelNormalisation",
    "aidatasetkit.preprocessing.types.PreprocessingPlan",
    "aidatasetkit.preprocessing.types.TargetEncoding",
)

#: NumPy and scikit-learn internals that skops reports as untrusted but that
#: the registered models produce: tree structures, the histogram-boosting
#: predictor and bin mapper, the gradient-boosting loss and link objects (skops
#: releases before 0.16 do not trust them), neighbour trees and their metric,
#: the calibration wrappers, the folds object kept by ``CalibratedClassifierCV``,
#: and the list of remainder column names a ``ColumnTransformer`` keeps on
#: scikit-learn 1.6/1.7. Checked by a test that saves every registered model.
_BACKEND_TYPES = (
    "numpy.dtype",
    "sklearn.calibration._CalibratedClassifier",
    "sklearn.calibration._SigmoidCalibration",
    "sklearn._loss.link.IdentityLink",
    "sklearn._loss.link.Interval",
    "sklearn._loss.link.LogitLink",
    "sklearn._loss.link.MultinomialLogit",
    "sklearn._loss.loss.HalfBinomialLoss",
    "sklearn._loss.loss.HalfMultinomialLoss",
    "sklearn._loss.loss.HalfSquaredError",
    "sklearn.compose._column_transformer._RemainderColsList",
    "sklearn.ensemble._hist_gradient_boosting.binning._BinMapper",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.metrics._dist_metrics.EuclideanDistance64",
    "sklearn.model_selection._split.StratifiedKFold",
    "sklearn.neighbors._ball_tree.BallTree",
    "sklearn.neighbors._kd_tree.KDTree",
    "sklearn.tree._tree.Tree",
)

#: Every type :func:`deserialise` accepts without the caller naming it.
DEFAULT_TRUSTED_TYPES: frozenset[str] = frozenset(_LIBRARY_TYPES + _BACKEND_TYPES)

_INSTALL = "pip install 'aidatasetkit[persistence]'"


def require_skops() -> Any:
    """Return ``skops.io``, or raise naming the extra that provides it."""
    try:
        return importlib.import_module("skops.io")
    except ImportError as error:
        raise MissingDependencyError(
            "Saving and loading models needs skops, which is not installed. "
            f"Install it with: {_INSTALL}. The library never falls back to pickle."
        ) from error


def sha256_hex(data: bytes) -> str:
    """SHA-256 of ``data`` as lower-case hex."""
    return hashlib.sha256(data).hexdigest()


def serialise(payload: Any) -> bytes:
    """``skops.io.dumps`` with DEFLATE compression."""
    return bytes(require_skops().dumps(payload, compression=zipfile.ZIP_DEFLATED))


def untrusted_types(data: bytes) -> tuple[str, ...]:
    """The types in ``data`` that skops would not construct on its own, sorted."""
    sio = require_skops()
    try:
        found = sio.get_untrusted_types(data=data)
    except Exception as error:  # skops raises several types for a corrupt file
        raise ModelArtifactError(
            f"model.skops is not a readable skops file ({type(error).__name__}: {error})."
        ) from error
    return tuple(sorted(str(name) for name in found))


def deserialise(data: bytes, trusted: Iterable[str] = ()) -> tuple[Any, tuple[str, ...]]:
    """Load ``data`` if every untrusted type is on the default list or in ``trusted``.

    Returns:
        The payload and the untrusted types that were accepted.

    Raises:
        UntrustedTypeError: Naming every type that is on neither list. Nothing
            is constructed in that case.
    """
    found = untrusted_types(data)
    allowed = DEFAULT_TRUSTED_TYPES | frozenset(trusted)
    refused = tuple(name for name in found if name not in allowed)
    if refused:
        raise UntrustedTypeError(
            f"model.skops contains {len(refused)} type(s) that are not trusted: "
            f"{list(refused)}. Nothing was loaded. Inspect where the file came from; "
            "if you trust these types, pass them explicitly: "
            f"load_model(path, trusted={list(refused)!r}).",
            types=refused,
        )
    try:
        payload = require_skops().loads(data, trusted=list(found))
    except Exception as error:  # a file that passed the type check but is malformed
        raise ModelArtifactError(
            f"model.skops could not be deserialised ({type(error).__name__}: {error})."
        ) from error
    return payload, found
