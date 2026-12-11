"""Saving a fitted model to a directory, and loading it back only after checks (G2-LIF-01/02).

**Format: a directory**, not an archive of our own. It holds exactly

* ``model.skops`` -- the fitted estimator, preprocessor and target encoder,
  written by ``skops.io`` (itself a zip that skops reads without extracting);
* ``manifest.json`` -- what the model is, what it expects, how it was
  validated, and the SHA-256 of ``model.skops``;
* ``MODEL_CARD.md`` -- the model card, generated from the manifest (derived;
  never read back).

A directory was chosen over a second archive layer because the manifest stays
readable with any editor and diffable, and because the library then never
extracts an archive itself: there is no member name that could escape a
target directory, and no decompression of our own to bound. The file names
the manifest lists are still checked as untrusted input (plain names only, no
``..``, separator, absolute path or symbolic link).

**Load order** (architecture §7): manifest schema -> file names -> SHA-256 of
the model bytes (and the caller's ``expected_sha256``) -> backend versions
(refuse a major difference, warn on a scikit-learn minor difference) -> skops
trusted-type check -> deserialise the bytes that were hashed. Any failure is
a typed error; there is no pickle path at any step.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import warnings
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from aidatasetkit.core.exceptions import (
    ArtifactIntegrityError,
    ModelArtifactError,
    ModelVersionError,
)
from aidatasetkit.core.types import TaskType
from aidatasetkit.evidence.guidance import build_guidance
from aidatasetkit.lifecycle.card import model_card
from aidatasetkit.lifecycle.files import (
    ARTIFACT_FILES,
    CARD_FILE,
    MANIFEST_FILE,
    MODEL_FILE,
    artifact_root,
    plain_file,
    read_manifest,
)
from aidatasetkit.lifecycle.manifest import (
    environment_versions,
    evidence_summaries,
    json_metadata,
    library_section,
    model_section,
    preprocessing_section,
    target_section,
    training_section,
    utc_now,
)
from aidatasetkit.lifecycle.persistence import (
    DEFAULT_TRUSTED_TYPES,
    deserialise,
    require_skops,
    serialise,
    sha256_hex,
    untrusted_types,
)
from aidatasetkit.lifecycle.signature import signature_from_training
from aidatasetkit.lifecycle.types import (
    LoadedModel,
    ModelManifest,
    ModelVersionWarning,
    SavedModel,
)

__all__ = [
    "MAX_MODEL_BYTES",
    "load_model",
    "save_model",
]

#: Default ceiling on ``model.skops`` read into memory (1 GiB).
MAX_MODEL_BYTES = 1024 * 1024 * 1024

#: Backends whose *major* version must match to load without ``allow_version_mismatch``.
_MAJOR_CHECKED = ("scikit-learn", "numpy")


# --------------------------------------------------------------------------- #
# Save
# --------------------------------------------------------------------------- #


def save_model(
    model: Any,
    path: str | os.PathLike[str],
    *,
    metadata: Mapping[str, Any] | None = None,
    evidence: Iterable[Any] | None = None,
    overwrite: bool = False,
) -> SavedModel:
    """Save a fitted model to the directory ``path`` with skops and a manifest (G2-LIF-01).

    Args:
        model: A :class:`~aidatasetkit.training.TrainingResult` or a
            :class:`~aidatasetkit.diagnostics.CalibratedModel` (its calibrated
            model is saved, with the calibration method and folds).
        path: A directory that does not exist yet (or, with ``overwrite``, an
            earlier saved model).
        metadata: Plain JSON values to keep in the manifest (owner, purpose...).
        evidence: Result records that describe how the model was validated
            (``CrossValidationResult``, ``HoldoutSelectionResult``,
            ``ThresholdSelection``, ``CalibrationReport``...). Their headline
            numbers are copied into the manifest; no fold positions or rows.
        overwrite: Replace an existing saved model at ``path``. A directory
            holding anything other than a saved model's files is never replaced.

    Returns:
        A :class:`~aidatasetkit.lifecycle.SavedModel`.

    Raises:
        MissingDependencyError: skops is not installed (``aidatasetkit[persistence]``).
        ModelArtifactError: ``model`` is not a fitted model, ``path`` is taken,
            or ``metadata``/``evidence`` is not what is described above.
    """
    require_skops()
    training, kind, calibration = _unwrap(model)
    target = _target_directory(path, overwrite)
    summaries = evidence_summaries(evidence)
    extra = json_metadata(metadata)
    data = serialise({
        "estimator": training.estimator,
        "preprocessor": training.preprocessor,
        "target_encoder": training.target_encoding,
    })
    found = untrusted_types(data)
    manifest = ModelManifest(
        created_at=utc_now(),
        library=library_section(),
        environment=environment_versions(),
        model=model_section(training, kind=kind),
        target=target_section(training),
        signature=signature_from_training(training),
        preprocessing=preprocessing_section(training),
        training=training_section(training),
        calibration=calibration,
        evidence=summaries,
        metadata=extra,
        files={MODEL_FILE: {"sha256": sha256_hex(data), "bytes": len(data)}},
        trust={
            "untrusted_types": list(found),
            "requires_caller_trust": [t for t in found if t not in DEFAULT_TRUSTED_TYPES],
        },
    )
    files = {
        MODEL_FILE: data,
        MANIFEST_FILE: _manifest_bytes(manifest),
        CARD_FILE: model_card(manifest).markdown.encode("utf-8"),
    }
    _write_directory(target, files)
    return SavedModel(
        path=str(target),
        sha256=manifest.model_sha256,
        model_bytes=len(data),
        manifest=manifest,
        guidance=_save_guidance(manifest, str(target)),
    )


def _unwrap(model: Any) -> tuple[Any, str, dict[str, Any] | None]:
    from aidatasetkit.diagnostics.types import CalibratedModel
    from aidatasetkit.training import TrainingResult

    if isinstance(model, CalibratedModel):
        calibration = {
            "method": model.method,
            "cv": model.cv,
            "train_rows": model.train_rows,
            "positive_label": json.loads(json.dumps(model.to_dict()["positive_label"])),
        }
        training, kind = model.training, "calibrated_model"
    elif isinstance(model, TrainingResult):
        training, kind, calibration = model, "training_result", None
    else:
        raise ModelArtifactError(
            f"save_model saves a TrainingResult or a CalibratedModel, got {type(model).__name__}. "
            "Fit one first (ModelTrainer.train, select_then_evaluate, calibrate_probabilities)."
        )
    if not training.input_profile:
        raise ModelArtifactError(
            f"{training.model_name!r} carries no description of its training columns, so its "
            "input signature cannot be written. Refit it with this version of the library."
        )
    return training, kind, calibration


def _manifest_bytes(manifest: ModelManifest) -> bytes:
    try:
        text = json.dumps(manifest.to_dict(), indent=2, sort_keys=True, allow_nan=False)
    except ValueError as error:
        raise ModelArtifactError(f"The manifest holds a value JSON cannot store: {error}.") from error
    return (text + "\n").encode("utf-8")


def _target_directory(path: str | os.PathLike[str], overwrite: bool) -> Path:
    if not isinstance(path, (str, os.PathLike)):
        raise ModelArtifactError(f"path must be a str or os.PathLike, got {type(path).__name__}.")
    target = Path(os.fspath(path))
    if not target.parent.is_dir():
        raise ModelArtifactError(f"The parent directory of {str(target)!r} does not exist.")
    if os.path.lexists(target):
        if not overwrite:
            raise ModelArtifactError(
                f"{str(target)!r} already exists. Choose a new directory, or pass "
                "overwrite=True to replace an earlier saved model there."
            )
        _require_saved_model_directory(target)
    return target


def _require_saved_model_directory(target: Path) -> None:
    if target.is_symlink() or not target.is_dir():
        raise ModelArtifactError(f"{str(target)!r} is not a saved model directory; not replaced.")
    names = {entry.name for entry in target.iterdir()}
    if MANIFEST_FILE not in names or not names <= ARTIFACT_FILES:
        raise ModelArtifactError(
            f"{str(target)!r} holds files other than a saved model's "
            f"({sorted(names - ARTIFACT_FILES)[:5]}); it is never replaced."
        )


def _write_directory(target: Path, files: Mapping[str, bytes]) -> None:
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        for name, content in files.items():
            with open(staging / name, "wb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
        if os.path.lexists(target):
            for entry in target.iterdir():
                entry.unlink()
            target.rmdir()
        os.replace(staging, target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _save_guidance(manifest: ModelManifest, path: str) -> Any:
    trust = list(manifest.trust["requires_caller_trust"])
    return build_guidance(
        f"Saved {manifest.model['name']} ({manifest.model['task_type']}, trained on "
        f"{manifest.training['row_count']} rows) to {path}; model.skops SHA-256 "
        f"{manifest.model_sha256[:12]}...",
        [
            None if manifest.evidence else (
                "No validation evidence was saved with the model; the card cannot say how "
                "well it performs. Pass evidence=[cv_result, ...] when saving."
            ),
            (f"Loading needs trusted={trust!r}: these types are not on the library's "
             "default trusted list." if trust else None),
        ],
        [
            f"Load it with load_model({path!r}); keep the SHA-256 to pass as expected_sha256.",
            "Re-check the loaded model on held-out rows after any library upgrade.",
        ],
    )


# --------------------------------------------------------------------------- #
# Load
# --------------------------------------------------------------------------- #


def load_model(
    path: str | os.PathLike[str],
    *,
    trusted: Iterable[str] | None = None,
    expected_sha256: str | None = None,
    allow_version_mismatch: bool = False,
    max_model_bytes: int = MAX_MODEL_BYTES,
) -> LoadedModel:
    """Verify and load a model saved by :func:`save_model` (G2-LIF-02).

    Args:
        path: The saved model directory.
        trusted: Extra type names to accept, beyond the library's default list.
            Name each one; ``True`` or a bare string is refused.
        expected_sha256: The model file's SHA-256 from a channel you trust (for
            example the value recorded when it was saved). Checked in addition
            to the manifest's own hash.
        allow_version_mismatch: Load even when scikit-learn or NumPy differs by
            a major version (a :class:`ModelVersionWarning` is issued instead).
        max_model_bytes: Refuse a ``model.skops`` larger than this.

    Returns:
        A :class:`~aidatasetkit.lifecycle.LoadedModel`.

    Raises:
        MissingDependencyError: skops is not installed.
        ArtifactIntegrityError: A hash, file name or file is not what the
            manifest says.
        ModelVersionError: A major backend version differs.
        UntrustedTypeError: The file holds types nobody trusted (all named).
        ModelArtifactError: Anything else that is not a saved model.
    """
    require_skops()
    caller_trust = _trusted_names(trusted)
    root = artifact_root(path)
    manifest = read_manifest(root)
    data = _read_model_bytes(root, manifest, max_model_bytes)
    _require_hash(data, manifest, expected_sha256)
    notes = _check_versions(manifest, allow_version_mismatch)
    payload, found = deserialise(data, caller_trust)
    try:
        training = _rebuild(payload, manifest)
    except (KeyError, TypeError, ValueError) as error:
        raise ModelArtifactError(
            f"The manifest and model.skops do not describe one model ({type(error).__name__}: "
            f"{error})."
        ) from error
    by_caller = tuple(t for t in found if t not in DEFAULT_TRUSTED_TYPES)
    return LoadedModel(
        path=str(root),
        manifest=manifest,
        trusted_types=found,
        trusted_by_caller=by_caller,
        version_notes=notes,
        guidance=_load_guidance(manifest, notes, by_caller),
        training=training,
    )


def _trusted_names(trusted: Iterable[str] | None) -> tuple[str, ...]:
    if trusted is None:
        return ()
    if isinstance(trusted, (str, bytes, bool)) or not isinstance(trusted, Iterable):
        raise ModelArtifactError(
            "trusted must be a list of type names, for example "
            "['mypackage.MyEstimator']; trusting everything is not offered."
        )
    names = tuple(trusted)
    if not all(isinstance(n, str) and n for n in names):
        raise ModelArtifactError("trusted must hold non-empty type names (text).")
    return names


def _read_model_bytes(root: Path, manifest: ModelManifest, limit: int) -> bytes:
    location = plain_file(root, MODEL_FILE)
    size = location.stat().st_size
    if size > limit:
        raise ArtifactIntegrityError(
            f"{MODEL_FILE} is {size} bytes, above max_model_bytes={limit}."
        )
    recorded = manifest.files[MODEL_FILE].get("bytes")
    if recorded is not None and int(recorded) != size:
        raise ArtifactIntegrityError(
            f"{MODEL_FILE} is {size} bytes but the manifest records {recorded}; the file "
            "was changed or truncated after saving. Nothing was loaded."
        )
    return location.read_bytes()


def _require_hash(data: bytes, manifest: ModelManifest, expected: str | None) -> None:
    actual = sha256_hex(data)
    recorded = str(manifest.files[MODEL_FILE].get("sha256", ""))
    if actual != recorded:
        raise ArtifactIntegrityError(
            f"The SHA-256 of {MODEL_FILE} is {actual}, but the manifest records {recorded}. "
            "The file was modified after saving; nothing was deserialised. Restore it from "
            "a trusted copy."
        )
    if expected is not None and actual != str(expected).strip().lower():
        raise ArtifactIntegrityError(
            f"The SHA-256 of {MODEL_FILE} is {actual}, not the expected {expected}. "
            "Nothing was deserialised."
        )


def _major_minor(text: Any) -> tuple[int, int] | None:
    match = re.match(r"(\d+)\.(\d+)", str(text or ""))
    return None if match is None else (int(match.group(1)), int(match.group(2)))


def _check_versions(manifest: ModelManifest, allow: bool) -> tuple[str, ...]:
    saved, now = manifest.environment, environment_versions()
    refusals: list[str] = []
    minor: list[str] = []
    notes: list[str] = []
    for package, recorded in sorted(saved.items()):
        current = now.get(package)
        if recorded == current:
            continue
        change = f"{package} {recorded} at save, {current} now"
        notes.append(change)
        old, new = _major_minor(recorded), _major_minor(current)
        if package in _MAJOR_CHECKED and (old is None or new is None or old[0] != new[0]):
            refusals.append(change)
        elif package == "scikit-learn" and old != new:
            minor.append(change)
    if refusals and not allow:
        raise ModelVersionError(
            f"Major version difference: {refusals}. The stored state may mean something "
            "else under this version. Load it in an environment matching the manifest, "
            "or pass allow_version_mismatch=True and re-validate it on held-out rows."
        )
    if refusals or minor:
        warnings.warn(
            ModelVersionWarning(
                f"Loaded under different versions ({refusals + minor}); predictions may "
                "differ from those at save time. Re-check the model on held-out rows."
            ),
            stacklevel=3,
        )
    return tuple(notes)


def _rebuild(payload: Any, manifest: ModelManifest) -> Any:
    from aidatasetkit.preprocessing import FittedPreprocessor, TargetLabelEncoder
    from aidatasetkit.training import TrainingResult
    from aidatasetkit.training.trainer import plan_fate

    if not isinstance(payload, dict) or set(payload) != {"estimator", "preprocessor", "target_encoder"}:
        raise ModelArtifactError("model.skops does not hold the objects save_model writes.")
    estimator, pre, encoder = (
        payload["estimator"], payload["preprocessor"], payload["target_encoder"]
    )
    if manifest.task_type not in (TaskType.CLASSIFICATION, TaskType.REGRESSION):
        raise ModelArtifactError(
            f"The manifest names task {manifest.task_type.value!r}; only classification and "
            "regression models are saved."
        )
    if (encoder is None) != (manifest.task_type is TaskType.REGRESSION):
        raise ModelArtifactError("The target encoder does not match the manifest's task.")
    if not isinstance(pre, FittedPreprocessor) or not pre.is_fitted or not hasattr(estimator, "predict"):
        raise ModelArtifactError("model.skops does not hold a fitted preprocessor and estimator.")
    if encoder is not None and not isinstance(encoder, TargetLabelEncoder):
        raise ModelArtifactError("model.skops holds a target encoder of an unknown type.")
    if pre.plan.fingerprint != manifest.preprocessing.get("plan_fingerprint"):
        raise ModelArtifactError(
            "The manifest and model.skops describe different preprocessing plans."
        )
    parameters = dict(estimator.get_params()) if hasattr(estimator, "get_params") else {}
    if manifest.calibration is not None:
        parameters.update(calibration_method=manifest.calibration["method"],
                          calibration_cv=manifest.calibration["cv"])
    plan = pre.plan
    return TrainingResult(
        model_name=str(manifest.model["name"]),
        task_type=manifest.task_type,
        estimator=estimator,
        preprocessor=pre,
        target_encoding=encoder,
        preprocessing_profile=plan.preprocessing_profile,
        plan_fingerprint=plan.fingerprint,
        feature_names=tuple(str(n) for n in pre.get_feature_names_out()),
        lineage=pre.lineage(),
        train_row_count=int(manifest.training["row_count"]),
        feature_count=int(manifest.training["feature_count"]),
        transformed_feature_count=int(pre.n_features_out),
        model_parameters=parameters,
        random_state=manifest.model.get("random_state"),
        supports_predict_proba=bool(manifest.model.get("supports_predict_proba")),
        review_features=tuple(str(c) for c in plan.review_features),
        excluded_features=tuple(str(c) for c in plan.excluded_features),
        input_columns=tuple(c.name for c in manifest.signature.columns),
        **plan_fate(plan),
    )


def _load_guidance(manifest: ModelManifest, notes: tuple[str, ...], by_caller: tuple[str, ...]) -> Any:
    return build_guidance(
        f"Loaded {manifest.model['name']} ({manifest.model['task_type']}): SHA-256 verified, "
        f"{len(manifest.signature.required_columns)} required input column(s), "
        f"{len(manifest.evidence)} evidence record(s).",
        [
            (f"Versions differ from save time: {list(notes)}." if notes else None),
            (f"Loaded with types you trusted explicitly: {list(by_caller)}." if by_caller else None),
            ("No validation evidence was saved with this model." if not manifest.evidence else None),
            "Training-row hashes are never saved, so held-out guards cannot recognise this "
            "model's training rows after loading.",
        ],
        ["Predict with predict_batch(loaded, rows); each batch is checked against the signature."],
    )
