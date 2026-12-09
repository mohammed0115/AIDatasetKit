"""Predicting for many rows, chunk by chunk, after a signature check (G2-LIF-04).

Each chunk is checked against the model's signature and then passed to
:func:`aidatasetkit.prediction.predict_frame`, the one inference path the
library has; so the predictions of every chunk are exactly what a one-shot
call would give for those rows, and their concatenation equals a one-shot
prediction on the whole input.

Inputs: a DataFrame; an iterable of DataFrames (each a chunk, split further
when larger than ``chunk_size``); or a file path (:class:`pathlib.Path`),
read once through :func:`aidatasetkit.ingestion.load_table` with its
resource limits, then chunked. A plain ``str`` is refused, as ingestion
refuses it, so text can never be mistaken for a path.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.exceptions import (
    ModelArtifactError,
    PredictionValidationError,
    ValidationTypeError,
)
from aidatasetkit.evidence.guidance import build_guidance
from aidatasetkit.lifecycle.signature import SignatureAccumulator, signature_from_training
from aidatasetkit.lifecycle.types import BatchPrediction, LoadedModel, ModelSignature

__all__ = ["DEFAULT_CHUNK_SIZE", "predict_batch"]

#: Rows per chunk when the caller names none.
DEFAULT_CHUNK_SIZE = 10_000


def predict_batch(
    model: Any,
    rows: Any,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    id_column: str | None = None,
    with_probabilities: bool = False,
    options: Any = None,
    limits: Any = None,
) -> BatchPrediction:
    """Predict for ``rows`` in chunks of ``chunk_size``, checking each against the signature.

    Args:
        model: A :class:`~aidatasetkit.lifecycle.LoadedModel`, or an in-memory
            ``TrainingResult`` / ``CalibratedModel`` (its signature is built
            from what training recorded).
        rows: A DataFrame, an iterable of DataFrames, or a ``pathlib.Path`` to
            a file :func:`~aidatasetkit.ingestion.load_table` reads.
        chunk_size: Rows per chunk (>= 1). Results do not depend on it.
        id_column: A column carried beside the predictions.
        with_probabilities: Attach class probabilities when the model has them.
        options, limits: Passed to ``load_table`` for a path (encoding,
            delimiter; resource limits). Ignored for in-memory rows.

    Returns:
        A :class:`~aidatasetkit.lifecycle.BatchPrediction`.

    Raises:
        InputSignatureError: A required column is missing, or a value cannot
            be coerced (see ``COERCION_RULES``); nothing is predicted.
        PredictionValidationError: There are no rows.
        IngestionError: The file cannot be read within the limits.
    """
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValidationTypeError(f"chunk_size must be a whole number >= 1, got {chunk_size!r}.")
    training, signature, manifest = _resolve(model)
    accumulator = SignatureAccumulator(signature, id_column=id_column)
    parts: list[Any] = []
    chunks = 0
    for chunk in _chunks(rows, chunk_size, options, limits):
        prepared = accumulator.check(chunk)
        parts.append(_predict(training, prepared, id_column, with_probabilities))
        chunks += 1
    if not parts:
        raise PredictionValidationError("There are no rows to predict for.")
    report = accumulator.report()
    return BatchPrediction(
        model_name=training.model_name,
        task_type=training.task_type,
        row_count=report.rows,
        chunk_size=chunk_size,
        chunk_count=chunks,
        signature=report,
        guidance=_guidance(training.model_name, report, chunks, manifest),
        predictions=np.concatenate([p.predictions for p in parts]),
        probabilities=_joined_probabilities(parts),
        ids=None if id_column is None else np.concatenate([p.ids for p in parts]),
        id_name=id_column,
    )


def _resolve(model: Any) -> tuple[Any, ModelSignature, Any]:
    from aidatasetkit.diagnostics.types import CalibratedModel
    from aidatasetkit.training import TrainingResult

    if isinstance(model, LoadedModel):
        return model.training, model.signature, model.manifest
    training = model.training if isinstance(model, CalibratedModel) else model
    if not isinstance(training, TrainingResult):
        raise ModelArtifactError(
            f"predict_batch needs a LoadedModel, TrainingResult or CalibratedModel, got "
            f"{type(model).__name__}."
        )
    if not training.input_profile:
        raise ModelArtifactError(
            f"{training.model_name!r} carries no description of its training columns; "
            "refit it with this version of the library."
        )
    return training, signature_from_training(training), None


def _chunks(rows: Any, size: int, options: Any, limits: Any) -> Iterator[pd.DataFrame]:
    if isinstance(rows, pd.DataFrame):
        yield from _slices(rows, size)
        return
    if isinstance(rows, (str, bytes)):
        raise ValidationTypeError(
            "A str or bytes is not accepted as rows, so text can never be mistaken for a "
            "path. Pass pathlib.Path('rows.csv') for a file."
        )
    if isinstance(rows, os.PathLike):
        from aidatasetkit.ingestion import load_table

        loaded = load_table(Path(os.fspath(rows)), options=options, limits=limits)
        yield from _slices(loaded.frame, size)
        return
    if not isinstance(rows, Iterable):
        raise ValidationTypeError(
            f"rows must be a DataFrame, an iterable of DataFrames or a pathlib.Path, got "
            f"{type(rows).__name__}."
        )
    for item in rows:
        if not isinstance(item, pd.DataFrame):
            raise ValidationTypeError(
                f"Every chunk must be a DataFrame; got {type(item).__name__}."
            )
        yield from _slices(item, size)


def _slices(frame: pd.DataFrame, size: int) -> Iterator[pd.DataFrame]:
    for start in range(0, len(frame), size):
        yield frame.iloc[start:start + size]


def _predict(training: Any, frame: pd.DataFrame, id_column: str | None, probabilities: bool) -> Any:
    from aidatasetkit.prediction import predict_frame

    return predict_frame(training, frame, id_column=id_column, with_probabilities=probabilities)


def _joined_probabilities(parts: list[Any]) -> pd.DataFrame | None:
    frames = [p.probabilities for p in parts]
    if any(f is None for f in frames):
        return None
    return pd.concat(frames, ignore_index=True)


def validation_sentence(manifest: Any) -> str | None:
    """One sentence on how a saved model was validated, from its manifest evidence."""
    if manifest is None:
        return None
    parts = []
    for item in manifest.evidence:
        schema = str(item.get("schema", ""))
        if schema.endswith("cross_validation/1") and item.get("mean") is not None:
            repeats = item.get("n_repeats") or 1
            folds = f"{item.get('n_splits')} folds" + (f" x {repeats} repeats" if repeats > 1 else "")
            parts.append(
                f"{item.get('strategy')} cross-validation ({folds}, "
                f"{item.get('metric')} {item['mean']:.3g} +/- {item.get('std') or 0:.2g})"
            )
        elif schema.endswith("holdout_selection/1") and item.get("holdout_score") is not None:
            parts.append(f"a holdout of {item.get('holdout_rows')} rows "
                         f"({item.get('metric')} {item['holdout_score']:.3g})")
        elif schema.endswith("threshold_selection/1") and item.get("threshold") is not None:
            parts.append(f"a cost-based threshold of {item['threshold']:.3g} chosen on "
                         f"{item.get('n_rows')} validation rows (evidence only; predictions "
                         "use the model's own decision rule)")
        else:
            parts.append(schema.rsplit(".", 1)[-1].split("/")[0].replace("_", " "))
    if not parts:
        return "This model was saved without validation evidence."
    return "This model was validated with " + "; ".join(parts) + "."


def _guidance(name: str, report: Any, chunks: int, manifest: Any) -> Any:
    return build_guidance(
        f"Predicted {report.rows} row(s) with {name} in {chunks} chunk(s). Inputs outside "
        f"the training range: {report.rows_out_of_range} row(s).",
        [validation_sentence(manifest), *report.guidance.caveats],
        report.guidance.next_steps,
    )
