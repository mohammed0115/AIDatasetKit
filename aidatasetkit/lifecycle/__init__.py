"""Model lifecycle: save, verify, load, check inputs, predict in batches, describe (Gen II, E14).

Layer L05 in the import-boundary test (with the other Gen II engines, below
the facade). A guide over ``skops`` (optional extra ``persistence``) and the
library's own inference path, not a new serialisation format.

What it does:

* :func:`save_model` writes a fitted model to a directory: ``model.skops``
  (skops), ``manifest.json`` (versions, task, target, input signature,
  preprocessing summary, evidence, training row count, SHA-256) and a
  generated ``MODEL_CARD.md`` -- G2-LIF-01;
* :func:`load_model` verifies the SHA-256 before deserialising, refuses
  untrusted types unless the caller names them, and refuses a major backend
  version difference -- G2-LIF-02;
* every inference frame is checked against the signature: missing columns
  refused, extra columns ignored and reported, dtype coercion by stated rules,
  unseen categories and out-of-range values reported -- G2-LIF-03;
* :func:`predict_batch` predicts in chunks equal to a one-shot prediction,
  from a frame, an iterable of frames or a file read through ingestion --
  G2-LIF-04;
* :func:`model_card` builds a card whose every field cites its manifest key
  -- G2-LIF-05.

What it does not do:

* use pickle or joblib, or fall back to them when skops is missing;
* trust a type because it is in the file, or trust everything on request;
* save training rows or their hashes (only the row count and per-column
  ranges and categories);
* register, version, deploy or monitor models (monitoring is W5).

Nothing below the facade imports this package, and validation, optimization,
explain and diagnostics must not import it (architecture test). ``skops`` is
imported only inside the functions that need it.
"""

from aidatasetkit.lifecycle.artifact import load_model, save_model
from aidatasetkit.lifecycle.batch import DEFAULT_CHUNK_SIZE, predict_batch
from aidatasetkit.lifecycle.card import manifest_value, model_card
from aidatasetkit.lifecycle.files import CARD_FILE, MANIFEST_FILE, MODEL_FILE, read_manifest
from aidatasetkit.lifecycle.persistence import DEFAULT_TRUSTED_TYPES
from aidatasetkit.lifecycle.signature import COERCION_RULES, check_frame, signature_from_training
from aidatasetkit.lifecycle.types import (
    BATCH_PREDICTION_SCHEMA,
    LOADED_MODEL_SCHEMA,
    MANIFEST_SCHEMA,
    MODEL_CARD_SCHEMA,
    SAVED_MODEL_SCHEMA,
    SIGNATURE_REPORT_SCHEMA,
    SIGNATURE_SCHEMA,
    BatchPrediction,
    CardField,
    CardSection,
    ColumnSignature,
    LoadedModel,
    ModelCard,
    ModelManifest,
    ModelSignature,
    ModelVersionWarning,
    SavedModel,
    SignatureReport,
)

__all__ = [
    "BATCH_PREDICTION_SCHEMA",
    "CARD_FILE",
    "COERCION_RULES",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_TRUSTED_TYPES",
    "LOADED_MODEL_SCHEMA",
    "MANIFEST_FILE",
    "MANIFEST_SCHEMA",
    "MODEL_CARD_SCHEMA",
    "MODEL_FILE",
    "SAVED_MODEL_SCHEMA",
    "SIGNATURE_REPORT_SCHEMA",
    "SIGNATURE_SCHEMA",
    "BatchPrediction",
    "CardField",
    "CardSection",
    "ColumnSignature",
    "LoadedModel",
    "ModelCard",
    "ModelManifest",
    "ModelSignature",
    "ModelVersionWarning",
    "SavedModel",
    "SignatureReport",
    "check_frame",
    "load_model",
    "manifest_value",
    "model_card",
    "predict_batch",
    "read_manifest",
    "save_model",
    "signature_from_training",
]
