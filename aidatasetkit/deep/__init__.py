"""Deep learning for tables: an MLP over PyTorch, CPU only (Gen II, E08, W7).

Layer L03 in the import-boundary test, beside ``models`` (GEN2_ARCHITECTURE §3
puts ``deep`` in the learning layer with ``models``; D-105). A guide over
PyTorch, not a replacement: every layer, loss, optimiser, scheduler, gradient
clip and random draw is PyTorch, and the internal split and scaling are
scikit-learn. This package chooses defaults sized for tabular data, enforces
budgets, makes runs reproducible and says what a run means.

What it does:

* :class:`TorchMLPClassifier` / :class:`TorchMLPRegressor`: scikit-learn
  compatible estimators (``fit``/``predict``/``predict_proba``/``get_params``/
  ``set_params``, clone-safe), registered as ``mlp_torch_classifier`` and
  ``mlp_torch_regressor`` (alias ``mlp_torch``) -- G2-DL-01;
* the training runtime: mini-batches, an internal validation split carved from
  the training rows only, early stopping that restores the best epoch,
  ``ReduceLROnPlateau``, gradient clipping, epoch/time/memory budgets and a
  per-epoch :class:`TrainingHistory` with guidance -- G2-DL-02;
* checkpoints (``torch.save``, read back with ``weights_only=True``) and resume
  equal to an uninterrupted run -- G2-DL-03;
* through the scikit-learn contract, use by ``cross_validate``, ``tune``,
  ``permutation_importance`` and ``calibration_report`` unchanged -- G2-DL-04;
* :func:`flatten_batch` / :func:`batch_targets`: samples handed over by another
  library as an ``interop.TensorBatch`` (with a ``DatasetReference``) become
  MLP rows, without importing any image, audio or text library -- G2-INT-01,
  Scenario D (W9).

What it does not do:

* CNN, RNN, Transformer, generative or foundation models; GPUs; distributed
  training (D-094);
* choose a model for you: the guidance asks you to compare the MLP with the
  registry's gradient-boosted trees, which usually win on tabular data;
* save a model through a checkpoint: use ``aidatasetkit.lifecycle.save_model``
  (skops, NumPy weights); checkpoints are for resuming training only.

PyTorch is the optional extra ``deep``; it is imported only when a network is
trained or used, and its absence raises ``MissingDependencyError`` naming
``pip install 'aidatasetkit[deep]'``. Only ``models`` and the capability
registry import this package; it imports ``core`` and ``interop`` (W9).
"""

from aidatasetkit.deep._backend import INSTALL_HINT, require_torch
from aidatasetkit.deep.checkpoint import CHECKPOINT_FORMAT
from aidatasetkit.deep.data import estimate_megabytes
from aidatasetkit.deep.estimator import TorchMLPClassifier, TorchMLPRegressor
from aidatasetkit.deep.history import (
    HISTORY_SCHEMA,
    STOP_REASONS,
    TREE_BASELINE_ADVICE,
    EpochRecord,
    TrainingHistory,
)
from aidatasetkit.deep.settings import DEFAULTS, MLPSettings
from aidatasetkit.deep.tensors import batch_targets, flatten_batch

__all__ = [
    "CHECKPOINT_FORMAT",
    "DEFAULTS",
    "HISTORY_SCHEMA",
    "INSTALL_HINT",
    "STOP_REASONS",
    "TREE_BASELINE_ADVICE",
    "EpochRecord",
    "MLPSettings",
    "TorchMLPClassifier",
    "TorchMLPRegressor",
    "TrainingHistory",
    "batch_targets",
    "estimate_megabytes",
    "flatten_batch",
    "require_torch",
]
