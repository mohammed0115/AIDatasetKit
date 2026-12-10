"""Scenario D (GEN2_EXECUTION_PLAN §3, W9): image classification through protocols.

A *fake* image dataset -- NumPy arrays of shape (samples, 8, 8, 3), no image
library anywhere -- is handed over as an ``interop.TensorBatch`` with an
``interop.DatasetReference`` and consumed by ``deep``: ``flatten_batch`` turns
it into MLP rows and ``batch_targets`` puts the labels in the batch's order.
Pass condition: ``DatasetReference`` + ``TensorBatch`` consumed by ``deep``
without importing an image library.

The MLP training steps skip where torch is not installed; the protocol and
import checks run everywhere.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from importlib.util import find_spec

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.deep import batch_targets, flatten_batch
from aidatasetkit.interop import ArrayBatch, DatasetRef, DatasetReference, TensorBatch

needs_torch = pytest.mark.skipif(find_spec("torch") is None, reason="needs the deep extra (torch)")
IMAGE_LIBRARIES = ("PIL", "cv2", "skimage", "imageio", "torchvision", "matplotlib")
FAST = {"hidden_units": 16, "max_epochs": 40, "learning_rate": 0.01, "n_threads": 1}


def fake_images(n: int = 160, seed: int = 9) -> tuple[ArrayBatch, DatasetRef, dict[str, str]]:
    """Squares versus rings on noise: (n, 8, 8, 3) uint8 'images' and their labels."""
    rng = np.random.default_rng(seed)
    ids = tuple(f"img{i:04d}" for i in range(n))
    labels = np.where(np.arange(n) % 2 == 0, "square", "ring")
    pixels = rng.integers(0, 60, size=(n, 8, 8, 3))
    square = np.zeros((8, 8), dtype=bool)
    square[2:6, 2:6] = True
    ring = np.zeros((8, 8), dtype=bool)
    ring[1:7, 1:7] = True
    ring[2:6, 2:6] = False
    pixels[labels == "square"] += 150 * square[None, :, :, None]
    pixels[labels == "ring"] += 150 * ring[None, :, :, None]
    batch = ArrayBatch(pixels.astype(np.uint8), ids)
    digest = hashlib.sha256(np.asarray(batch).tobytes()).hexdigest()
    reference = DatasetRef(id="fake.shapes", version="1.0.0", fingerprint=digest,
                           modality="image", sample_id_column="image_id")
    return batch, reference, dict(zip(ids, labels.tolist(), strict=True))


def test_the_fake_dataset_satisfies_the_protocols() -> None:
    batch, reference, labels = fake_images()
    assert isinstance(batch, TensorBatch) and isinstance(reference, DatasetReference)
    rows = flatten_batch(batch, reference=reference)
    assert rows.shape == (160, 8 * 8 * 3) and rows.dtype == np.float32
    targets = batch_targets(batch, labels)
    assert targets.shape == (160,) and set(targets) == {"square", "ring"}


def test_the_engines_take_the_flattened_rows_through_the_table_path() -> None:
    from aidatasetkit.validation import cross_validate

    batch, reference, labels = fake_images()
    rows = flatten_batch(batch, reference=reference)
    frame = pd.DataFrame(rows, columns=[f"px{j:03d}" for j in range(rows.shape[1])])
    frame["shape"] = batch_targets(batch, labels)
    result = cross_validate(frame, target="shape", model="logistic_regression",
                            strategy="stratified", n_splits=3)
    assert result.primary.mean > 0.9


def test_no_image_library_is_imported_on_this_path() -> None:
    script = (
        "import sys, numpy as np;"
        "from aidatasetkit.interop import ArrayBatch, DatasetRef;"
        "from aidatasetkit.deep import flatten_batch, batch_targets;"
        "b = ArrayBatch(np.zeros((4, 8, 8, 3), dtype=np.uint8), ('a', 'b', 'c', 'd'));"
        "r = DatasetRef('fake', '1', '0' * 64, 'image', 'image_id');"
        "x = flatten_batch(b, reference=r);"
        f"libs = sorted(m for m in sys.modules if m.split('.')[0] in {IMAGE_LIBRARIES!r});"
        "print(x.shape, libs, 'torch' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         check=True).stdout.strip()
    assert out == "(4, 192) [] False"


@pytest.mark.deep
@needs_torch
class TestTheMLPLearnsFromTheBatch:
    def test_it_separates_the_shapes_on_unseen_images(self) -> None:
        from aidatasetkit.deep import TorchMLPClassifier

        batch, reference, labels = fake_images()
        rows = flatten_batch(batch, reference=reference)
        targets = batch_targets(batch, labels)
        model = TorchMLPClassifier(**FAST, random_state=0).fit(rows[:120], targets[:120])
        accuracy = float((model.predict(rows[120:]) == targets[120:]).mean())
        assert accuracy >= 0.9
        assert model.history_.guidance.summary

    def test_the_same_seed_gives_the_same_predictions(self) -> None:
        from aidatasetkit.deep import TorchMLPClassifier

        batch, reference, labels = fake_images()
        rows = flatten_batch(batch, reference=reference)
        targets = batch_targets(batch, labels)
        first = TorchMLPClassifier(**FAST, random_state=3).fit(rows[:120], targets[:120])
        second = TorchMLPClassifier(**FAST, random_state=3).fit(rows[:120], targets[:120])
        np.testing.assert_array_equal(first.predict_proba(rows[120:]),
                                      second.predict_proba(rows[120:]))

    def test_cross_validate_runs_the_mlp_by_name_on_the_batch_rows(self) -> None:
        from aidatasetkit.validation import cross_validate

        batch, reference, labels = fake_images(n=120)
        rows = flatten_batch(batch, reference=reference)
        frame = pd.DataFrame(rows, columns=[f"px{j:03d}" for j in range(rows.shape[1])])
        frame["shape"] = batch_targets(batch, labels)
        result = cross_validate(frame, target="shape", model="mlp_torch", n_splits=3,
                                strategy="stratified", model_params=FAST)
        assert result.model_name == "mlp_torch_classifier"
        assert result.primary.mean > 0.8
